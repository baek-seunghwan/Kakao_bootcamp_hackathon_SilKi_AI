"""Application-owned speech turn detection.

CLOVA's semantic EPD controls when recognition *results* are emitted.  It is
deliberately not used to decide when a user's turn is complete; that decision
is made here from the PCM stream and the latest transcript.
"""

from __future__ import annotations

import math
import struct
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum


class TurnState(StrEnum):
    IDLE = "idle"
    SPEAKING = "speaking"
    WAITING = "waiting"
    FINALIZING = "finalizing"
    COMPLETED = "completed"


class TurnEventType(StrEnum):
    STARTED = "started"
    SPEECH_RESUMED = "speech_resumed"
    WAITING = "waiting"
    FINALIZE = "finalize"
    COMPLETED = "completed"


@dataclass(frozen=True, slots=True)
class TurnEvent:
    type: TurnEventType
    turn_id: str
    state: TurnState
    reason: str | None = None


class InvalidAudioFrame(ValueError):
    """The application received PCM that does not match its audio contract."""


CompletionDetector = Callable[[str], bool]
TurnIdFactory = Callable[[], str]


def default_completion_detector(text: str) -> bool:
    """Conservatively identify transcripts that sound syntactically complete.

    It is intentionally deterministic and small.  Product-specific language
    models can be injected through ``completion_detector`` without changing
    turn timing or allowing semantic EPD to finalize a turn.
    """

    normalized = " ".join(text.strip().split())
    if not normalized:
        return False
    if normalized.endswith((".", "!", "?", "。", "！", "？")):
        return True

    last = normalized.rsplit(" ", 1)[-1]
    incomplete_words = {
        "그리고",
        "그래서",
        "그런데",
        "하지만",
        "또",
        "또는",
        "아니면",
        "하고",
        "랑",
        "이랑",
        "좀",
    }
    incomplete_suffixes = ("고", "거나", "는데", "지만", "면서", "면", "서")
    return last not in incomplete_words and not last.endswith(incomplete_suffixes)


class TurnManager:
    """Frame-based VAD and single-active-turn state machine.

    The default contract is headerless little-endian 16 kHz, mono, signed
    16-bit PCM in 20 ms frames.  Silence timing is derived from audio frames,
    making the class deterministic and independent of event-loop scheduling.
    """

    def __init__(
        self,
        *,
        sample_rate_hz: int = 16_000,
        channels: int = 1,
        sample_width_bytes: int = 2,
        frame_duration_ms: int = 20,
        silence_seconds: float = 1.5,
        incomplete_silence_seconds: float = 2.5,
        speech_rms_threshold: float = 500.0,
        completion_detector: CompletionDetector = default_completion_detector,
        turn_id_factory: TurnIdFactory | None = None,
    ) -> None:
        if sample_rate_hz <= 0 or channels != 1 or sample_width_bytes != 2:
            raise ValueError("TurnManager requires positive-rate mono 16-bit PCM")
        if frame_duration_ms <= 0:
            raise ValueError("frame_duration_ms must be positive")
        samples_per_frame = sample_rate_hz * frame_duration_ms
        if samples_per_frame % 1000:
            raise ValueError("frame_duration_ms must produce a whole number of samples")
        if not 0 < silence_seconds <= incomplete_silence_seconds:
            raise ValueError("silence thresholds must satisfy 0 < normal <= incomplete")
        if speech_rms_threshold < 0:
            raise ValueError("speech_rms_threshold cannot be negative")

        self.sample_rate_hz = sample_rate_hz
        self.channels = channels
        self.sample_width_bytes = sample_width_bytes
        self.frame_duration_ms = frame_duration_ms
        self.samples_per_frame = samples_per_frame // 1000
        self.frame_bytes = self.samples_per_frame * channels * sample_width_bytes
        self.silence_frame_limit = math.ceil(silence_seconds * 1000 / frame_duration_ms)
        self.incomplete_frame_limit = math.ceil(
            incomplete_silence_seconds * 1000 / frame_duration_ms
        )
        self.speech_rms_threshold = speech_rms_threshold
        self.completion_detector = completion_detector
        self._turn_id_factory = turn_id_factory or (lambda: str(uuid.uuid4()))

        self.state = TurnState.IDLE
        self.current_turn_id: str | None = None
        self.transcript = ""
        self._completion_override: bool | None = None
        self._silence_frames = 0
        self._chunk_buffer = bytearray()

    @property
    def active_turn_id(self) -> str | None:
        if self.state in (TurnState.SPEAKING, TurnState.WAITING, TurnState.FINALIZING):
            return self.current_turn_id
        return None

    @property
    def silence_ms(self) -> int:
        return self._silence_frames * self.frame_duration_ms

    def update_transcript(self, text: str, *, is_complete: bool | None = None) -> None:
        """Store the latest assembled STT text without changing turn state.

        ``is_complete`` is an optional application hint.  In particular, a
        semantic EPD response should call this method but must not call
        :meth:`force_finalize` merely because CLOVA emitted a result.
        """

        self.transcript = text.strip()
        self._completion_override = is_complete

    def on_stt_result(
        self,
        text: str,
        *,
        semantic_epd: bool = False,
        is_complete: bool | None = None,
    ) -> None:
        # ``semantic_epd`` is accepted to make the separation explicit.  It is
        # metadata only and intentionally cannot transition the state machine.
        del semantic_epd
        self.update_transcript(text, is_complete=is_complete)

    def process_frame(self, pcm_frame: bytes, *, voiced: bool | None = None) -> list[TurnEvent]:
        """Process exactly one PCM frame and return state-transition events."""

        if len(pcm_frame) != self.frame_bytes:
            raise InvalidAudioFrame(
                f"expected {self.frame_bytes} bytes ({self.frame_duration_ms} ms), "
                f"received {len(pcm_frame)}"
            )
        speech = self._is_voiced(pcm_frame) if voiced is None else voiced
        events: list[TurnEvent] = []

        if self.state is TurnState.FINALIZING:
            # The caller must flush STT and complete the active turn before a
            # new turn can start. Audio can continue arriving meanwhile.
            return events

        if speech:
            if self.state in (TurnState.IDLE, TurnState.COMPLETED):
                self._start_turn()
                events.append(self._event(TurnEventType.STARTED, reason="voice_activity"))
            elif self.state is TurnState.WAITING:
                self.state = TurnState.SPEAKING
                self._silence_frames = 0
                events.append(self._event(TurnEventType.SPEECH_RESUMED, reason="voice_activity"))
            return events

        if self.state is TurnState.SPEAKING:
            self.state = TurnState.WAITING
            self._silence_frames = 1
            events.append(self._event(TurnEventType.WAITING, reason="silence"))
        elif self.state is TurnState.WAITING:
            self._silence_frames += 1
        else:
            return events

        complete = (
            self._completion_override
            if self._completion_override is not None
            else self.completion_detector(self.transcript)
        )
        if complete and self._silence_frames >= self.silence_frame_limit:
            events.append(self._request_finalize("silence"))
        elif self._silence_frames >= self.incomplete_frame_limit:
            events.append(self._request_finalize("incomplete_timeout"))
        return events

    def feed_audio(self, pcm_chunk: bytes) -> list[TurnEvent]:
        """Process an arbitrary chunk, retaining a trailing partial frame."""

        self._chunk_buffer.extend(pcm_chunk)
        events: list[TurnEvent] = []
        while len(self._chunk_buffer) >= self.frame_bytes:
            frame = bytes(self._chunk_buffer[: self.frame_bytes])
            del self._chunk_buffer[: self.frame_bytes]
            events.extend(self.process_frame(frame))
        return events

    def force_finalize(self, reason: str = "client_requested") -> TurnEvent | None:
        """Move a started turn to finalizing, once."""

        if self.state in (TurnState.SPEAKING, TurnState.WAITING):
            return self._request_finalize(reason)
        return None

    def complete_turn(self, turn_id: str | None = None) -> TurnEvent:
        """Complete the flushed turn so the next voiced frame gets a new ID."""

        if self.state is not TurnState.FINALIZING or self.current_turn_id is None:
            raise RuntimeError("no finalizing turn to complete")
        if turn_id is not None and turn_id != self.current_turn_id:
            raise ValueError("turn_id does not match the active turn")
        completed_id = self.current_turn_id
        self.state = TurnState.COMPLETED
        self.current_turn_id = None
        self.transcript = ""
        self._completion_override = None
        self._silence_frames = 0
        return TurnEvent(TurnEventType.COMPLETED, completed_id, self.state, "stt_flushed")

    def reset(self) -> None:
        self.state = TurnState.IDLE
        self.current_turn_id = None
        self.transcript = ""
        self._completion_override = None
        self._silence_frames = 0
        self._chunk_buffer.clear()

    def _start_turn(self) -> None:
        self.current_turn_id = self._turn_id_factory()
        self.state = TurnState.SPEAKING
        self.transcript = ""
        self._completion_override = None
        self._silence_frames = 0

    def _request_finalize(self, reason: str) -> TurnEvent:
        self.state = TurnState.FINALIZING
        return self._event(TurnEventType.FINALIZE, reason=reason)

    def _event(self, event_type: TurnEventType, *, reason: str | None = None) -> TurnEvent:
        if self.current_turn_id is None:
            raise RuntimeError("turn event requires an active turn")
        return TurnEvent(event_type, self.current_turn_id, self.state, reason)

    def _is_voiced(self, pcm_frame: bytes) -> bool:
        samples = struct.unpack(f"<{self.samples_per_frame}h", pcm_frame)
        mean_square = sum(sample * sample for sample in samples) / len(samples)
        return math.sqrt(mean_square) >= self.speech_rms_threshold
