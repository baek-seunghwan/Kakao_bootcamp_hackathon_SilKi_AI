"""Authenticated WebSocket session orchestration for streaming speech."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from silki_ai.clova import ClovaEvent, ClovaEventKind
from silki_ai.contracts import (
    CLIENT_MESSAGE_ADAPTER,
    CartContext,
    ErrorCode,
    ErrorMessage,
    MenuCandidates,
    NoMatch,
    SessionEnd,
    SessionReady,
    SessionStart,
    SttPartial,
    TurnEndReason,
    TurnFinal,
    TurnStarted,
)
from silki_ai.security import TokenValidationError
from silki_ai.turn_manager import TurnEvent, TurnEventType, TurnManager
from silki_ai.ws_transport import WebSocketSender

logger = logging.getLogger(__name__)
router = APIRouter(tags=["streaming"])


def _uuid(value: str) -> UUID:
    return UUID(value)


class VoiceSession:
    """Coordinate one WebSocket, one CLOVA stream, and multiple user turns."""

    def __init__(
        self,
        *,
        websocket: WebSocket,
        container: Any,
        session_id: UUID,
        store_id: str,
        session_start: SessionStart,
        speech: Any,
    ) -> None:
        self.websocket = websocket
        self.container = container
        self.settings = container.settings
        self.sender = WebSocketSender(websocket)
        self.session_id = session_id
        self.store_id = store_id
        self.speech = speech
        self.vad = container.create_vad()
        self.turns = TurnManager(
            sample_rate_hz=self.settings.audio_sample_rate_hz,
            channels=self.settings.audio_channels,
            sample_width_bytes=self.settings.audio_sample_width_bytes,
            frame_duration_ms=self.settings.audio_frame_duration_ms,
            silence_seconds=self.settings.turn_silence_seconds,
            incomplete_silence_seconds=self.settings.turn_incomplete_silence_seconds,
        )
        self.based_on_cart_version = session_start.based_on_cart_version
        self.cart_items = tuple(session_start.cart_items)
        self._turn_versions: dict[str, int] = {}
        self._speech_turns: dict[int, str] = {}
        self._audio_buffer = bytearray()
        self._search_tasks: set[asyncio.Task[None]] = set()
        self._speech_listener: asyncio.Task[None] | None = None
        self._closing = False

    async def run(self) -> None:
        should_close_normally = False
        try:
            await self.speech.start()
            await self.sender.send_model(SessionReady(session_id=self.session_id))
            self._speech_listener = asyncio.create_task(
                self._consume_speech_events(), name=f"clova-{self.session_id}"
            )
            while not self._closing:
                message = await asyncio.wait_for(
                    self.websocket.receive(),
                    timeout=self.settings.websocket_idle_timeout_seconds,
                )
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    await self._handle_audio(message["bytes"])
                elif message.get("text") is not None:
                    if await self._handle_control(message["text"]):
                        break
            should_close_normally = True
        except (TimeoutError, WebSocketDisconnect):
            should_close_normally = True
        finally:
            self._closing = True
            if self._speech_listener is not None:
                self._speech_listener.cancel()
                await asyncio.gather(self._speech_listener, return_exceptions=True)
            search_tasks = tuple(self._search_tasks)
            for task in search_tasks:
                task.cancel()
            if search_tasks:
                await asyncio.gather(*search_tasks, return_exceptions=True)
            await self.speech.close()
            if should_close_normally:
                with contextlib.suppress(Exception):
                    await self.websocket.close(code=1000)

    async def _handle_audio(self, chunk: bytes) -> None:
        if not chunk or len(chunk) % self.settings.audio_sample_width_bytes:
            await self._error(
                ErrorCode.AUDIO_FORMAT_INVALID,
                "PCM audio must contain complete signed 16-bit samples",
                retryable=True,
                turn_id=self.turns.active_turn_id,
            )
            return
        if len(chunk) > 1024 * 1024:
            await self._error(
                ErrorCode.AUDIO_FORMAT_INVALID,
                "audio frame is too large",
                retryable=True,
                turn_id=self.turns.active_turn_id,
            )
            return

        self._audio_buffer.extend(chunk)
        frame_bytes = self.turns.frame_bytes
        while len(self._audio_buffer) >= frame_bytes:
            frame = bytes(self._audio_buffer[:frame_bytes])
            del self._audio_buffer[:frame_bytes]
            active_before = self.turns.active_turn_id is not None
            try:
                voiced = bool(self.vad.is_speech(frame, self.settings.audio_sample_rate_hz))
            except Exception:
                voiced = None
            events = self.turns.process_frame(frame, voiced=voiced)
            active_after = self.turns.active_turn_id is not None
            for event in events:
                if event.type is TurnEventType.STARTED:
                    # Establish correlation before CLOVA can emit a partial.
                    await self._turn_started(event)
            if active_before or active_after:
                await self.speech.send_audio(frame)
            for event in events:
                if event.type is TurnEventType.FINALIZE:
                    await self._finalize_turn(event)

    async def _handle_control(self, raw: str) -> bool:
        try:
            message = CLIENT_MESSAGE_ADAPTER.validate_json(raw)
        except (ValidationError, ValueError, json.JSONDecodeError):
            await self._error(
                ErrorCode.PROTOCOL_ERROR,
                "invalid client control message",
                retryable=True,
            )
            return False

        if isinstance(message, SessionStart):
            await self._error(
                ErrorCode.PROTOCOL_ERROR,
                "session.start may only be sent once",
                retryable=False,
            )
            return False
        if message.session_id != self.session_id:
            await self._error(
                ErrorCode.PROTOCOL_ERROR,
                "sessionId does not match this WebSocket session",
                retryable=False,
            )
            return False
        if isinstance(message, CartContext):
            if message.based_on_cart_version < self.based_on_cart_version:
                await self._error(
                    ErrorCode.STALE_CART_CONTEXT,
                    "basedOnCartVersion must not move backwards",
                    retryable=True,
                    turn_id=self.turns.active_turn_id,
                )
                return False
            self.based_on_cart_version = message.based_on_cart_version
            self.cart_items = tuple(message.cart_items)
            return False
        if isinstance(message, SessionEnd):
            final = self.turns.force_finalize("session_end")
            if final is not None:
                await self._finalize_turn(final)
            return True
        return False

    async def _turn_started(self, event: TurnEvent) -> None:
        self._turn_versions[event.turn_id] = self.based_on_cart_version
        generation = int(getattr(self.speech, "generation", 0))
        self._speech_turns[generation] = event.turn_id
        await self.sender.send_model(
            TurnStarted(
                session_id=self.session_id,
                turn_id=_uuid(event.turn_id),
                based_on_cart_version=self.based_on_cart_version,
            )
        )

    async def _consume_speech_events(self) -> None:
        async for event in self.speech.events():
            turn_id = self._speech_turns.get(event.generation)
            if event.kind is ClovaEventKind.ERROR:
                turn_id = turn_id or self.turns.active_turn_id
                await self._error(
                    ErrorCode.CLOVA_UNAVAILABLE,
                    "CLOVA Speech streaming failed",
                    retryable=True,
                    turn_id=turn_id,
                )
                self._closing = True
                with contextlib.suppress(Exception):
                    await self.websocket.close(code=1011)
                return
            if turn_id is None or not event.text.strip():
                continue
            self.turns.on_stt_result(
                event.text,
                semantic_epd=event.epd_type is not None,
            )
            await self.sender.send_model(
                SttPartial(
                    session_id=self.session_id,
                    turn_id=_uuid(turn_id),
                    text=event.text,
                )
            )

    async def _finalize_turn(self, event: TurnEvent) -> None:
        turn_id = event.turn_id
        flush_failed = False
        try:
            final_event: ClovaEvent = await self.speech.flush(
                timeout_seconds=self.settings.clova_flush_timeout_seconds
            )
            text = final_event.text.strip() or self.turns.transcript.strip()
        except Exception:
            flush_failed = True
            text = self.turns.transcript.strip()
            await self._error(
                ErrorCode.CLOVA_UNAVAILABLE,
                "unable to finalize speech transcription",
                retryable=True,
                turn_id=turn_id,
            )

        reason = (
            TurnEndReason.SESSION_END
            if event.reason == "session_end"
            else TurnEndReason.INCOMPLETE_TIMEOUT
            if event.reason == "incomplete_timeout"
            else TurnEndReason.SILENCE
        )
        if text:
            await self.sender.send_model(
                TurnFinal(
                    session_id=self.session_id,
                    turn_id=_uuid(turn_id),
                    text=text,
                    reason=reason,
                )
            )

        self.speech.reset_transcript()
        self.turns.complete_turn(turn_id)
        for generation, mapped_turn_id in tuple(self._speech_turns.items()):
            if mapped_turn_id == turn_id:
                self._speech_turns.pop(generation, None)

        if flush_failed:
            # Partial responses cannot be safely correlated after a failed
            # seqId barrier. Force a fresh WebSocket/CLOVA session instead of
            # risking cross-turn transcript contamination.
            self._closing = True
            with contextlib.suppress(Exception):
                await self.websocket.close(code=1011)
            return

        if text and not self._closing:
            task = asyncio.create_task(self._recommend(turn_id, text), name=f"recommend-{turn_id}")
            self._search_tasks.add(task)
            task.add_done_callback(self._search_tasks.discard)

    async def _recommend(self, turn_id: str, transcript: str) -> None:
        based_on_version = self._turn_versions.pop(turn_id, self.based_on_cart_version)
        try:
            result = await self.container.recommendation_service.recommend(
                store_id=self.store_id,
                transcript=transcript,
            )
            common = {
                "session_id": self.session_id,
                "turn_id": _uuid(turn_id),
                "based_on_cart_version": based_on_version,
                "search_query": result.search_query,
                "quantity": result.quantity,
                "attributes": result.attributes,
                "degraded": result.degraded,
            }
            if result.candidates:
                await self.sender.send_model(
                    MenuCandidates(**common, candidates=list(result.candidates))
                )
            else:
                await self.sender.send_model(NoMatch(**common))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("menu recommendation failed", extra={"turn_id": turn_id})
            await self._error(
                ErrorCode.INTERNAL_ERROR,
                "menu recommendation failed",
                retryable=True,
                turn_id=turn_id,
            )

    async def _error(
        self,
        code: ErrorCode,
        message: str,
        *,
        retryable: bool,
        turn_id: str | None = None,
    ) -> None:
        await self.sender.send_model(
            ErrorMessage(
                session_id=self.session_id,
                turn_id=_uuid(turn_id) if turn_id else None,
                code=code,
                message=message,
                retryable=retryable,
            )
        )


async def _reject_session_start(
    websocket: WebSocket,
    sender: WebSocketSender,
    *,
    code: ErrorCode,
    message: str,
    close_code: int,
    retryable: bool = False,
) -> None:
    with contextlib.suppress(Exception):
        await sender.send_model(ErrorMessage(code=code, message=message, retryable=retryable))
    with contextlib.suppress(Exception):
        await websocket.close(code=close_code)


@router.websocket("/ai/ws")
async def voice_websocket(websocket: WebSocket) -> None:
    await websocket.accept()
    sender = WebSocketSender(websocket)
    container = websocket.app.state.container
    timeout = container.settings.session_start_timeout_seconds
    try:
        first_message = await asyncio.wait_for(websocket.receive(), timeout=timeout)
        if first_message["type"] == "websocket.disconnect":
            raise WebSocketDisconnect(first_message.get("code", 1000))
        first = first_message.get("text")
        if not isinstance(first, str):
            raise ValueError("session.start must be a text frame")
        session_start = SessionStart.model_validate_json(first)
    except TimeoutError:
        await _reject_session_start(
            websocket,
            sender,
            code=ErrorCode.SESSION_START_TIMEOUT,
            message="session.start was not received in time",
            close_code=4408,
            retryable=True,
        )
        return
    except (ValidationError, ValueError, WebSocketDisconnect):
        await _reject_session_start(
            websocket,
            sender,
            code=ErrorCode.PROTOCOL_ERROR,
            message="the first message must be a valid session.start",
            close_code=4400,
        )
        return

    try:
        claims = container.token_verifier().verify(session_start.access_token)
    except (TokenValidationError, ValueError):
        await _reject_session_start(
            websocket,
            sender,
            code=ErrorCode.AUTHENTICATION_FAILED,
            message="AI access token verification failed",
            close_code=4401,
        )
        return

    try:
        speech = container.create_speech_client()
        session = VoiceSession(
            websocket=websocket,
            container=container,
            session_id=uuid4(),
            store_id=claims.store_id,
            session_start=session_start,
            speech=speech,
        )
        await session.run()
    except WebSocketDisconnect:
        return
    except Exception:
        logger.exception("voice WebSocket session failed")
        await _reject_session_start(
            websocket,
            sender,
            code=ErrorCode.CLOVA_UNAVAILABLE,
            message="voice streaming service is unavailable",
            close_code=1011,
            retryable=True,
        )
