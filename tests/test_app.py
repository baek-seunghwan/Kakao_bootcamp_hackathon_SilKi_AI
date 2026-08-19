from __future__ import annotations

import asyncio
import struct
from types import SimpleNamespace

from fastapi.testclient import TestClient
from pydantic import SecretStr

from silki_ai.app import create_app
from silki_ai.clova import ClovaEvent, ClovaEventKind
from silki_ai.config import Settings
from silki_ai.contracts import (
    MenuCandidate,
    ReindexResponse,
    ReindexStatus,
    SearchAttributes,
)
from silki_ai.recommendation import RecommendationResult

SPEECH = struct.pack("<320h", *([2_000] * 320))
SILENCE = b"\x00" * 640


class FakeVerifier:
    def verify(self, token: str) -> SimpleNamespace:
        if token != "valid-token":
            raise ValueError("invalid token")
        return SimpleNamespace(store_id="store-1")


class FakeVad:
    def is_speech(self, frame: bytes, sample_rate: int) -> bool:
        assert sample_rate == 16_000
        return any(frame)


class FakeSpeech:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[ClovaEvent | None] = asyncio.Queue()
        self.partial_sent = False
        self.closed = False

    async def start(self) -> None:
        return None

    async def send_audio(self, frame: bytes) -> None:
        if any(frame) and not self.partial_sent:
            self.partial_sent = True
            await self.queue.put(
                ClovaEvent(
                    kind=ClovaEventKind.PARTIAL,
                    text="차갑고 안 단 음료",
                    position=0,
                    confidence=0.9,
                    epd_type="gap",
                )
            )

    async def flush(self, *, timeout_seconds: float) -> ClovaEvent:
        assert timeout_seconds == 0.2
        return ClovaEvent(
            kind=ClovaEventKind.FLUSHED,
            text="차갑고 안 단 음료",
            seq_id=1,
            endpoint=True,
            is_final=True,
        )

    async def events(self):
        while True:
            event = await self.queue.get()
            if event is None:
                return
            yield event

    def reset_transcript(self) -> None:
        return None

    async def close(self) -> None:
        self.closed = True
        await self.queue.put(None)


class MultiTurnFakeSpeech(FakeSpeech):
    def __init__(self) -> None:
        super().__init__()
        self.generation = 0

    def _text(self) -> str:
        return "첫 번째 음료" if self.generation == 0 else "두 번째 음료"

    async def send_audio(self, frame: bytes) -> None:
        if any(frame) and not self.partial_sent:
            self.partial_sent = True
            await self.queue.put(
                ClovaEvent(
                    kind=ClovaEventKind.PARTIAL,
                    text=self._text(),
                    position=0,
                    generation=self.generation,
                )
            )

    async def flush(self, *, timeout_seconds: float) -> ClovaEvent:
        current_generation = self.generation
        text = self._text()
        self.generation += 1
        self.partial_sent = False
        return ClovaEvent(
            kind=ClovaEventKind.FLUSHED,
            text=text,
            seq_id=current_generation + 1,
            endpoint=True,
            is_final=True,
            generation=current_generation,
        )


class FailingStartSpeech(FakeSpeech):
    async def start(self) -> None:
        raise RuntimeError("provider unavailable")


class FakeRecommendationService:
    async def recommend(self, *, store_id: str, transcript: str) -> RecommendationResult:
        assert store_id == "store-1"
        assert transcript == "차갑고 안 단 음료"
        return RecommendationResult(
            search_query="차갑고 당도가 낮은 음료",
            quantity=2,
            attributes=SearchAttributes(temperature="ice", sweetness="low"),
            degraded=False,
            candidates=(MenuCandidate(menu_id="menu-1", name="제로 아이스티", score=0.82),),
        )


class ReorderingRecommendationService:
    async def recommend(self, *, store_id: str, transcript: str) -> RecommendationResult:
        if transcript.startswith("첫"):
            await asyncio.sleep(0.05)
            menu_id = "first-menu"
        else:
            menu_id = "second-menu"
        return RecommendationResult(
            search_query=transcript,
            quantity=1,
            attributes=SearchAttributes(),
            degraded=False,
            candidates=(MenuCandidate(menu_id=menu_id, name=transcript, score=0.9),),
        )


class FakeReindexService:
    async def reindex(self, store_id: str, request) -> ReindexResponse:
        return ReindexResponse(
            store_id=store_id,
            source_revision=request.source_revision,
            indexed_count=len(request.menu_ids),
            deleted_count=0,
            status=ReindexStatus.PROCESSED,
        )


class FakeContainer:
    def __init__(self) -> None:
        self.settings = Settings(
            environment="test",
            internal_api_key=SecretStr("internal-secret"),
            clova_flush_timeout_seconds=0.2,
        )
        self.speech = FakeSpeech()
        self.recommendation_service = FakeRecommendationService()
        self.reindex_service = FakeReindexService()
        self.started = False

    async def start(self) -> None:
        self.started = True

    async def close(self) -> None:
        self.started = False

    async def readiness(self) -> dict[str, bool]:
        return {"test": self.started}

    def token_verifier(self) -> FakeVerifier:
        return FakeVerifier()

    def create_speech_client(self) -> FakeSpeech:
        return self.speech

    def create_vad(self) -> FakeVad:
        return FakeVad()


def _receive_until(websocket, event_type: str) -> tuple[dict, list[dict]]:
    seen: list[dict] = []
    while True:
        event = websocket.receive_json()
        seen.append(event)
        if event["type"] == event_type:
            return event, seen


def test_streaming_session_keeps_session_and_turn_correlation() -> None:
    container = FakeContainer()
    app = create_app(settings=container.settings, container=container)

    with TestClient(app) as client:
        with client.websocket_connect("/ai/ws") as websocket:
            websocket.send_json(
                {
                    "type": "session.start",
                    "accessToken": "valid-token",
                    "basedOnCartVersion": 7,
                    "cartItems": [],
                }
            )
            ready = websocket.receive_json()
            assert ready["type"] == "session.ready"

            websocket.send_bytes(SPEECH)
            started, prelude = _receive_until(websocket, "turn.started")
            assert prelude[0]["type"] == "turn.started"
            assert started["sessionId"] == ready["sessionId"]
            assert started["basedOnCartVersion"] == 7

            # Complete transcript uses the 1.5 second silence path.
            websocket.send_bytes(SILENCE * 75)
            candidates, events = _receive_until(websocket, "menu.candidates")
            turn_events = [event for event in events if "turnId" in event]
            assert all(event["turnId"] == started["turnId"] for event in turn_events)
            assert candidates["sessionId"] == ready["sessionId"]
            assert candidates["basedOnCartVersion"] == 7
            assert candidates["candidates"][0]["menuId"] == "menu-1"
            assert candidates["degraded"] is False

            websocket.send_json(
                {
                    "type": "session.end",
                    "sessionId": ready["sessionId"],
                    "reason": "client_closed",
                }
            )

    assert container.speech.closed is True


def test_out_of_order_search_results_remain_bound_to_their_turns() -> None:
    container = FakeContainer()
    container.speech = MultiTurnFakeSpeech()
    container.recommendation_service = ReorderingRecommendationService()
    app = create_app(settings=container.settings, container=container)

    with TestClient(app) as client:
        with client.websocket_connect("/ai/ws") as websocket:
            websocket.send_json(
                {
                    "type": "session.start",
                    "accessToken": "valid-token",
                    "basedOnCartVersion": 7,
                    "cartItems": [],
                }
            )
            ready = websocket.receive_json()
            observed: list[dict] = []

            websocket.send_bytes(SPEECH)
            first_started, seen = _receive_until(websocket, "turn.started")
            observed.extend(seen)
            websocket.send_bytes(SILENCE * 75)
            _, seen = _receive_until(websocket, "turn.final")
            observed.extend(seen)

            websocket.send_json(
                {
                    "type": "cart.context",
                    "sessionId": ready["sessionId"],
                    "basedOnCartVersion": 8,
                    "cartItems": [],
                }
            )
            websocket.send_bytes(SPEECH)
            second_started, seen = _receive_until(websocket, "turn.started")
            observed.extend(seen)
            websocket.send_bytes(SILENCE * 75)
            _, seen = _receive_until(websocket, "turn.final")
            observed.extend(seen)

            candidate_events = [event for event in observed if event["type"] == "menu.candidates"]
            while len(candidate_events) < 2:
                event = websocket.receive_json()
                if event["type"] == "menu.candidates":
                    candidate_events.append(event)

            by_turn = {event["turnId"]: event for event in candidate_events}
            assert by_turn[first_started["turnId"]]["basedOnCartVersion"] == 7
            assert by_turn[first_started["turnId"]]["candidates"][0]["menuId"] == "first-menu"
            assert by_turn[second_started["turnId"]]["basedOnCartVersion"] == 8
            assert by_turn[second_started["turnId"]]["candidates"][0]["menuId"] == "second-menu"

            websocket.send_json({"type": "session.end", "sessionId": ready["sessionId"]})


def test_internal_reindex_requires_service_key() -> None:
    container = FakeContainer()
    app = create_app(settings=container.settings, container=container)
    payload = {"menuIds": ["m-1"], "sourceRevision": 3, "reason": "menu.updated"}

    with TestClient(app) as client:
        denied = client.post("/ai/internal/v1/stores/s-1/reindex", json=payload)
        accepted = client.post(
            "/ai/internal/v1/stores/s-1/reindex",
            json=payload,
            headers={"X-Internal-API-Key": "internal-secret"},
        )

    assert denied.status_code == 401
    assert accepted.status_code == 200
    assert accepted.json()["sourceRevision"] == 3


def test_binary_first_frame_gets_typed_protocol_error() -> None:
    container = FakeContainer()
    app = create_app(settings=container.settings, container=container)

    with TestClient(app) as client:
        with client.websocket_connect("/ai/ws") as websocket:
            websocket.send_bytes(SPEECH)
            error = websocket.receive_json()

    assert error == {
        "type": "error",
        "code": "protocol_error",
        "message": "the first message must be a valid session.start",
        "retryable": False,
    }


def test_speech_start_failure_closes_client_and_returns_provider_error() -> None:
    container = FakeContainer()
    container.speech = FailingStartSpeech()
    app = create_app(settings=container.settings, container=container)

    with TestClient(app) as client:
        with client.websocket_connect("/ai/ws") as websocket:
            websocket.send_json(
                {
                    "type": "session.start",
                    "accessToken": "valid-token",
                    "basedOnCartVersion": 0,
                    "cartItems": [],
                }
            )
            error = websocket.receive_json()

    assert error["code"] == "clova_unavailable"
    assert error["retryable"] is True
    assert container.speech.closed is True


def test_cart_context_version_cannot_move_backwards() -> None:
    container = FakeContainer()
    app = create_app(settings=container.settings, container=container)

    with TestClient(app) as client:
        with client.websocket_connect("/ai/ws") as websocket:
            websocket.send_json(
                {
                    "type": "session.start",
                    "accessToken": "valid-token",
                    "basedOnCartVersion": 7,
                    "cartItems": [],
                }
            )
            ready = websocket.receive_json()
            websocket.send_json(
                {
                    "type": "cart.context",
                    "sessionId": ready["sessionId"],
                    "basedOnCartVersion": 6,
                    "cartItems": [],
                }
            )
            error = websocket.receive_json()
            websocket.send_json(
                {
                    "type": "session.end",
                    "sessionId": ready["sessionId"],
                }
            )

    assert error["code"] == "stale_cart_context"
    assert error["sessionId"] == ready["sessionId"]
    assert error["retryable"] is True


def test_health_endpoints_use_container_readiness() -> None:
    container = FakeContainer()
    app = create_app(settings=container.settings, container=container)

    with TestClient(app) as client:
        assert client.get("/health/live").json() == {"status": "ok"}
        assert client.get("/health/ready").status_code == 200
