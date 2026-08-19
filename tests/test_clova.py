from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from silki_ai.clova import (
    _STOP,
    CLOVA_MAX_KEYWORD_WEIGHT,
    ClovaAudioFormatError,
    ClovaEvent,
    ClovaEventKind,
    ClovaStreamingClient,
    TranscriptAssembler,
    build_keyword_boosting_config,
    load_clova_keywords,
    normalize_clova_keywords,
    parse_clova_response,
)


@dataclass
class NestConfig:
    config: str


@dataclass
class NestData:
    chunk: bytes
    extra_contents: str


@dataclass
class NestRequest:
    type: int
    config: NestConfig | None = None
    data: NestData | None = None


class RequestType:
    CONFIG = 0
    DATA = 1


PB2 = SimpleNamespace(
    NestConfig=NestConfig,
    NestData=NestData,
    NestRequest=NestRequest,
    RequestType=RequestType,
)


class FakeChannel:
    def __init__(self) -> None:
        self.closed = False

    async def close(self) -> None:
        self.closed = True


class FakeStub:
    def __init__(self) -> None:
        self.requests: list[NestRequest] = []
        self.metadata = None

    def recognize(self, requests, *, metadata):
        self.metadata = metadata

        async def responses():
            async for request in requests:
                self.requests.append(request)
                if request.type != RequestType.DATA:
                    continue
                extra = json.loads(request.data.extra_contents)
                if extra["epFlag"]:
                    payload = {
                        "responseType": ["transcription"],
                        "transcription": {
                            "text": " 주세요",
                            "position": 5,
                            "confidence": 0.97,
                            "epFlag": True,
                            "seqId": extra["seqId"],
                            "epdType": "endPoint",
                        },
                    }
                else:
                    payload = {
                        "responseType": ["transcription"],
                        "transcription": {
                            "text": "커피 한잔",
                            "position": 0,
                            "confidence": 0.91,
                            "epFlag": False,
                            "seqId": 0,
                            "epdType": "period",
                        },
                    }
                yield SimpleNamespace(contents=json.dumps(payload, ensure_ascii=False))

        return responses()


def test_parser_exposes_turn_correlation_fields() -> None:
    event = parse_clova_response(
        {
            "responseType": ["transcription"],
            "transcription": {
                "text": "라떼",
                "position": 3,
                "confidence": 0.9,
                "epFlag": True,
                "seqId": 42,
                "epdType": "endPoint",
            },
        }
    )

    assert event is not None
    assert event.kind is ClovaEventKind.FLUSHED
    assert event.text == "라떼"
    assert event.position == 3
    assert event.confidence == pytest.approx(0.9)
    assert event.seq_id == 42
    assert event.endpoint is True
    assert event.ep_flag is True
    assert event.is_final is True


def test_semantic_epd_result_is_partial_not_application_final() -> None:
    event = parse_clova_response(
        {
            "responseType": ["semanticEpd"],
            "semanticEpd": {
                "text": "달달한 음료",
                "position": 0,
                "epFlag": False,
                "seqId": 0,
                "epdType": "gap",
            },
        }
    )
    assert event is not None
    assert event.kind is ClovaEventKind.PARTIAL
    assert event.is_final is False


def test_config_failure_is_exposed_as_provider_error() -> None:
    event = parse_clova_response(
        {
            "responseType": ["config"],
            "config": {
                "status": "Failure",
                "semanticEpd": {"status": "Unknown key"},
            },
        }
    )

    assert event is not None
    assert event.kind is ClovaEventKind.ERROR
    assert "Failure" in (event.error or "")


def test_transcript_assembler_honors_absolute_position() -> None:
    assembler = TranscriptAssembler()
    assert assembler.apply("커피", 0) == "커피"
    assert assembler.apply(" 한잔", 2) == "커피 한잔"
    assert assembler.apply("두잔", 3) == "커피 두잔"


def test_transcript_assembler_uses_new_origin_after_flush() -> None:
    assembler = TranscriptAssembler()
    assert assembler.apply("첫 번째", 12) == "첫 번째"
    assembler.reset()
    assert assembler.apply("두 번째", 19) == "두 번째"


def test_stream_client_requires_bounded_queues() -> None:
    client = ClovaStreamingClient(
        secret_key="test-secret",
        request_queue_maxsize=1,
        event_queue_maxsize=2,
    )

    assert client._requests.maxsize == 1
    assert client._events.maxsize == 2

    with pytest.raises(ValueError, match="queue sizes must be positive"):
        ClovaStreamingClient(secret_key="test-secret", request_queue_maxsize=0)


def test_keyword_boosting_normalizes_deduplicates_and_uses_max_weight() -> None:
    config = build_keyword_boosting_config(
        [" 아이스   아메리카노 ", "아이스 아메리카노", "아아"]
    )

    assert normalize_clova_keywords([" 라떼 ", "라떼", "카페 라떼"]) == (
        "라떼",
        "카페 라떼",
    )
    assert config == {
        "useDomainBoostings": False,
        "keywordBoosting": {
            "boostings": [
                {
                    "words": "아이스 아메리카노,아아",
                    "weight": CLOVA_MAX_KEYWORD_WEIGHT,
                }
            ]
        },
    }


def test_keyword_boosting_rejects_provider_invalid_values() -> None:
    with pytest.raises(ValueError, match="cannot contain a comma"):
        build_keyword_boosting_config(["라떼,아메리카노"])
    with pytest.raises(ValueError, match="between 0 and 5"):
        build_keyword_boosting_config(["라떼"], weight=5.1)


def test_packaged_keyword_list_contains_clean_unique_20_menu_terms() -> None:
    keywords = load_clova_keywords()

    assert len(keywords) == 743
    assert len(set(keywords)) == len(keywords)
    assert "아이스 아메리카노" in keywords
    assert "아아" in keywords


@pytest.mark.asyncio
async def test_close_discards_full_queues_without_blocking() -> None:
    client = ClovaStreamingClient(
        secret_key="test-secret",
        request_queue_maxsize=1,
        event_queue_maxsize=1,
    )
    client._started = True
    client._requests.put_nowait(object())
    client._events.put_nowait(ClovaEvent(kind=ClovaEventKind.PARTIAL, text="대기 중"))

    await client.close()

    assert await client._requests.get() is _STOP
    with pytest.raises(StopAsyncIteration):
        await client.next_event()


@pytest.mark.asyncio
async def test_stream_stays_open_across_audio_and_flush() -> None:
    channel = FakeChannel()
    stub = FakeStub()
    client = ClovaStreamingClient(
        secret_key="test-secret",
        pb2_module=PB2,
        pb2_grpc_module=SimpleNamespace(),
        channel_factory=lambda _target: channel,
        stub_factory=lambda _channel: stub,
    )

    await client.start()
    await client.send_audio(b"\x01\x00" * 320)
    partial = await client.next_event()
    assert partial.kind is ClovaEventKind.PARTIAL
    final = await client.flush(seq_id=7, timeout_seconds=1)

    assert final.kind is ClovaEventKind.FLUSHED
    assert final.seq_id == 7
    assert final.text == "커피 한잔 주세요"
    assert final.generation == 0
    assert client.generation == 1
    assert client.started is True
    assert stub.metadata == (("authorization", "Bearer test-secret"),)
    assert stub.requests[0].type == RequestType.CONFIG
    config = json.loads(stub.requests[0].config.config)
    assert config["transcription"]["language"] == "ko"
    assert "semanticEpd" in config
    flush_request = stub.requests[-1]
    assert json.loads(flush_request.data.extra_contents) == {"seqId": 7, "epFlag": True}
    assert flush_request.data.chunk == b"\x00" * 640

    await client.send_audio(b"\x01\x00" * 320)
    next_turn = await client.next_event()
    assert next_turn.generation == 1
    assert next_turn.text == "커피 한잔"

    # The correlated final is delivered only to flush(), never to the generic
    # partial stream where it could be attached to a later application turn.
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(client.next_event(), timeout=0.01)

    await client.close()
    assert channel.closed is True


@pytest.mark.asyncio
async def test_stream_config_sends_direct_keyword_boosting() -> None:
    channel = FakeChannel()
    stub = FakeStub()
    client = ClovaStreamingClient(
        secret_key="test-secret",
        boosting_keywords=["아이스 아메리카노", "아아"],
        keyword_boosting_weight=5,
        pb2_module=PB2,
        pb2_grpc_module=SimpleNamespace(),
        channel_factory=lambda _target: channel,
        stub_factory=lambda _channel: stub,
    )

    await client.start()
    await client.send_audio(b"\x01\x00" * 320)
    await client.next_event()
    config = json.loads(stub.requests[0].config.config)

    assert config["useDomainBoostings"] is False
    assert config["keywordBoosting"]["boostings"] == [
        {"words": "아이스 아메리카노,아아", "weight": 5.0}
    ]
    await client.close()


@pytest.mark.asyncio
async def test_semantic_epd_can_be_disabled() -> None:
    channel = FakeChannel()
    stub = FakeStub()
    client = ClovaStreamingClient(
        secret_key="test-secret",
        semantic_epd={},
        pb2_module=PB2,
        pb2_grpc_module=SimpleNamespace(),
        channel_factory=lambda _target: channel,
        stub_factory=lambda _channel: stub,
    )

    await client.start()
    await client.send_audio(b"\x01\x00" * 320)
    await client.next_event()
    config = json.loads(stub.requests[0].config.config)

    assert "semanticEpd" not in config
    await client.close()


@pytest.mark.asyncio
async def test_audio_requires_complete_twenty_millisecond_frames() -> None:
    client = ClovaStreamingClient(
        secret_key="test-secret",
        pb2_module=PB2,
        pb2_grpc_module=SimpleNamespace(),
        channel_factory=lambda _target: FakeChannel(),
        stub_factory=lambda _channel: FakeStub(),
    )
    await client.start()
    with pytest.raises(ClovaAudioFormatError):
        await client.send_audio(b"odd")
    await client.close()
