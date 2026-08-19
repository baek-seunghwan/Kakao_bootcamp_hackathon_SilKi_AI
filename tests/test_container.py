from __future__ import annotations

from pydantic import SecretStr

from silki_ai.config import Settings
from silki_ai.container import ApplicationContainer


def test_container_respects_semantic_epd_disable_flag() -> None:
    settings = Settings(
        _env_file=None,
        clova_secret_key=SecretStr("test-secret"),
        clova_semantic_epd=False,
    )
    container = ApplicationContainer(settings)

    speech = container.create_speech_client()

    assert speech.semantic_epd == {}


def test_container_configures_semantic_epd_as_transcription_hint_only() -> None:
    settings = Settings(
        _env_file=None,
        clova_secret_key=SecretStr("test-secret"),
        clova_semantic_epd=True,
        turn_silence_seconds=1.5,
    )
    container = ApplicationContainer(settings)

    speech = container.create_speech_client()

    assert speech.semantic_epd["gapThreshold"] == 1500
