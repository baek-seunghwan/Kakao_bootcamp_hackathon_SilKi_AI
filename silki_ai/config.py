"""Application configuration loaded from environment variables.

The defaults are suitable for local development. Production secrets are intentionally
optional here so importing the application (and running unit tests) never requires
access to an external secret store. Components that use a secret validate its
presence when they are constructed.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

JWT_ALGORITHM = "RS256"


class Settings(BaseSettings):
    """Runtime settings for the Silki AI service."""

    model_config = SettingsConfigDict(
        env_prefix="SILKI_AI_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "silki-ai"
    environment: Literal["local", "test", "staging", "production"] = "local"
    log_level: str = "INFO"

    session_start_timeout_seconds: float = Field(default=3.0, gt=0)
    websocket_idle_timeout_seconds: float = Field(default=120.0, gt=0)

    jwt_public_key: str = ""
    jwt_algorithms: tuple[str, ...] = (JWT_ALGORITHM,)
    jwt_audience: str = Field(default="ai-ws", min_length=1, max_length=256)
    jwt_issuer: str = Field(default="silki-be", min_length=1, max_length=256)
    jwt_leeway_seconds: int = Field(default=5, ge=0, le=60)
    jwt_max_ttl_seconds: int = Field(default=180, gt=0, le=180)

    audio_sample_rate_hz: Literal[16000] = 16000
    audio_channels: Literal[1] = 1
    audio_sample_width_bytes: Literal[2] = 2
    audio_byte_order: Literal["little"] = "little"
    audio_frame_duration_ms: int = Field(default=20, ge=10, le=100)
    vad_aggressiveness: Literal[0, 1, 2, 3] = 2

    turn_silence_seconds: float = Field(default=1.5, gt=0)
    turn_incomplete_silence_seconds: float = Field(default=2.5, gt=0)
    clova_flush_timeout_seconds: float = Field(default=2.0, gt=0)

    clova_grpc_target: str = "clovaspeech-gw.ncloud.com:50051"
    clova_secret_key: SecretStr | None = None
    clova_language: Literal["ko", "en", "ja"] = "ko"
    clova_semantic_epd: bool = True
    clova_keyword_boosting_enabled: bool = True
    clova_keyword_weight: float = Field(default=5.0, ge=0, le=5)
    clova_keyword_file: Path | None = None

    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_timeout_seconds: float = Field(default=3.0, gt=0)

    database_url: str = "postgresql://silki:silki@localhost:5432/silki"
    menu_source_table: str = "public.ai_menu_source"
    embedding_table: str = "ai.menu_embeddings"
    reindex_state_table: str = "ai.reindex_state"
    embedding_dimension: int = Field(default=768, gt=0)
    embedding_preload: bool = False
    auto_create_schema: bool = False
    embedding_model_name: str = "jhgan/ko-sroberta-multitask"
    search_top_k: int = Field(default=3, ge=1, le=20)
    search_score_threshold: float = Field(default=0.45, ge=0, le=1)

    internal_api_key: SecretStr | None = None

    @field_validator("jwt_public_key", mode="before")
    @classmethod
    def restore_pem_newlines(cls, value: object) -> object:
        """Allow a PEM key to be supplied as a single-line environment value."""

        if isinstance(value, str):
            return value.replace("\\n", "\n").strip()
        return value

    @field_validator("jwt_audience", "jwt_issuer", mode="before")
    @classmethod
    def strip_required_jwt_identifiers(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator(
        "clova_secret_key",
        "clova_keyword_file",
        "gemini_api_key",
        "internal_api_key",
        mode="before",
    )
    @classmethod
    def blank_optional_values_are_unset(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("vad_aggressiveness", mode="before")
    @classmethod
    def coerce_vad_aggressiveness(cls, value: object) -> object:
        """Convert integer environment variables before validating the allowed range."""

        if isinstance(value, str) and value.strip().isdigit():
            return int(value)
        return value

    @field_validator("audio_frame_duration_ms")
    @classmethod
    def require_webrtcvad_compatible_frame_duration(cls, value: int) -> int:
        """Reject frame lengths that make WebRTC VAD fail for every frame."""

        if value not in {10, 20, 30}:
            raise ValueError("audio_frame_duration_ms must be one of 10, 20, or 30 for WebRTC VAD")
        return value

    @field_validator("jwt_algorithms")
    @classmethod
    def require_asymmetric_algorithms(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(dict.fromkeys(algorithm.upper() for algorithm in value))
        if normalized != (JWT_ALGORITHM,):
            raise ValueError("JWT algorithms must contain RS256 only")
        return normalized

    @model_validator(mode="after")
    def validate_timeouts(self) -> Settings:
        if self.turn_incomplete_silence_seconds < self.turn_silence_seconds:
            raise ValueError(
                "turn_incomplete_silence_seconds must be greater than or equal to "
                "turn_silence_seconds"
            )
        if self.websocket_idle_timeout_seconds <= self.session_start_timeout_seconds:
            raise ValueError(
                "websocket_idle_timeout_seconds must exceed session_start_timeout_seconds"
            )
        return self

    @property
    def pcm_frame_bytes(self) -> int:
        """Expected bytes in one PCM frame at the configured frame duration."""

        samples = self.audio_sample_rate_hz * self.audio_frame_duration_ms // 1000
        return samples * self.audio_channels * self.audio_sample_width_bytes


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide immutable-by-convention settings instance."""

    return Settings()
