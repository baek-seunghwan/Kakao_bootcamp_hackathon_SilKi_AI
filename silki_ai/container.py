"""Application composition root for provider, database, and domain services."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from psycopg_pool import AsyncConnectionPool
from webrtcvad import Vad

from silki_ai.clova import ClovaStreamingClient, load_clova_keywords
from silki_ai.config import Settings
from silki_ai.embeddings import SentenceTransformerEmbedder
from silki_ai.nlp import GeminiQueryNormalizer
from silki_ai.pgvector_store import PgVectorMenuStore
from silki_ai.recommendation import MenuRecommendationService
from silki_ai.reindex import MenuReindexService
from silki_ai.security import AccessTokenVerifier


class ApplicationContainer:
    """Own long-lived resources and create connection-scoped speech clients."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.pool = AsyncConnectionPool(
            conninfo=settings.database_url,
            min_size=1,
            max_size=10,
            open=False,
        )
        self.menu_store = PgVectorMenuStore(
            self.pool,
            menu_table=settings.menu_source_table,
            embedding_table=settings.embedding_table,
            revision_table=settings.reindex_state_table,
            embedding_dimension=settings.embedding_dimension,
        )
        self.embedder = SentenceTransformerEmbedder(settings.embedding_model_name)
        prompt_candidates = (
            Path(__file__).resolve().parent / "prompts" / "query_refinement.ko.md",
            Path(__file__).resolve().parents[1] / "prompts" / "query_refinement.ko.md",
        )
        prompt_path = next((path for path in prompt_candidates if path.exists()), None)
        self.query_normalizer = GeminiQueryNormalizer(
            api_key=(
                settings.gemini_api_key.get_secret_value()
                if settings.gemini_api_key is not None
                else None
            ),
            model=settings.gemini_model,
            timeout_seconds=settings.gemini_timeout_seconds,
            prompt_path=prompt_path,
        )
        self.recommendation_service = MenuRecommendationService(
            self.query_normalizer,
            self.embedder,
            self.menu_store,
            top_k=min(settings.search_top_k, 3),
            score_threshold=settings.search_score_threshold,
        )
        self.reindex_service = MenuReindexService(self.menu_store, self.embedder)
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        await self.pool.open()
        try:
            if self.settings.auto_create_schema:
                await self.menu_store.initialize(create_extension=True)
            if self.settings.embedding_preload:
                await self.embedder.warmup()
        except Exception:
            await self.pool.close()
            raise
        self._started = True

    async def close(self) -> None:
        await self.query_normalizer.aclose()
        if not self.pool.closed:
            await self.pool.close()
        self._started = False

    async def readiness(self) -> dict[str, bool]:
        database_ready = False
        schema_ready = False
        menu_source_ready = False
        menu_source_exists = False
        if self._started and not self.pool.closed:
            try:
                await self.pool.check()
                database_ready = True
                async with self.pool.connection() as connection:
                    async with connection.cursor() as cursor:
                        await cursor.execute(
                            "SELECT "
                            "to_regclass(%s) IS NOT NULL, "
                            "to_regclass(%s) IS NOT NULL, "
                            "to_regclass(%s) IS NOT NULL",
                            (
                                self.settings.menu_source_table,
                                self.settings.embedding_table,
                                self.settings.reindex_state_table,
                            ),
                        )
                        row = await cursor.fetchone()
                        if row is not None:
                            menu_source_exists = bool(row[0])
                            schema_ready = all(bool(value) for value in row[1:])
            except Exception:
                database_ready = False
                schema_ready = False
                menu_source_exists = False
        if database_ready and menu_source_exists:
            try:
                await self.menu_store.check_source_contract()
                menu_source_ready = True
            except Exception:
                menu_source_ready = False
        try:
            self.token_verifier()
            jwt_verification_ready = True
        except (TypeError, ValueError):
            jwt_verification_ready = False
        return {
            "database": database_ready,
            "databaseSchema": schema_ready,
            "menuSourceRelation": menu_source_ready,
            "jwtVerificationKey": jwt_verification_ready,
            "clovaCredentials": bool(self.settings.clova_secret_key),
            "clovaProtocol": (
                importlib.util.find_spec("silki_ai.generated.nest_pb2") is not None
                and importlib.util.find_spec("silki_ai.generated.nest_pb2_grpc") is not None
            ),
            "internalApiCredentials": bool(self.settings.internal_api_key),
            "embeddingModel": (self.embedder.loaded if self.settings.embedding_preload else True),
        }

    def token_verifier(self) -> AccessTokenVerifier:
        return AccessTokenVerifier(
            self.settings.jwt_public_key,
            audience=self.settings.jwt_audience,
            algorithms=self.settings.jwt_algorithms,
            issuer=self.settings.jwt_issuer,
            leeway_seconds=self.settings.jwt_leeway_seconds,
            max_ttl_seconds=self.settings.jwt_max_ttl_seconds,
        )

    def create_speech_client(self) -> ClovaStreamingClient:
        secret = self.settings.clova_secret_key
        if secret is None:
            raise RuntimeError("CLOVA streaming credentials are not configured")
        semantic_epd: dict[str, Any] = {}
        if self.settings.clova_semantic_epd:
            semantic_epd = {
                "skipEmptyText": True,
                "useWordEpd": True,
                "usePeriodEpd": True,
                # This only helps CLOVA generate transcripts. TurnManager owns finalization.
                "gapThreshold": int(self.settings.turn_silence_seconds * 1000),
                "durationThreshold": 20_000,
                "syllableThreshold": 0,
            }
        boosting_keywords = (
            load_clova_keywords(self.settings.clova_keyword_file)
            if self.settings.clova_keyword_boosting_enabled
            else ()
        )
        return ClovaStreamingClient(
            secret_key=secret.get_secret_value(),
            target=self.settings.clova_grpc_target,
            language=self.settings.clova_language,
            semantic_epd=semantic_epd,
            boosting_keywords=boosting_keywords,
            keyword_boosting_weight=self.settings.clova_keyword_weight,
            frame_bytes=self.settings.pcm_frame_bytes,
        )

    def create_vad(self) -> Vad:
        return Vad(self.settings.vad_aggressiveness)
