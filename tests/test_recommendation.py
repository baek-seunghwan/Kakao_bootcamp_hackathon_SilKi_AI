from __future__ import annotations

from silki_ai.contracts import GeminiQuery, MenuCandidate, SearchAttributes
from silki_ai.nlp import QueryNormalizationResult
from silki_ai.recommendation import MenuRecommendationService


class FakeNormalizer:
    async def normalize(self, transcript: str) -> QueryNormalizationResult:
        assert transcript == "차갑고 안 단 음료"
        return QueryNormalizationResult(
            query=GeminiQuery(
                search_query="차갑고 당도가 낮은 음료",
                attributes=SearchAttributes(temperature="ice", sweetness="low"),
            ),
            degraded=False,
        )


class FakeEmbedder:
    async def embed_one(self, text: str) -> list[float]:
        assert text == "차갑고 당도가 낮은 음료"
        return [0.1, 0.2]


class FakeStore:
    def __init__(self) -> None:
        self.store_id = ""

    async def search(self, **kwargs: object) -> list[MenuCandidate]:
        self.store_id = str(kwargs["store_id"])
        assert kwargs["query_vector"] == [0.1, 0.2]
        assert kwargs["limit"] == 3
        return [
            MenuCandidate(menu_id="m-1", name="제로 아이스티", score=0.8),
        ]


async def test_recommendation_pipeline_returns_candidates_without_cart_actions() -> None:
    store = FakeStore()
    service = MenuRecommendationService(
        FakeNormalizer(),  # type: ignore[arg-type]
        FakeEmbedder(),  # type: ignore[arg-type]
        store,
        top_k=3,
        score_threshold=0.2,
    )

    result = await service.recommend(store_id="store-7", transcript="차갑고 안 단 음료")

    assert store.store_id == "store-7"
    assert result.candidates[0].menu_id == "m-1"
    assert result.attributes.sweetness == "low"
    assert not hasattr(result, "cart_action")
