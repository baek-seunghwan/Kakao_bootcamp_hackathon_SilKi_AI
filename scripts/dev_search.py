"""로컬 테스트용 대화형 메뉴 검색 스크립트.

문장을 입력하면 파이프라인 각 단계를 눈으로 볼 수 있습니다.
  1. 속성 추출 (Gemini 키가 없으면 규칙 기반 폴백)
  2. 검색 문장 임베딩
  3. pgvector 유사도 검색 결과와 점수

사용법:
    PYTHONPATH=. uv run python scripts/dev_search.py store-1

옵션:
    --no-filter   속성 필터를 끄고 벡터 유사도만으로 검색 (필터 영향 비교용)
    --threshold X 임계값을 바꿔서 검색 (기본 0.45)
"""

from __future__ import annotations

import argparse
import asyncio

from silki_ai.config import Settings
from silki_ai.container import ApplicationContainer
from silki_ai.contracts import SearchAttributes

EXAMPLES = [
    "달달한 커피 한 잔 주세요",
    "카페인이 적은 커피 줘",
    "차갑고 안 단 음료",
    "따뜻하고 카페인 없는 거",
    "초콜릿 빼고 달달한 거",
    "아이스 아메리카노 두 잔",
]


def _print_attributes(attributes: SearchAttributes) -> None:
    fields = {
        "category": attributes.category,
        "temperature": attributes.temperature,
        "sweetness": attributes.sweetness,
        "caffeine": attributes.caffeine,
        "flavor_tags": attributes.flavor_tags or None,
        "excluded_tags": attributes.excluded_tags or None,
    }
    active = {key: value for key, value in fields.items() if value}
    print(f"  추출된 속성: {active if active else '(없음)'}")


async def run_query(container, store_id: str, text: str, *, use_filter: bool, threshold: float) -> None:
    normalized = await container.query_normalizer.normalize(text)
    source = "규칙 기반 폴백" if normalized.degraded else "Gemini"
    print(f'\n  입력: "{text}"')
    print(f"  정제 질의: \"{normalized.search_query}\"  ({source})")
    _print_attributes(normalized.attributes)

    attributes = normalized.attributes if use_filter else SearchAttributes()
    vector = await container.embedder.embed_one(normalized.search_query)
    candidates = await container.menu_store.search(
        store_id=store_id,
        query_vector=vector,
        attributes=attributes,
        limit=5,
        score_threshold=threshold,
    )

    if not candidates:
        print(f"  결과: 없음 (no_match). 임계값 {threshold} 또는 속성 필터가 원인일 수 있습니다.")
        return

    print(f"  결과 {len(candidates)}개:")
    for rank, candidate in enumerate(candidates, start=1):
        bar = "█" * int(candidate.score * 30)
        matched = ",".join(candidate.matched_attributes) or "-"
        print(f"    {rank}. {candidate.score:.3f} {bar:<30} {candidate.name}  [{matched}]")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("store_id", nargs="?", default="store-1")
    parser.add_argument("--no-filter", action="store_true", help="속성 필터 없이 벡터 유사도만 사용")
    parser.add_argument("--threshold", type=float, default=0.45)
    args = parser.parse_args()

    container = ApplicationContainer(Settings())
    await container.start()

    try:
        print("모델 로딩 중...")
        await container.embedder.warmup()
        mode = "벡터만" if args.no_filter else "속성 필터 + 벡터"
        print(f"준비 완료. 검색 모드: {mode}, 임계값: {args.threshold}\n")

        print("=== 예시 문장 자동 실행 ===")
        for example in EXAMPLES:
            await run_query(
                container,
                args.store_id,
                example,
                use_filter=not args.no_filter,
                threshold=args.threshold,
            )

        print("\n\n=== 직접 입력 (빈 줄이면 종료) ===")
        while True:
            try:
                text = input("\n문장> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                break
            await run_query(
                container,
                args.store_id,
                text,
                use_filter=not args.no_filter,
                threshold=args.threshold,
            )
    finally:
        await container.close()


if __name__ == "__main__":
    asyncio.run(main())
