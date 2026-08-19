"""로컬 테스트용 재색인 스크립트.

Spring 없이 AI 서비스 내부 로직을 직접 호출해서 pgvector 테이블을 채웁니다.

사용법:
    PYTHONPATH=. uv run python scripts/dev_reindex.py store-1

처음 실행하면 ko-sroberta 모델(약 500MB)을 Hugging Face에서 받으므로
몇 분 걸릴 수 있습니다. 두 번째부터는 캐시를 씁니다.
"""

from __future__ import annotations

import asyncio
import sys

from silki_ai.config import Settings
from silki_ai.container import ApplicationContainer
from silki_ai.contracts import ReindexRequest


async def main(store_id: str, revision: int) -> None:
    settings = Settings(auto_create_schema=True)
    container = ApplicationContainer(settings)

    print(f"DB 연결: {settings.database_url}")
    await container.start()
    print("ai.menu_embeddings / ai.reindex_state 준비 완료")

    try:
        menus = await container.menu_store.fetch_source_menus(store_id, None)
        available = [menu for menu in menus if menu.is_available]
        print(f"\n'{store_id}' 메뉴 {len(menus)}개 중 판매중 {len(available)}개를 색인합니다.")

        if not menus:
            print("메뉴가 없습니다. 001_seed_menus.sql 을 먼저 실행했는지 확인하세요.")
            return

        print("\n임베딩할 검색 문서 예시 (첫 번째 메뉴):")
        print("-" * 60)
        from silki_ai.embeddings import build_menu_search_text

        print(build_menu_search_text(available[0]))
        print("-" * 60)

        print("\n임베딩 생성 중... (첫 실행은 모델 다운로드로 오래 걸립니다)")
        response = await container.reindex_service.reindex(
            store_id, ReindexRequest(source_revision=revision, reason="local dev seed")
        )
        print(
            f"\n결과: status={response.status.value} "
            f"indexed={response.indexed_count} deleted={response.deleted_count}"
        )
        if response.status.value == "ignored_stale":
            print(
                "이미 같거나 더 높은 리비전이 색인돼 있습니다. "
                f"더 큰 숫자로 다시 실행하세요: python scripts/dev_reindex.py {store_id} {revision + 1}"
            )
    finally:
        await container.close()


if __name__ == "__main__":
    store = sys.argv[1] if len(sys.argv) > 1 else "store-1"
    rev = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    asyncio.run(main(store, rev))
