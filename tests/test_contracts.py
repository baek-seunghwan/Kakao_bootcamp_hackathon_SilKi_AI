from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import ValidationError

from silki_ai.config import Settings
from silki_ai.contracts import (
    CLIENT_MESSAGE_ADAPTER,
    SERVER_MESSAGE_ADAPTER,
    CartContext,
    GeminiQuery,
    MenuCandidate,
    MenuCandidates,
    ReindexRequest,
    SearchAttributes,
    SessionStart,
    SttPartial,
)


def test_client_message_accepts_camel_case_and_serializes_public_contract() -> None:
    message = CLIENT_MESSAGE_ADAPTER.validate_python(
        {
            "type": "session.start",
            "accessToken": "signed-token",
            "basedOnCartVersion": 7,
            "cartItems": [{"menuId": "menu-1", "quantity": 2, "optionIds": []}],
        }
    )

    assert isinstance(message, SessionStart)
    assert message.based_on_cart_version == 7
    assert message.model_dump(mode="json", by_alias=True) == {
        "type": "session.start",
        "accessToken": "signed-token",
        "basedOnCartVersion": 7,
        "cartItems": [{"menuId": "menu-1", "quantity": 2, "optionIds": []}],
    }


def test_cart_context_rejects_invalid_versions_and_unknown_fields() -> None:
    session_id = str(uuid4())
    with pytest.raises(ValidationError):
        CartContext.model_validate(
            {
                "type": "cart.context",
                "sessionId": session_id,
                "basedOnCartVersion": -1,
                "cartItems": [],
            }
        )

    with pytest.raises(ValidationError):
        CartContext.model_validate(
            {
                "type": "cart.context",
                "sessionId": session_id,
                "basedOnCartVersion": 1,
                "cartItems": [],
                "authoritative": True,
            }
        )

    for invalid_version in (True, "1"):
        with pytest.raises(ValidationError):
            CartContext.model_validate(
                {
                    "type": "cart.context",
                    "sessionId": session_id,
                    "basedOnCartVersion": invalid_version,
                    "cartItems": [],
                }
            )


def test_gemini_schema_cannot_select_or_mutate_menu_and_cart() -> None:
    result = GeminiQuery.model_validate(
        {
            "search_query": "차갑고 달지 않은 음료",
            "attributes": {
                "temperature": "ice",
                "sweetness": "low",
                "excluded_tags": ["sweet"],
            },
        }
    )
    assert result.search_query == "차갑고 달지 않은 음료"
    assert result.quantity == 1
    assert "search_query" in GeminiQuery.response_json_schema()["properties"]

    with pytest.raises(ValidationError):
        GeminiQuery.model_validate(
            {
                "search_query": "아메리카노",
                "attributes": {},
                "menuId": "menu-1",
                "cartAction": "add",
            }
        )

    for invalid_quantity in (0, 100, "2", True):
        with pytest.raises(ValidationError):
            GeminiQuery.model_validate(
                {
                    "search_query": "아메리카노",
                    "quantity": invalid_quantity,
                    "attributes": {},
                }
            )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("temperature", "cold"),
        ("sweetness", "very_high"),
        ("caffeine", "decaf"),
    ],
)
def test_search_attributes_reject_noncanonical_filter_values(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        SearchAttributes.model_validate({field: value})


def test_session_start_accepts_normal_rs256_token_length() -> None:
    message = SessionStart(
        access_token="x" * 2048,
        based_on_cart_version=0,
    )

    assert len(message.access_token) == 2048


def test_blank_optional_environment_values_are_unset() -> None:
    settings = Settings(
        _env_file=None,
        clova_secret_key="",
        clova_keyword_file="",
        gemini_api_key="",
        internal_api_key="",
    )

    assert settings.clova_secret_key is None
    assert settings.clova_keyword_file is None
    assert settings.gemini_api_key is None
    assert settings.internal_api_key is None


def test_blank_required_jwt_issuer_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, jwt_issuer="")


def test_async_turn_events_keep_session_and_turn_ids_separate() -> None:
    session_id = uuid4()
    first_turn_id = uuid4()
    second_turn_id = uuid4()

    first = SttPartial(
        session_id=session_id,
        turn_id=first_turn_id,
        text="차가운",
    )
    second = SERVER_MESSAGE_ADAPTER.validate_python(
        {
            "type": "stt.partial",
            "sessionId": str(session_id),
            "turnId": str(second_turn_id),
            "text": "따뜻한",
        }
    )

    assert first.session_id == second.session_id
    assert first.turn_id != second.turn_id
    assert first.model_dump(mode="json", by_alias=True)["turnId"] == str(first_turn_id)


def test_menu_candidates_include_interpretation_cart_version() -> None:
    event = MenuCandidates(
        session_id=uuid4(),
        turn_id=uuid4(),
        based_on_cart_version=12,
        search_query="카페인이 적은 커피",
        attributes=SearchAttributes(caffeine="low"),
        candidates=[
            MenuCandidate(
                menu_id="decaf-1",
                name="디카페인 아메리카노",
                score=0.91,
                matched_attributes=["caffeine"],
            )
        ],
    )

    payload = event.model_dump(mode="json", by_alias=True)
    assert payload["basedOnCartVersion"] == 12
    assert "cartVersion" not in payload
    assert payload["quantity"] == 1
    assert payload["candidates"][0]["menuId"] == "decaf-1"


def test_reindex_request_is_idempotency_friendly() -> None:
    request = ReindexRequest(
        menu_ids=["menu-1", "menu-1", "menu-2"],
        source_revision=42,
        reason="menu_updated",
    )

    assert request.menu_ids == ["menu-1", "menu-2"]
    assert request.model_dump(by_alias=True)["sourceRevision"] == 42
