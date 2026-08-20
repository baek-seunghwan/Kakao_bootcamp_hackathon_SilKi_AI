from __future__ import annotations

from uuid import uuid4

import pytest

from silki_ai.contracts import MenuCandidate, SearchAttributes
from silki_ai.dialog import (
    DialogClarificationDecision,
    DialogCompletedDecision,
    DialogNotReadyError,
    DialogPhase,
    DialogProposalDecision,
    DialogSearchRequest,
    StaleDialogError,
    VoiceOrderDialogAgent,
    deterministic_dialog_patch,
)
from silki_ai.recommendation import RecommendationResult


def result(
    *candidates: MenuCandidate,
    query: str,
    attributes: SearchAttributes | None = None,
    quantity: int = 1,
    degraded: bool = False,
) -> RecommendationResult:
    return RecommendationResult(
        search_query=query,
        quantity=quantity,
        attributes=attributes or SearchAttributes(),
        degraded=degraded,
        candidates=tuple(candidates),
    )


def candidate(menu_id: str, name: str, score: float = 0.8) -> MenuCandidate:
    return MenuCandidate(menu_id=menu_id, name=name, score=score)


def correlated(decision: DialogClarificationDecision | DialogProposalDecision) -> dict:
    return {
        "conversation_id": decision.conversation_id,
        "dialog_id": decision.dialog_id,
        "revision": decision.revision,
    }


def test_deterministic_patch_keeps_unspoken_fields_unset() -> None:
    first = deterministic_dialog_patch("아메리카노 두 잔 주세요")
    answer = deterministic_dialog_patch("아니, 차갑게요")

    assert first.search_query == "아메리카노"
    assert first.quantity == 2
    assert answer.search_query is None
    assert answer.quantity is None
    assert answer.temperature == "ice"


def test_multi_turn_voice_answers_accumulate_until_one_proposal() -> None:
    agent = VoiceOrderDialogAgent()
    first_search = agent.begin_turn("커피 줘")
    menu_question = agent.resolve(
        result(
            candidate("americano-ice", "아이스 아메리카노", 0.82),
            candidate("latte", "카페 라떼", 0.78),
            query="커피",
            attributes=SearchAttributes(category="coffee"),
        )
    )

    assert first_search.search_text == "커피"
    assert isinstance(menu_question, DialogClarificationDecision)
    assert menu_question.missing_slot == "menu"
    assert [choice.id for choice in menu_question.choices] == [
        "menu:americano-ice",
        "menu:latte",
    ]

    agent.listen(**correlated(menu_question))
    agent.begin_turn("아메리카노")
    temperature_question = agent.resolve(
        result(
            candidate("americano-hot", "따뜻한 아메리카노", 0.84),
            candidate("americano-ice", "아이스 아메리카노", 0.83),
            query="아메리카노",
            attributes=SearchAttributes(category="coffee"),
        )
    )

    assert isinstance(temperature_question, DialogClarificationDecision)
    assert temperature_question.missing_slot == "temperature"
    assert {choice.value for choice in temperature_question.choices} == {"hot", "ice"}

    agent.listen(**correlated(temperature_question))
    followup = agent.begin_turn("차갑게요")
    proposal = agent.resolve(
        result(
            candidate("americano-ice", "아이스 아메리카노", 0.9),
            query="아메리카노 차갑게",
            attributes=SearchAttributes(category="coffee", temperature="ice"),
        )
    )

    assert "아메리카노" in followup.search_text
    assert "차갑게" in followup.search_text
    assert isinstance(proposal, DialogProposalDecision)
    assert proposal.menu.menu_id == "americano-ice"
    assert proposal.attributes.temperature == "ice"
    assert [(option.group_code, option.value_code) for option in proposal.resolved_options] == [
        ("TEMPERATURE", "ICE")
    ]
    assert agent.phase is DialogPhase.AWAITING_CONFIRMATION


def test_visible_choice_is_validated_and_needs_no_audio_turn() -> None:
    agent = VoiceOrderDialogAgent()
    agent.begin_turn("아메리카노")
    question = agent.resolve(
        result(
            candidate("hot", "따뜻한 아메리카노"),
            candidate("ice", "아이스 아메리카노"),
            query="아메리카노",
        )
    )
    assert isinstance(question, DialogClarificationDecision)
    ice = next(choice for choice in question.choices if choice.value == "ice")

    proposal = agent.choose(
        **correlated(question),
        choice_id=ice.id,
        value=ice.value,
        label=ice.label,
    )

    assert isinstance(proposal, DialogProposalDecision)
    assert proposal.menu.menu_id == "ice"
    assert proposal.attributes.temperature == "ice"

    with pytest.raises(StaleDialogError):
        agent.choose(
            **correlated(question),
            choice_id=ice.id,
            value="hot",
            label=ice.label,
        )


def test_menu_choice_can_lead_to_temperature_question_without_new_search() -> None:
    agent = VoiceOrderDialogAgent()
    agent.begin_turn("커피")
    menu_question = agent.resolve(
        result(
            candidate("americano", "아메리카노"),
            candidate("latte", "카페 라떼"),
            query="커피",
            attributes=SearchAttributes(category="coffee"),
        )
    )
    assert isinstance(menu_question, DialogClarificationDecision)
    americano = next(choice for choice in menu_question.choices if choice.id == "menu:americano")

    next_question = agent.choose(
        **correlated(menu_question),
        choice_id=americano.id,
        value=americano.value,
        label=americano.label,
    )

    assert isinstance(next_question, DialogClarificationDecision)
    assert next_question.missing_slot == "temperature"
    assert agent.slots.search_query == "아메리카노"


def test_visible_choice_remains_valid_after_voice_listening_opens() -> None:
    agent = VoiceOrderDialogAgent()
    agent.begin_turn("아메리카노")
    question = agent.resolve(
        result(
            candidate("hot", "따뜻한 아메리카노"),
            candidate("ice", "아이스 아메리카노"),
            query="아메리카노",
        )
    )
    assert isinstance(question, DialogClarificationDecision)
    ice = next(choice for choice in question.choices if choice.value == "ice")
    agent.listen(**correlated(question))

    proposal = agent.choose(
        **correlated(question),
        choice_id=ice.id,
        value=ice.value,
        label=ice.label,
    )

    assert isinstance(proposal, DialogProposalDecision)
    assert proposal.menu.menu_id == "ice"
    assert proposal.attributes.temperature == "ice"


def test_reject_replays_most_recent_clarification_and_generic_without_history() -> None:
    agent = VoiceOrderDialogAgent()
    agent.begin_turn("아메리카노")
    temperature = agent.resolve(
        result(
            candidate("hot", "따뜻한 아메리카노"),
            candidate("ice", "아이스 아메리카노"),
            query="아메리카노",
        )
    )
    assert isinstance(temperature, DialogClarificationDecision)
    ice = next(choice for choice in temperature.choices if choice.value == "ice")
    proposal = agent.choose(
        **correlated(temperature),
        choice_id=ice.id,
        value=ice.value,
        label=ice.label,
    )
    assert isinstance(proposal, DialogProposalDecision)

    replay = agent.reject(**correlated(proposal))

    assert replay.replayed is True
    assert replay.missing_slot == "temperature"
    assert replay.dialog_id != temperature.dialog_id
    assert agent.slots.attributes.temperature is None

    direct = VoiceOrderDialogAgent()
    direct.begin_turn("아이스 아메리카노")
    direct_proposal = direct.resolve(
        result(
            candidate("ice", "아이스 아메리카노"),
            query="아이스 아메리카노",
            attributes=SearchAttributes(temperature="ice"),
        )
    )
    assert isinstance(direct_proposal, DialogProposalDecision)
    generic = direct.reject(**correlated(direct_proposal))
    assert generic.missing_slot == "menu"
    assert "다시" in generic.text


def test_cart_completion_resets_on_next_turn() -> None:
    agent = VoiceOrderDialogAgent()
    agent.begin_turn("아이스 아메리카노 두 잔")
    proposal = agent.resolve(
        result(
            candidate("ice", "아이스 아메리카노"),
            query="아이스 아메리카노",
            attributes=SearchAttributes(temperature="ice"),
            quantity=2,
        )
    )
    assert isinstance(proposal, DialogProposalDecision)
    completed = agent.cart_completed()
    assert isinstance(completed, DialogCompletedDecision)
    assert completed.conversation_id == proposal.conversation_id

    next_turn = agent.begin_turn("딸기 스무디")
    assert next_turn.conversation_id != proposal.conversation_id
    assert agent.slots.quantity == 1


def test_stale_or_wrong_phase_controls_are_rejected() -> None:
    agent = VoiceOrderDialogAgent()
    agent.begin_turn("커피")
    question = agent.resolve(result(query="커피", degraded=True))
    assert isinstance(question, DialogClarificationDecision)

    with pytest.raises(StaleDialogError):
        agent.listen(
            conversation_id=question.conversation_id,
            dialog_id=uuid4(),
            revision=question.revision,
        )

    agent.listen(**correlated(question))
    with pytest.raises(DialogNotReadyError):
        agent.listen(**correlated(question))


def test_gemini_degraded_no_match_asks_safe_template_instead_of_inventing_menu() -> None:
    agent = VoiceOrderDialogAgent()
    agent.begin_turn("뭔가 맛있는 거")
    clarification = agent.resolve(result(query="맛있는 메뉴", degraded=True))

    assert isinstance(clarification, DialogClarificationDecision)
    assert clarification.missing_slot == "menu"
    assert clarification.choices == ()
    assert agent.phase is DialogPhase.AWAITING_CLARIFICATION


def test_clarification_count_is_bounded_and_resets_to_generic_prompt() -> None:
    agent = VoiceOrderDialogAgent(max_clarifications=1)
    agent.begin_turn("커피")
    first = agent.resolve(result(query="커피", degraded=True))
    assert isinstance(first, DialogClarificationDecision)
    agent.listen(**correlated(first))
    agent.begin_turn("아무거나")
    second = agent.resolve(result(query="아무거나", degraded=True))

    assert isinstance(second, DialogClarificationDecision)
    assert "처음부터" in second.text
    assert second.accumulated_slots.search_query == ""


def test_temperature_choice_without_temperature_named_candidate_requests_search() -> None:
    agent = VoiceOrderDialogAgent()
    agent.begin_turn("카페 라떼")
    question = agent.resolve(result(candidate("latte", "카페 라떼"), query="카페 라떼"))
    assert isinstance(question, DialogClarificationDecision)
    ice = next(choice for choice in question.choices if choice.value == "ice")

    search = agent.choose(
        **correlated(question),
        choice_id=ice.id,
        value=ice.value,
        label=ice.label,
    )

    assert isinstance(search, DialogSearchRequest)
    assert "카페 라떼" in search.search_text
    assert "차갑게" in search.search_text


def test_quantity_above_cart_limit_requires_clarification_and_never_proposes() -> None:
    agent = VoiceOrderDialogAgent()
    agent.begin_turn("아이스 아메리카노 21잔 주세요")
    clarification = agent.resolve(
        result(
            candidate("ice", "아이스 아메리카노"),
            query="아이스 아메리카노",
            attributes=SearchAttributes(temperature="ice"),
            quantity=21,
        )
    )

    assert isinstance(clarification, DialogClarificationDecision)
    assert clarification.missing_slot == "quantity"
    assert "20개" in clarification.text
    assert clarification.accumulated_slots.quantity == 1


def test_gemini_cannot_fill_unspoken_order_affecting_slots() -> None:
    agent = VoiceOrderDialogAgent()
    agent.begin_turn("아메리카노 주세요")
    decision = agent.resolve(
        result(
            candidate("hot", "따뜻한 아메리카노"),
            query="따뜻한 아메리카노",
            attributes=SearchAttributes(
                category="coffee",
                temperature="hot",
                sweetness="high",
                caffeine="normal",
            ),
        )
    )

    assert isinstance(decision, DialogClarificationDecision)
    assert decision.missing_slot == "temperature"
    assert agent.slots.attributes.temperature is None
    assert agent.slots.attributes.sweetness is None
    assert agent.slots.attributes.caffeine is None


def test_explicit_transcript_slots_survive_conflicting_gemini_attributes() -> None:
    agent = VoiceOrderDialogAgent()
    agent.begin_turn("따뜻하고 덜 달게 디카페인 아메리카노")
    proposal = agent.resolve(
        result(
            candidate("hot-decaf", "따뜻한 디카페인 아메리카노"),
            query="아메리카노",
            attributes=SearchAttributes(
                category="coffee",
                temperature="ice",
                sweetness="high",
                caffeine="normal",
            ),
        )
    )

    assert isinstance(proposal, DialogProposalDecision)
    assert proposal.attributes.temperature == "hot"
    assert proposal.attributes.sweetness == "low"
    assert proposal.attributes.caffeine == "none"
