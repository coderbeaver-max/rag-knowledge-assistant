
import pytest

from tests.evaluation.answer_evaluators import evaluate_answer


def test_empty_context_returns_zero_scores():
    result = evaluate_answer(
        question="What is the deployment strategy?",
        answer="Railway is the primary deployment platform.",
        context="",
    )

    assert result["faithfulness"] == 0
    assert result["answer_relevance"] == 0
    assert result["grounded"] is False


def test_empty_question_is_rejected():
    with pytest.raises(ValueError):
        evaluate_answer(
            question="",
            answer="Some answer",
            context="Some context",
        )


def test_empty_answer_is_rejected():
    with pytest.raises(ValueError):
        evaluate_answer(
            question="Some question",
            answer="",
            context="Some context",
        )
