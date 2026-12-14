
import pytest

from app.api.routes.ask import (
    is_insufficient_answer,
    validate_citations,
    validate_answer_citations
)


SOURCES = [
    {"source_number": 1},
    {"source_number": 2},
]


def test_detect_abstention_at_start():
    answer = (
        "I don't have enough information in the provided documents."
    )

    assert is_insufficient_answer(answer) is True


def test_detect_abstention_after_explanation():
    answer = (
        "The document describes the project architecture. "
        "However, I don't have enough information in the "
        "provided documents to answer that question."
    )

    assert is_insufficient_answer(answer) is True


def test_normal_answer_is_not_abstention():
    answer = (
        "The project uses local embeddings [Source 1]."
    )

    assert is_insufficient_answer(answer) is False


def test_validate_valid_citation():
    answer = "The project uses local embeddings [Source 1]."

    assert validate_citations(answer, SOURCES) == []


def test_detect_invalid_citation():
    answer = "The project uses local embeddings [Source 3]."

    assert validate_citations(answer, SOURCES) == [3]


def test_answer_without_citation_fails():
    answer = "The project uses local embeddings."

    with pytest.raises(
        RuntimeError,
        match="without source citations"
    ):
        validate_answer_citations(
            answer,
            SOURCES,
            answer_abstained=False
        )


def test_invalid_citation_fails():
    answer = "The project uses local embeddings [Source 5]."

    with pytest.raises(
        RuntimeError,
        match="invalid source citations"
    ):
        validate_answer_citations(
            answer,
            SOURCES,
            answer_abstained=False
        )


def test_abstention_does_not_require_citation():
    answer = (
        "I don't have enough information in the provided documents."
    )

    validate_answer_citations(
        answer,
        SOURCES,
        answer_abstained=True
    )


def test_non_abstained_answer_requires_sources():
    answer = "The project uses local embeddings [Source 1]."

    with pytest.raises(
        RuntimeError,
        match="without sources"
    ):
        validate_answer_citations(
            answer,
            [],
            answer_abstained=False
        )
