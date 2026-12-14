from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException

from app.api.routes import ask as ask_route
from app.schemas.ask import AskRequest


def _patch_pipeline(monkeypatch, *, context, sources=None, chunks=None):
    monkeypatch.setattr(
        ask_route,
        "retrieve_relevant_chunks",
        lambda **kwargs: chunks if chunks is not None else ([{"content": context}] if context else []),
    )
    monkeypatch.setattr(
        ask_route,
        "assemble_context",
        lambda retrieved: {
            "context": context,
            "sources": sources or [],
            "included_chunks": len(retrieved),
            "insufficient_context": not bool(context),
        },
    )


def test_insufficient_context_skips_generation(monkeypatch):
    _patch_pipeline(monkeypatch, context="")

    def unexpected_generation(**kwargs):
        raise AssertionError("Generation must be skipped when context is empty")

    monkeypatch.setattr(ask_route, "generate_answer", unexpected_generation)
    response = asyncio.run(
        ask_route.ask_question(AskRequest(question="What is JWT authentication?"))
    )

    assert "don't have enough information" in response.answer.lower()
    assert response.sources == []


def test_grounded_answer_returns_sources(monkeypatch):
    sources = [{
        "source_number": 1,
        "document_id": "doc-1",
        "chunk_id": 7,
        "filename": "policy.pdf",
        "start_index": 120,
        "score": 0.91,
    }]
    _patch_pipeline(monkeypatch, context="JWT is used for authentication.", sources=sources)
    monkeypatch.setattr(
        ask_route,
        "generate_answer",
        lambda **kwargs: "JWT is used for authentication [Source 1].",
    )

    response = asyncio.run(
        ask_route.ask_question(AskRequest(question="What is JWT?"))
    )

    assert response.answer == "JWT is used for authentication [Source 1]."
    assert len(response.sources) == 1
    assert response.sources[0].filename == "policy.pdf"


def test_invalid_citation_returns_503(monkeypatch):
    sources = [{"source_number": 1, "filename": "policy.pdf"}]
    _patch_pipeline(monkeypatch, context="Supported context", sources=sources)
    monkeypatch.setattr(
        ask_route,
        "generate_answer",
        lambda **kwargs: "Unsupported citation [Source 9].",
    )

    with pytest.raises(HTTPException) as exc:
        asyncio.run(ask_route.ask_question(AskRequest(question="Question?")))

    assert exc.value.status_code == 503


def test_generation_failure_returns_503(monkeypatch):
    sources = [{"source_number": 1, "filename": "policy.pdf"}]
    _patch_pipeline(monkeypatch, context="Supported context", sources=sources)

    def fail_generation(**kwargs):
        raise RuntimeError("Provider unavailable")

    monkeypatch.setattr(ask_route, "generate_answer", fail_generation)

    with pytest.raises(HTTPException) as exc:
        asyncio.run(ask_route.ask_question(AskRequest(question="Question?")))

    assert exc.value.status_code == 503
    assert exc.value.detail == "Unable to generate an answer at this time."
