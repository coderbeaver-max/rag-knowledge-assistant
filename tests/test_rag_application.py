
from __future__ import annotations

import asyncio
import json
from uuid import UUID

import pytest
from fastapi import HTTPException

from app.api.routes import ask as ask_route
from app.schemas.ask import AskRequest
from app.services.context_assembly_service import assemble_context


DOCUMENT_ID = "03b07802-62c7-4388-8bb3-5efd1b018ad7"


def patch_graph_context(monkeypatch, context_result):
    """Patch the graph's retrieval and assembly dependencies for route tests."""
    chunks = [] if context_result["insufficient_context"] else [{"content": "test chunk"}]
    monkeypatch.setattr(
        ask_route,
        "retrieve_relevant_chunks",
        lambda **kwargs: chunks,
    )
    monkeypatch.setattr(
        ask_route,
        "assemble_context",
        lambda retrieved: context_result,
    )


def make_context(insufficient=False):
    if insufficient:
        return {
            "context": "",
            "sources": [],
            "included_chunks": 0,
            "context_chars": 0,
            "insufficient_context": True,
        }

    return {
        "context": "[Source 1]\nQdrant stores document vectors.",
        "sources": [{
            "source_number": 1,
            "document_id": DOCUMENT_ID,
            "chunk_id": 7,
            "filename": "architecture.pdf",
            "start_index": 120,
            "score": 0.91,
            "metadata": {"filename": "architecture.pdf"},
        }],
        "included_chunks": 1,
        "context_chars": 48,
        "insufficient_context": False,
    }


# -------------------------
# Context assembly
# -------------------------

def test_context_assembly_preserves_sources():
    result = assemble_context([
        {
            "content": "Qdrant stores vectors.",
            "document_id": DOCUMENT_ID,
            "chunk_id": 1,
            "filename": "architecture.pdf",
            "start_index": 10,
            "score": 0.9,
        },
        {
            "content": "Gemini generates answers.",
            "document_id": DOCUMENT_ID,
            "chunk_id": 2,
            "filename": "architecture.pdf",
            "start_index": 50,
            "score": 0.8,
        },
    ])

    assert result["included_chunks"] == 2
    assert "[Source 1]" in result["context"]
    assert "[Source 2]" in result["context"]
    assert result["sources"][0]["chunk_id"] == 1


def test_context_assembly_removes_duplicates():
    result = assemble_context([
        {"content": "Local Qdrant database"},
        {"content": " LOCAL   QDRANT DATABASE "},
    ])

    assert result["included_chunks"] == 1


def test_context_assembly_respects_character_limit():
    result = assemble_context(
        [
            {"content": "A" * 40},
            {"content": "B" * 40},
        ],
        max_context_chars=60,
    )

    assert result["context_chars"] <= 60


def test_context_assembly_handles_empty_chunks():
    result = assemble_context([
        {"content": ""},
        {"content": "   "},
        {"content": 123},
    ])

    assert result["context"] == ""
    assert result["sources"] == []
    assert result["insufficient_context"] is True


# -------------------------
# Request validation
# -------------------------

def test_valid_ask_request():
    request = AskRequest(question="What is RAG?", limit=5)

    assert request.question == "What is RAG?"
    assert request.limit == 5


@pytest.mark.parametrize("question", ["", "   "])
def test_rejects_empty_question(question):
    with pytest.raises(ValueError):
        AskRequest(question=question)


@pytest.mark.parametrize("limit", [0, -1, 21])
def test_rejects_invalid_limit(limit):
    with pytest.raises(ValueError):
        AskRequest(question="What is RAG?", limit=limit)


def test_rejects_invalid_document_id():
    with pytest.raises(ValueError):
        AskRequest(
            question="What is RAG?",
            document_id="invalid-uuid",
        )


# -------------------------
# Retrieval preparation
# -------------------------

def test_prepare_context_passes_document_filter(monkeypatch):
    captured = {}

    def fake_retrieval(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        ask_route,
        "retrieve_relevant_chunks",
        fake_retrieval,
    )

    request = AskRequest(
        question="What is RAG?",
        limit=4,
        document_id=UUID(DOCUMENT_ID),
    )

    result = ask_route._prepare_context(request)

    assert captured["query"] == "What is RAG?"
    assert captured["limit"] == 4
    assert captured["document_id"] == DOCUMENT_ID
    assert result["insufficient_context"] is True


# -------------------------
# Non-streaming answer
# -------------------------

def test_ask_abstains_without_context(monkeypatch):
    patch_graph_context(monkeypatch, make_context(insufficient=True))

    def unexpected_generation(**kwargs):
        raise AssertionError("Gemini must not be called without context")

    monkeypatch.setattr(
        ask_route,
        "generate_answer",
        unexpected_generation,
    )

    response = asyncio.run(
        ask_route.ask_question(
            AskRequest(question="Unsupported question")
        )
    )

    assert response.sources == []
    assert "don't have enough information" in response.answer.lower()


def test_ask_returns_grounded_answer(monkeypatch):
    patch_graph_context(monkeypatch, make_context())

    monkeypatch.setattr(
        ask_route,
        "generate_answer",
        lambda **kwargs: "Qdrant stores vectors. [Source 1]",
    )

    response = asyncio.run(
        ask_route.ask_question(
            AskRequest(question="Where are vectors stored?")
        )
    )

    assert "[Source 1]" in response.answer
    assert len(response.sources) == 1
    assert response.sources[0].filename == "architecture.pdf"


def test_ask_rejects_invalid_citation(monkeypatch):
    patch_graph_context(monkeypatch, make_context())

    monkeypatch.setattr(
        ask_route,
        "generate_answer",
        lambda **kwargs: "Unsupported answer. [Source 9]",
    )

    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            ask_route.ask_question(
                AskRequest(question="What is the answer?")
            )
        )

    assert exc.value.status_code == 503


def test_ask_maps_validation_error_to_422(monkeypatch):
    def fail_context(request):
        raise ValueError("Invalid query")

    monkeypatch.setattr(
        ask_route,
        "retrieve_relevant_chunks",
        lambda **kwargs: fail_context(None),
    )

    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            ask_route.ask_question(
                AskRequest(question="What is RAG?")
            )
        )

    assert exc.value.status_code == 422


def test_ask_maps_generation_failure_to_503(monkeypatch):
    patch_graph_context(monkeypatch, make_context())

    def fail_generation(**kwargs):
        raise RuntimeError("Provider unavailable")

    monkeypatch.setattr(
        ask_route,
        "generate_answer",
        fail_generation,
    )

    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            ask_route.ask_question(
                AskRequest(question="What is RAG?")
            )
        )

    assert exc.value.status_code == 503


# -------------------------
# Streaming
# -------------------------

def consume_stream(response):
    async def consume():
        result = []

        async for item in response.body_iterator:
            if isinstance(item, bytes):
                item = item.decode("utf-8")
            result.append(item)

        return result

    return asyncio.run(consume())


def parse_events(chunks):
    events = []

    for chunk in chunks:
        for block in chunk.split("\n\n"):
            block = block.strip()

            if block.startswith("data:"):
                payload = block.removeprefix("data:").strip()
                events.append(json.loads(payload))

    return events


def test_stream_returns_tokens_sources_and_done(monkeypatch):
    monkeypatch.setattr(
        ask_route,
        "_prepare_context",
        lambda request: make_context(),
    )

    monkeypatch.setattr(
        ask_route,
        "generate_answer_stream",
        lambda **kwargs: iter([
            "Qdrant stores ",
            "document vectors. ",
            "[Source 1]",
        ]),
    )

    response = asyncio.run(
        ask_route.ask_question_stream(
            AskRequest(question="Where are vectors stored?")
        )
    )

    events = parse_events(consume_stream(response))

    assert [event["type"] for event in events] == [
        "token",
        "token",
        "token",
        "sources",
        "done",
    ]


def test_stream_abstains_without_context(monkeypatch):
    monkeypatch.setattr(
        ask_route,
        "_prepare_context",
        lambda request: make_context(insufficient=True),
    )

    def unexpected_generation(**kwargs):
        raise AssertionError("Generation must not run")

    monkeypatch.setattr(
        ask_route,
        "generate_answer_stream",
        unexpected_generation,
    )

    response = asyncio.run(
        ask_route.ask_question_stream(
            AskRequest(question="Unsupported question")
        )
    )

    events = parse_events(consume_stream(response))

    assert events[0]["type"] == "answer"
    assert events[1]["type"] == "done"


def test_stream_rejects_invalid_citation(monkeypatch):
    monkeypatch.setattr(
        ask_route,
        "_prepare_context",
        lambda request: make_context(),
    )

    monkeypatch.setattr(
        ask_route,
        "generate_answer_stream",
        lambda **kwargs: iter(["Unsupported claim. [Source 9]"]),
    )

    response = asyncio.run(
        ask_route.ask_question_stream(
            AskRequest(question="What is the answer?")
        )
    )

    events = parse_events(consume_stream(response))

    assert events[-1]["type"] == "error"
    assert all(event["type"] != "done" for event in events)


def test_stream_handles_empty_generation(monkeypatch):
    monkeypatch.setattr(
        ask_route,
        "_prepare_context",
        lambda request: make_context(),
    )

    monkeypatch.setattr(
        ask_route,
        "generate_answer_stream",
        lambda **kwargs: iter([]),
    )

    response = asyncio.run(
        ask_route.ask_question_stream(
            AskRequest(question="What is RAG?")
        )
    )

    events = parse_events(consume_stream(response))

    assert events[-1]["type"] == "error"
    assert "empty answer" in events[-1]["content"].lower()
