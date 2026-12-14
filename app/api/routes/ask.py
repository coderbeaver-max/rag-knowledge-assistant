
from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from app.schemas.ask import AskRequest, AskResponse
from app.services.retrieval_service import (
    search_local_chunks as retrieve_relevant_chunks,
)
from app.services.context_assembly_service import assemble_context
from app.services.answer_generation_service import (
    generate_answer,
    generate_answer_stream,
)
from app.services.rag_graph import run_rag_graph


logger = logging.getLogger(__name__)

router = APIRouter(tags=["Ask"])

CITATION_PATTERN = re.compile(
    r"\[Source\s+(\d+)\]",
    re.IGNORECASE,
)

ABSTENTION_PATTERN = re.compile(
    r"(?:i\s+)?(?:don[’']?t|do\s+not)\s+have\s+enough\s+information"
    r"|insufficient\s+(?:information|context)",
    re.IGNORECASE,
)


def is_insufficient_answer(answer: str) -> bool:
    """Check whether the generated answer explicitly abstains."""

    return bool(ABSTENTION_PATTERN.search(answer or ""))


def validate_citations(
    answer: str,
    sources: list[dict[str, Any]],
) -> list[int]:
    """Return citation numbers that do not exist in supplied sources."""

    cited_numbers = {
        int(match)
        for match in CITATION_PATTERN.findall(answer or "")
    }

    valid_numbers = {
        int(source["source_number"])
        for source in sources
        if source.get("source_number") is not None
    }

    return sorted(cited_numbers - valid_numbers)


def validate_answer_citations(
    answer: str,
    sources: list[dict[str, Any]],
    answer_abstained: bool,
) -> None:
    """Validate citations for non-abstained answers."""

    if answer_abstained:
        return

    if not sources:
        raise RuntimeError(
            "Generated answer returned without sources"
        )

    invalid_citations = validate_citations(answer, sources)

    if invalid_citations:
        numbers = ", ".join(
            str(number) for number in invalid_citations
        )
        raise RuntimeError(
            f"Generated answer contains invalid source citations: {numbers}"
        )

    if not CITATION_PATTERN.search(answer or ""):
        raise RuntimeError(
            "Generated answer returned without source citations"
        )


def _prepare_context(request: AskRequest) -> dict[str, Any]:
    """Retrieve relevant chunks and assemble bounded context."""

    document_id = (
        str(UUID(str(request.document_id)))
        if request.document_id
        else None
    )

    chunks = retrieve_relevant_chunks(
        query=request.question,
        limit=request.limit,
        document_id=document_id,
    )

    return assemble_context(chunks)


def _validate_citations(
    answer: str,
    sources: list[dict[str, Any]],
) -> bool:
    """Check whether every cited source number exists."""

    return not validate_citations(answer, sources)


def _build_source_references(
    sources: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build response source references."""

    return [
        {
            "source_number": source["source_number"],
            "document_id": source.get("document_id"),
            "chunk_id": source.get("chunk_id"),
            "filename": source.get("filename"),
            "start_index": source.get("start_index"),
            "score": source.get("score"),
        }
        for source in sources
    ]


@router.post(
    "/ask",
    response_model=AskResponse,
    status_code=status.HTTP_200_OK,
)
async def ask_question(request: AskRequest):
    """Retrieve document context and generate an answer using LangGraph."""

    try:
        graph_result = run_rag_graph(
            question=request.question,
            limit=request.limit,
            document_id=(
                str(request.document_id)
                if request.document_id
                else None
            ),
            retrieve_fn=retrieve_relevant_chunks,
            assemble_fn=assemble_context,
            generate_fn=generate_answer,
        )

        result = {
            "context": graph_result.get("context", ""),
            "sources": graph_result.get("sources", []),
            "included_chunks": graph_result.get("included_chunks", 0),
            "insufficient_context": graph_result.get(
                "insufficient_context",
                False,
            ),
        }

        if result["insufficient_context"]:
            return AskResponse(
                answer=(
                    "I don't have enough information in the provided "
                    "documents to answer this question."
                ),
                sources=[],
            )

        answer = graph_result.get("answer", "")

        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError(
                "The answer generation service returned an empty answer"
            )

        validate_answer_citations(
            answer,
            result["sources"],
            answer_abstained=is_insufficient_answer(answer),
        )

        return AskResponse(
            answer=answer,
            sources=_build_source_references(result["sources"]),
        )

    except HTTPException:
        raise

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Question answering failed")

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to generate an answer at this time.",
        ) from exc


@router.post("/ask/stream")
async def ask_question_stream(request: AskRequest):
    """Stream an answer using Server-Sent Events."""

    try:
        result = _prepare_context(request)

        if result["insufficient_context"]:

            async def abstention_stream() -> AsyncIterator[str]:
                payload = {
                    "type": "answer",
                    "content": (
                        "I don't have enough information in the provided "
                        "documents to answer this question."
                    ),
                }

                yield f"data: {json.dumps(payload)}\n\n"
                yield 'data: {"type":"done"}\n\n'

            return StreamingResponse(
                abstention_stream(),
                media_type="text/event-stream",
            )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Streaming retrieval failed")

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to retrieve document context.",
        ) from exc

    async def event_stream() -> AsyncIterator[str]:
        answer_parts: list[str] = []

        try:
            stream = generate_answer_stream(
                question=request.question,
                context=result["context"],
            )

            for token in stream:
                if not isinstance(token, str) or not token:
                    continue

                answer_parts.append(token)

                yield (
                    f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
                )

            complete_answer = "".join(answer_parts)

            if not complete_answer.strip():
                yield (
                    f"data: {json.dumps({'type': 'error', 'content': 'Empty answer received'})}\n\n"
                )
                return

            try:
                validate_answer_citations(
                    complete_answer,
                    result["sources"],
                    answer_abstained=is_insufficient_answer(
                        complete_answer
                    ),
                )

            except RuntimeError as exc:
                logger.warning(
                    "Streamed answer failed citation validation: %s",
                    exc,
                )

                yield (
                    f"data: {json.dumps({'type': 'error', 'content': str(exc)})}\n\n"
                )
                return

            references = _build_source_references(
                result["sources"]
            )

            yield (
                f"data: {json.dumps({'type': 'sources', 'content': references})}\n\n"
            )

            yield 'data: {"type":"done"}\n\n'

        except GeneratorExit:
            raise

        except Exception:
            logger.exception("Answer streaming failed")

            yield (
                f"data: {json.dumps({'type': 'error', 'content': 'Unable to generate an answer at this time.'})}\n\n"
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
