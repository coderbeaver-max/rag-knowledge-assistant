
from __future__ import annotations

import math
import re
from typing import Any


DEFAULT_MAX_CONTEXT_CHARS = 12_000
MIN_CONTEXT_CHARS = 1


def normalize_content(content: str) -> str:
    """Normalize chunk content for duplicate detection."""
    return re.sub(r"\s+", " ", content).strip().casefold()


def assemble_context(
    chunks: list[dict[str, Any]],
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS
) -> dict[str, Any]:
    """
    Assemble retrieved chunks into bounded LLM context.

    Preserves retrieval order and source metadata.
    Skips duplicates and oversized chunks.
    Never truncates source content.
    """

    if not isinstance(max_context_chars, int) or isinstance(
        max_context_chars, bool
    ):
        raise TypeError("max_context_chars must be an integer")

    if max_context_chars < MIN_CONTEXT_CHARS:
        raise ValueError(
            f"max_context_chars must be at least {MIN_CONTEXT_CHARS}"
        )

    if not isinstance(chunks, list):
        raise TypeError("chunks must be a list")

    context_parts: list[str] = []
    sources: list[dict[str, Any]] = []
    seen_content: set[str] = set()

    used_chars = 0

    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue

        content = chunk.get("content", "")

        if not isinstance(content, str) or not content.strip():
            continue

        normalized_content = normalize_content(content)

        if not normalized_content or normalized_content in seen_content:
            continue

        source_number = len(sources) + 1

        source_block = (
            f"[Source {source_number}]\n"
            f"{content.strip()}"
        )

        separator = "\n\n" if context_parts else ""
        required_chars = len(separator) + len(source_block)

        if used_chars + required_chars > max_context_chars:
            continue

        metadata = chunk.get("metadata")

        if not isinstance(metadata, dict):
            metadata = {}

        source_metadata = metadata.copy()

        start_index = chunk.get(
            "start_index",
            source_metadata.get("start_index")
        )

        if (
            not isinstance(start_index, int)
            or isinstance(start_index, bool)
            or start_index < 0
        ):
            start_index = None

        score = chunk.get("score")

        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
        ):
            score = None

        filename = chunk.get(
            "filename",
            source_metadata.get("filename")
        )

        source = {
            "source_number": source_number,
            "document_id": chunk.get("document_id"),
            "chunk_id": chunk.get("chunk_id"),
            "filename": filename,
            "start_index": start_index,
            "score": score,
            "metadata": source_metadata
        }

        seen_content.add(normalized_content)
        context_parts.append(source_block)
        sources.append(source)

        used_chars += required_chars

    context = "\n\n".join(context_parts)

    return {
        "context": context,
        "sources": sources,
        "included_chunks": len(sources),
        "context_chars": len(context),
        "insufficient_context": len(sources) == 0
    }
