
from __future__ import annotations

from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 220
CHUNK_OVERLAP = 30

_tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)


def _get_overlap_length(previous: str, current: str) -> int:
    """Find the longest suffix of the previous chunk matching
    the prefix of the current chunk.
    """
    max_overlap = min(len(previous), len(current))

    for length in range(max_overlap, 0, -1):
        if previous.endswith(current[:length]):
            return length

    return 0


def _find_chunk_start(
    text: str,
    content: str,
    expected_start: int,
    previous_start: int
) -> int:
    """Find the source position closest to the expected position."""

    candidates: list[int] = []
    position = text.find(content, max(0, previous_start + 1))

    while position != -1:
        candidates.append(position)
        position = text.find(content, position + 1)

    if not candidates:
        raise ValueError(
            "Unable to locate chunk in original document. "
            f"Expected position: {expected_start}"
        )

    return min(
        candidates,
        key=lambda position: abs(position - expected_start)
    )


def chunk_document(
    text: str,
    metadata: dict[str, Any] | None = None,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP
) -> list[dict[str, Any]]:
    """
    Split document text into token-aware chunks.

    Each chunk contains:
    - Sequential chunk ID
    - Content
    - Original character start index
    - Original document metadata
    """

    if not isinstance(text, str):
        raise TypeError("Document text must be a string")

    if not text.strip():
        raise ValueError("Document text cannot be empty")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size"
        )

    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError("metadata must be a dictionary")

    document_metadata = metadata.copy() if metadata else {}

    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        _tokenizer,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=False,
        strip_whitespace=True
    )

    documents = splitter.create_documents(
        [text],
        metadatas=[document_metadata]
    )

    chunks: list[dict[str, Any]] = []

    previous_content = ""
    previous_start = -1

    for document in documents:
        content = document.page_content.strip()

        if not content:
            continue

        if previous_start == -1:
            start_index = text.find(content)

            if start_index == -1:
                raise ValueError(
                    "Unable to locate the first chunk in the original document."
                )

        else:
            overlap_length = _get_overlap_length(
                previous_content,
                content
            )

            expected_start = (
                previous_start
                + len(previous_content)
                - overlap_length
            )

            start_index = _find_chunk_start(
                text=text,
                content=content,
                expected_start=expected_start,
                previous_start=previous_start
            )

        if start_index <= previous_start:
            raise ValueError(
                f"Invalid chunk offset for chunk {len(chunks)}: "
                f"{start_index} <= {previous_start}"
            )

        if text[start_index:start_index + len(content)] != content:
            raise ValueError(
                f"Source mismatch detected in chunk {len(chunks)}."
            )

        chunk_metadata = document.metadata.copy()
        chunk_metadata["start_index"] = start_index

        chunks.append({
            "chunk_id": len(chunks),
            "content": content,
            "start_index": start_index,
            "metadata": chunk_metadata
        })

        previous_content = content
        previous_start = start_index

    return chunks
