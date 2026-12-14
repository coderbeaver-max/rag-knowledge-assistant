
import math
import re
from uuid import UUID
from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from qdrant_client import models

from app.core.qdrant_config import get_qdrant_client
from app.services.local_embedding_service import generate_local_embedding
from app.services.local_qdrant_service import (
    COLLECTION_NAME,
    VECTOR_SIZE,
)


MAX_LIMIT = 20
CANDIDATE_MULTIPLIER = 3
MAX_CANDIDATES = 60


def normalize_content(content: str) -> str:
    """Normalize text for exact duplicate detection."""
    return re.sub(r"\s+", " ", content).strip().casefold()


def _search_local_chunks(
    query: str,
    limit: int = 5,
    document_id: str | None = None,
) -> list[dict[str, Any]]:
    """Run the existing Qdrant retrieval logic."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty")

    if not isinstance(limit, int) or isinstance(limit, bool):
        raise TypeError("Limit must be an integer")

    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError("Limit must be between 1 and 20")

    if document_id is not None:
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("Document ID cannot be empty")

        try:
            document_id = str(UUID(document_id.strip()))
        except ValueError as exc:
            raise ValueError("Invalid document ID format") from exc

    query_vector = generate_local_embedding(query.strip())

    if len(query_vector) != VECTOR_SIZE:
        raise ValueError(
            f"Expected {VECTOR_SIZE} dimensions, got {len(query_vector)}"
        )

    if not all(math.isfinite(value) for value in query_vector):
        raise ValueError("Query embedding contains invalid numeric values")

    query_filter = None

    if document_id is not None:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )

    candidate_limit = min(
        limit * CANDIDATE_MULTIPLIER,
        MAX_CANDIDATES,
    )

    client = get_qdrant_client()

    if not client.collection_exists(COLLECTION_NAME):
        return []

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        limit=candidate_limit,
        with_payload=True,
        with_vectors=False,
    )

    results: list[dict[str, Any]] = []
    seen_content: set[str] = set()

    for point in response.points:
        payload = point.payload or {}

        if not isinstance(payload, dict):
            continue

        content = payload.get("content", "")

        if not isinstance(content, str) or not content.strip():
            continue

        normalized_content = normalize_content(content)

        if not normalized_content or normalized_content in seen_content:
            continue

        metadata = payload.get("metadata")

        if not isinstance(metadata, dict):
            metadata = {}

        score = point.score

        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
        ):
            continue

        start_index = payload.get(
            "start_index",
            metadata.get("start_index"),
        )

        if (
            not isinstance(start_index, int)
            or isinstance(start_index, bool)
            or start_index < 0
        ):
            start_index = None

        seen_content.add(normalized_content)

        results.append(
            {
                "score": float(score),
                "content": content,
                "document_id": payload.get("document_id"),
                "chunk_id": payload.get("chunk_id"),
                "filename": metadata.get("filename"),
                "start_index": start_index,
                "metadata": metadata.copy(),
            }
        )

        if len(results) >= limit:
            break

    return results


class LocalQdrantRetriever(BaseRetriever):
    """LangChain retriever backed by the existing local Qdrant service."""

    limit: int = 5
    document_id: str | None = None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Any,
    ) -> list[Document]:
        chunks = _search_local_chunks(
            query=query,
            limit=self.limit,
            document_id=self.document_id,
        )

        documents: list[Document] = []

        for chunk in chunks:
            documents.append(
                Document(
                    page_content=chunk["content"],
                    metadata={
                        "score": chunk["score"],
                        "document_id": chunk["document_id"],
                        "chunk_id": chunk["chunk_id"],
                        "filename": chunk["filename"],
                        "start_index": chunk["start_index"],
                        "metadata": chunk["metadata"],
                    },
                )
            )

        return documents


def search_local_chunks(
    query: str,
    limit: int = 5,
    document_id: str | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve chunks through the LangChain retriever interface.

    Preserves the existing dictionary response contract for the
    current LangGraph workflow and API routes.
    """

    retriever = LocalQdrantRetriever(
        limit=limit,
        document_id=document_id,
    )

    documents = retriever.invoke(query)

    return [
        {
            "score": document.metadata["score"],
            "content": document.page_content,
            "document_id": document.metadata["document_id"],
            "chunk_id": document.metadata["chunk_id"],
            "filename": document.metadata["filename"],
            "start_index": document.metadata["start_index"],
            "metadata": document.metadata["metadata"],
        }
        for document in documents
    ]
