
from uuid import uuid5, NAMESPACE_URL

from qdrant_client import models

from app.core.qdrant_config import get_qdrant_client
from app.services.local_embedding_service import generate_local_embeddings


COLLECTION_NAME = "jarvis_documents_local"
VECTOR_SIZE = 384
BATCH_SIZE = 32


def create_local_collection():
    client = get_qdrant_client()

    if client.collection_exists(COLLECTION_NAME):
        return {
            "collection": COLLECTION_NAME,
            "message": "Local collection already exists"
        }

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE
        )
    )

    return {
        "collection": COLLECTION_NAME,
        "message": "Local collection created successfully"
    }


def check_local_collection():
    client = get_qdrant_client()

    return client.get_collection(
        collection_name=COLLECTION_NAME
    )


def store_local_chunks(chunks: list[dict]) -> int:
    if not chunks:
        return 0

    client = get_qdrant_client()
    stored_count = 0

    for batch_start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[batch_start:batch_start + BATCH_SIZE]

        texts = [chunk["content"] for chunk in batch]
        vectors = generate_local_embeddings(texts)

        if len(vectors) != len(batch):
            raise RuntimeError(
                "Embedding count does not match chunk count"
            )

        points = []

        for chunk, vector in zip(batch, vectors):
            metadata = chunk.get("metadata", {})
            document_id = metadata.get("document_id")

            if not document_id:
                raise ValueError(
                    "Each chunk must have metadata.document_id"
                )

            if len(vector) != VECTOR_SIZE:
                raise ValueError(
                    f"Expected {VECTOR_SIZE} dimensions, got {len(vector)}"
                )

            chunk_id = chunk["chunk_id"]

            point_id = str(
                uuid5(
                    NAMESPACE_URL,
                    f"{document_id}:{chunk_id}"
                )
            )

            payload = {
                "content": chunk["content"],
                "document_id": document_id,
                "chunk_id": chunk_id,
                "metadata": metadata,
                "start_index": metadata.get("start_index")
            }

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload
                )
            )

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        stored_count += len(points)

    return stored_count


def search_local_chunks(
    query_vector: list[float],
    limit: int = 5,
    document_id: str | None = None
) -> list[dict]:

    if not query_vector:
        raise ValueError("Query vector cannot be empty")

    if len(query_vector) != VECTOR_SIZE:
        raise ValueError(
            f"Expected {VECTOR_SIZE} dimensions, got {len(query_vector)}"
        )

    if limit < 1:
        raise ValueError("Limit must be greater than zero")

    client = get_qdrant_client()

    query_filter = None

    if document_id:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id)
                )
            ]
        )

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
        with_vectors=False
    )

    results = []

    for point in response.points:
        payload = point.payload or {}

        results.append({
            "content": payload.get("content", ""),
            "document_id": payload.get("document_id"),
            "chunk_id": payload.get("chunk_id"),
            "metadata": payload.get("metadata", {}),
            "start_index": payload.get("start_index"),
            "score": point.score
        })

    return results


def delete_document_vectors(document_id: str) -> None:
    if not document_id or not document_id.strip():
        raise ValueError("Document ID cannot be empty")

    client = get_qdrant_client()

    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id)
                    )
                ]
            )
        ),
        wait=True
    )
