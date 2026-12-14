from uuid import uuid5, NAMESPACE_URL

from qdrant_client import models

from app.core.qdrant_config import get_qdrant_client
from app.services.embedding_service import generate_embeddings


COLLECTION_NAME = "jarvis_documents"
VECTOR_SIZE = 768
BATCH_SIZE = 32


def create_collection():

    client = get_qdrant_client()

    if client.collection_exists(COLLECTION_NAME):
        return {
            "collection": COLLECTION_NAME,
            "message": "Collection already exists"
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
        "message": "Collection created successfully"
    }


def check_qdrant_connection():
    client = get_qdrant_client()
    return client.get_collections()


def store_chunks(chunks: list[dict]) -> int:

    if not chunks:
        return 0

    client = get_qdrant_client()
    stored_count = 0

    # Process chunks in controlled batches
    for start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        texts = [
            chunk["content"]
            for chunk in batch
        ]

        # Generate embeddings for this batch
        vectors = generate_embeddings(
            texts=texts,
            task_type="RETRIEVAL_DOCUMENT"
        )

        points = []

        for chunk, vector in zip(batch, vectors):

            metadata = chunk["metadata"]
            document_id = metadata["document_id"]
            chunk_id = chunk["chunk_id"]

            # Generate a deterministic UUID for each document chunk
            point_id = str(
                uuid5(
                    NAMESPACE_URL,
                    f"{document_id}:{chunk_id}"
                )
            )

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "document_id": document_id,
                        "chunk_id": chunk_id,
                        "content": chunk["content"],
                        "metadata": metadata
                    }
                )
            )

        # Store vectors and payloads in Qdrant
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True
        )

        stored_count += len(points)

    return stored_count