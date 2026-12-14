
from qdrant_client import models

from app.core.qdrant_config import get_qdrant_client
from app.services.local_qdrant_service import (
    COLLECTION_NAME,
    store_local_chunks
)


TEST_DOCUMENT_ID = "local-qdrant-storage-test"


chunks = [
    {
        "chunk_id": 0,
        "content": (
            "Retrieval Augmented Generation combines "
            "document retrieval with language model generation."
        ),
        "metadata": {
            "document_id": TEST_DOCUMENT_ID,
            "filename": "test_document.txt",
            "content_type": "text/plain",
            "start_index": 0
        }
    },
    {
        "chunk_id": 1,
        "content": (
            "Qdrant is a vector database used to store "
            "and search embedding vectors."
        ),
        "metadata": {
            "document_id": TEST_DOCUMENT_ID,
            "filename": "test_document.txt",
            "content_type": "text/plain",
            "start_index": 100
        }
    }
]


stored_count = store_local_chunks(chunks)

print("Stored chunks:", stored_count)

client = get_qdrant_client()

results = client.scroll(
    collection_name=COLLECTION_NAME,
    scroll_filter=models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=TEST_DOCUMENT_ID)
            )
        ]
    ),
    limit=10,
    with_payload=True,
    with_vectors=True
)

points, next_offset = results

print("Retrieved points:", len(points))

for point in points:
    print("\nChunk ID:", point.payload["chunk_id"])
    print("Document ID:", point.payload["document_id"])
    print("Content:", point.payload["content"])
    print("Vector dimensions:", len(point.vector))
