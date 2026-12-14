from uuid import uuid4

from app.services.qdrant_service import store_chunks
from app.core.qdrant_config import get_qdrant_client


test_document_id = str(uuid4())

test_chunks = [
    {
        "chunk_id": 0,
        "content": "JARVIS is an AI assistant for engineering documentation.",
        "metadata": {
            "document_id": test_document_id,
            "filename": "test_document.txt",
            "content_type": "text/plain",
            "start_index": 0
        }
    },
    {
        "chunk_id": 1,
        "content": "Qdrant stores vectors and enables semantic similarity search.",
        "metadata": {
            "document_id": test_document_id,
            "filename": "test_document.txt",
            "content_type": "text/plain",
            "start_index": 56
        }
    }
]


stored_count = store_chunks(test_chunks)

print("Chunks submitted:", len(test_chunks))
print("Chunks stored:", stored_count)


client = get_qdrant_client()

result = client.scroll(
    collection_name="jarvis_documents",
    scroll_filter={
        "must": [
            {
                "key": "document_id",
                "match": {
                    "value": test_document_id
                }
            }
        ]
    },
    limit=10,
    with_payload=True,
    with_vectors=False
)

points, next_page = result

print("Points retrieved:", len(points))

for point in points:
    print("Chunk ID:", point.payload["chunk_id"])
    print("Content:", point.payload["content"])