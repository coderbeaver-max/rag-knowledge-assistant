
from app.services.retrieval_service import search_local_chunks


queries = [
    "How does the JARVIS project handle database migrations?",
    "How is error handling implemented in JARVIS?",
    "How is authentication and authorization implemented?",
]

for query in queries:
    print("\n" + "=" * 80)
    print(f"QUERY: {query}")
    print("=" * 80)

    results = search_local_chunks(query, limit=5)

    print(f"Results returned: {len(results)}")

    for result in results:
        print(f"\nScore: {result['score']:.4f}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Filename: {result['filename']}")
        print(f"Content:\n{result['content'][:500]}")
