
from app.services.retrieval_service import search_local_chunks


DOCUMENT_ID = "03b07802-62c7-4388-8bb3-5efd1b018ad7"

SEARCH_QUERIES = [
    {
        "topic": "Database migrations",
        "query": "How does the JARVIS project handle database migrations?"
    },
    {
        "topic": "Error handling",
        "query": "Explain the error handling architecture and exception handling implementation."
    },
    {
        "topic": "Authentication and authorization",
        "query": "How are application authentication, JWT tokens and authorization implemented?"
    },
    {
        "topic": "CI/CD and deployment",
        "query": "Explain the implemented CI/CD pipeline and deployment process."
    }
]


def inspect_candidates() -> None:

    for item in SEARCH_QUERIES:

        print("\n" + "=" * 100)
        print(f"TOPIC: {item['topic']}")
        print(f"QUERY: {item['query']}")
        print("=" * 100)

        results = search_local_chunks(
            query=item["query"],
            limit=10,
            document_id=DOCUMENT_ID
        )

        if not results:
            print("No matching chunks found.")
            continue

        for rank, result in enumerate(results, start=1):

            print(f"\nCandidate Rank: {rank}")
            print(f"Chunk ID: {result['chunk_id']}")
            print(f"Similarity Score: {result['score']:.4f}")
            print(f"Filename: {result['filename']}")
            print(f"Start Index: {result['start_index']}")
            print("-" * 80)
            print(result["content"])
            print("-" * 80)


if __name__ == "__main__":
    inspect_candidates()
