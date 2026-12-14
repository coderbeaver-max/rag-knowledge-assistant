
import pytest

from app.services.retrieval_service import search_local_chunks


DOCUMENT_ID = "03b07802-62c7-4388-8bb3-5efd1b018ad7"

TEST_QUERIES = [
    "How does the JARVIS project handle database migrations?",
    "Explain the error handling architecture.",
    "How is authentication and authorization implemented?",
    "What is the deployment and CI/CD process?",
]


@pytest.mark.parametrize("query", TEST_QUERIES)
def test_search_local_chunks(query: str):
    """
    Integration test for semantic retrieval.

    Requires:
    - Qdrant running
    - Existing collection
    - Previously indexed document
    - Local embedding model available
    """

    results = search_local_chunks(
        query=query,
        limit=5,
        document_id=DOCUMENT_ID
    )

    # Verify that retrieval returns results.
    assert isinstance(results, list), (
        "Retrieval should return a list"
    )

    assert results, (
        f"No matching chunks found for query: {query}"
    )

    # Verify the structure and data of every retrieved chunk.
    for result in results:

        assert isinstance(result, dict)

        assert "score" in result
        assert "content" in result
        assert "document_id" in result
        assert "chunk_id" in result
        assert "filename" in result
        assert "start_index" in result
        assert "metadata" in result

        assert isinstance(result["score"], (int, float))
        assert isinstance(result["content"], str)
        assert result["content"].strip()

        assert result["document_id"] == DOCUMENT_ID
        assert result["chunk_id"] is not None

        assert isinstance(result["metadata"], dict)

    # Verify result limit.
    assert len(results) <= 5

    # Verify descending similarity score order.
    scores = [result["score"] for result in results]

    assert scores == sorted(scores, reverse=True)


def main():
    """
    Manually execute retrieval queries and display results.
    """

    for query in TEST_QUERIES:

        print("\n" + "=" * 80)
        print("QUERY:", query)
        print("=" * 80)

        results = search_local_chunks(
            query=query,
            limit=5,
            document_id=DOCUMENT_ID
        )

        if not results:
            print("No matching chunks found.")
            continue

        for index, result in enumerate(results, start=1):

            print(f"\nResult #{index}")
            print("Similarity score:", round(result["score"], 4))
            print("Filename:", result["filename"])
            print("Document ID:", result["document_id"])
            print("Chunk ID:", result["chunk_id"])
            print("Start index:", result["start_index"])
            print("Metadata:", result["metadata"])
            print("Content:")
            print(result["content"])


if __name__ == "__main__":
    main()
