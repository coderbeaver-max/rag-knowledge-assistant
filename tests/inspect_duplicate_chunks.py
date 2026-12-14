
import re
from difflib import SequenceMatcher
from pprint import pprint

from qdrant_client import models

from app.core.qdrant_config import get_qdrant_client
from app.services.local_qdrant_service import COLLECTION_NAME


DOCUMENT_ID = "03b07802-62c7-4388-8bb3-5efd1b018ad7"

TARGET_CHUNK_IDS = [
    152, 233,
    360, 466,
    361, 284,
    500, 565,
    422
]


def normalize_content(content: str) -> str:
    """Normalize whitespace and remove PDF page-header differences."""
    content = re.sub(r"JARVIS Complete Engineering Book.*?\n", "", content)
    content = re.sub(r"Page \d+\n", "", content)
    return " ".join(content.split()).strip().lower()


def inspect_chunks() -> None:
    client = get_qdrant_client()

    print(f"Collection: {COLLECTION_NAME}")
    print(f"Document ID: {DOCUMENT_ID}")
    print("-" * 80)

    response = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=DOCUMENT_ID)
                )
            ]
        ),
        limit=1000,
        with_payload=True,
        with_vectors=False
    )

    points, next_offset = response

    if next_offset is not None:
        print("WARNING: More than one scroll page exists.")
        print("This script inspected only the first 1000 records.")

    chunks = {}

    for point in points:
        payload = point.payload or {}
        chunk_id = payload.get("chunk_id")

        if chunk_id in TARGET_CHUNK_IDS:
            chunks[chunk_id] = {
                "point_id": str(point.id),
                "chunk_id": chunk_id,
                "start_index": payload.get("start_index"),
                "document_id": payload.get("document_id"),
                "metadata": payload.get("metadata", {}),
                "content": payload.get("content", "")
            }

    print(f"Total document points inspected: {len(points)}")
    print(f"Target chunks found: {len(chunks)}")
    print()

    for chunk_id in TARGET_CHUNK_IDS:
        chunk = chunks.get(chunk_id)

        print("=" * 80)
        print(f"CHUNK ID: {chunk_id}")

        if not chunk:
            print("NOT FOUND")
            continue

        print(f"Qdrant point ID: {chunk['point_id']}")
        print(f"Start index: {chunk['start_index']}")
        print("Metadata:")
        pprint(chunk["metadata"])

        print("\nCONTENT:")
        print(chunk["content"])
        print()

    print("\n" + "=" * 80)
    print("DUPLICATE / SIMILARITY COMPARISON")
    print("=" * 80)

    found_pairs = 0

    for index, first_id in enumerate(TARGET_CHUNK_IDS):
        first = chunks.get(first_id)

        if not first:
            continue

        for second_id in TARGET_CHUNK_IDS[index + 1:]:
            second = chunks.get(second_id)

            if not second:
                continue

            first_text = normalize_content(first["content"])
            second_text = normalize_content(second["content"])

            similarity = SequenceMatcher(
                None,
                first_text,
                second_text
            ).ratio()

            if similarity >= 0.80:
                found_pairs += 1

                print(
                    f"\nChunks {first_id} and {second_id}: "
                    f"{similarity:.2%} similarity"
                )
                print(
                    f"Start indexes: "
                    f"{first['start_index']} / {second['start_index']}"
                )

    if found_pairs == 0:
        print("No highly similar pairs found among the target chunks.")

    print("\nInspection completed. No Qdrant data was modified.")


if __name__ == "__main__":
    inspect_chunks()
