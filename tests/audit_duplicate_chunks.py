
import hashlib
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

from qdrant_client import models

from app.core.qdrant_config import get_qdrant_client
from app.services.local_qdrant_service import COLLECTION_NAME


DOCUMENT_ID = "03b07802-62c7-4388-8bb3-5efd1b018ad7"

REPORT_DIR = Path("reports")
REPORT_FILE = REPORT_DIR / "duplicate_chunk_audit.json"

NEAR_DUPLICATE_THRESHOLD = 0.85
SCROLL_BATCH_SIZE = 100


def normalize_content(content: str) -> str:
    content = re.sub(
        r"JARVIS Complete Engineering Book.*?\n",
        "",
        content,
        flags=re.IGNORECASE
    )
    content = re.sub(
        r"Page \d+\n",
        "",
        content,
        flags=re.IGNORECASE
    )
    content = re.sub(r"\s+", " ", content)

    return content.strip().lower()


def calculate_hash(content: str) -> str:
    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def fetch_all_chunks() -> list[dict]:
    client = get_qdrant_client()

    all_chunks = []
    offset = None

    while True:
        points, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=DOCUMENT_ID)
                    )
                ]
            ),
            limit=SCROLL_BATCH_SIZE,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )

        for point in points:
            payload = point.payload or {}
            metadata = payload.get("metadata") or {}
            content = payload.get("content", "")

            all_chunks.append({
                "point_id": str(point.id),
                "chunk_id": payload.get("chunk_id"),
                "start_index": payload.get("start_index"),
                "filename": metadata.get("filename"),
                "normalized_content": normalize_content(content)
            })

        if next_offset is None:
            break

        offset = next_offset

    return all_chunks


def find_exact_duplicates(chunks: list[dict]) -> list[dict]:
    groups = defaultdict(list)

    for chunk in chunks:
        content = chunk["normalized_content"]

        if not content:
            continue

        content_hash = calculate_hash(content)
        groups[content_hash].append(chunk)

    results = []

    for content_hash, group in groups.items():
        if len(group) > 1:
            results.append({
                "content_hash": content_hash,
                "chunks": [
                    {
                        "chunk_id": item["chunk_id"],
                        "point_id": item["point_id"],
                        "start_index": item["start_index"]
                    }
                    for item in group
                ]
            })

    return results


def find_near_duplicates(chunks: list[dict]) -> list[dict]:
    candidates = [
        chunk for chunk in chunks
        if chunk["normalized_content"]
    ]

    results = []
    total_pairs = (
        len(candidates) * (len(candidates) - 1) // 2
    )

    checked_pairs = 0
    expensive_comparisons = 0
    started_at = time.time()

    print(f"\nPossible pairs: {total_pairs}", flush=True)
    print("Starting optimized near-duplicate comparison...", flush=True)

    for index, first in enumerate(candidates):
        first_text = first["normalized_content"]

        for second in candidates[index + 1:]:
            second_text = second["normalized_content"]
            checked_pairs += 1

            # Similarity cannot exceed the shorter/longer
            # text-length ratio.
            shorter = min(len(first_text), len(second_text))
            longer = max(len(first_text), len(second_text))

            if longer == 0:
                continue

            if shorter / longer < NEAR_DUPLICATE_THRESHOLD:
                continue

            matcher = SequenceMatcher(
                None,
                first_text,
                second_text,
                autojunk=False
            )

            # quick_ratio is an inexpensive upper bound.
            if matcher.quick_ratio() < NEAR_DUPLICATE_THRESHOLD:
                continue

            expensive_comparisons += 1
            similarity = matcher.ratio()

            if similarity >= NEAR_DUPLICATE_THRESHOLD:
                results.append({
                    "chunk_a": {
                        "chunk_id": first["chunk_id"],
                        "start_index": first["start_index"]
                    },
                    "chunk_b": {
                        "chunk_id": second["chunk_id"],
                        "start_index": second["start_index"]
                    },
                    "similarity": round(similarity, 4)
                })

        if (index + 1) % 25 == 0:
            elapsed = round(time.time() - started_at, 2)

            print(
                f"Progress: {index + 1}/{len(candidates)} "
                f"chunks | pairs checked: {checked_pairs}/"
                f"{total_pairs} | detailed comparisons: "
                f"{expensive_comparisons} | elapsed: {elapsed}s",
                flush=True
            )

    print(
        f"Near-duplicate comparison completed. "
        f"Detailed comparisons: {expensive_comparisons}",
        flush=True
    )

    return results


def find_missing_offsets(chunks: list[dict]) -> list[dict]:
    return [
        {
            "chunk_id": chunk["chunk_id"],
            "point_id": chunk["point_id"],
            "start_index": chunk["start_index"]
        }
        for chunk in chunks
        if not isinstance(chunk["start_index"], int)
        or chunk["start_index"] < 0
    ]


def save_report(report: dict) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    REPORT_FILE.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"Report saved: {REPORT_FILE}", flush=True)


def main() -> None:
    print("Starting read-only duplicate audit...", flush=True)
    print(f"Collection: {COLLECTION_NAME}", flush=True)

    chunks = fetch_all_chunks()

    print(f"Total chunks inspected: {len(chunks)}", flush=True)

    exact_duplicates = find_exact_duplicates(chunks)
    missing_offsets = find_missing_offsets(chunks)

    report = {
        "audit_name": "RAG Knowledge Assistant Duplicate Chunk Audit",
        "document_id": DOCUMENT_ID,
        "collection_name": COLLECTION_NAME,
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "total_chunks": len(chunks),
        "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
        "summary": {
            "exact_duplicate_groups": len(exact_duplicates),
            "near_duplicate_pairs": None,
            "chunks_with_invalid_offsets": len(missing_offsets)
        },
        "exact_duplicate_groups": exact_duplicates,
        "near_duplicate_pairs": [],
        "invalid_offsets": missing_offsets,
        "audit_status": "exact_duplicate_audit_completed"
    }

    print(
        f"Exact duplicate groups: {len(exact_duplicates)}",
        flush=True
    )

    print(
        f"Invalid offsets: {len(missing_offsets)}",
        flush=True
    )

    # Save a preliminary report before expensive analysis.
    save_report(report)

    near_duplicates = find_near_duplicates(chunks)

    report["near_duplicate_pairs"] = near_duplicates
    report["summary"]["near_duplicate_pairs"] = len(near_duplicates)
    report["audit_status"] = "completed"
    report["completed_at"] = datetime.now(timezone.utc).isoformat()

    # Update the same report with completed results.
    save_report(report)

    print("\nFINAL AUDIT SUMMARY", flush=True)
    print(f"Total chunks: {len(chunks)}", flush=True)
    print(
        f"Exact duplicate groups: {len(exact_duplicates)}",
        flush=True
    )
    print(
        f"Near-duplicate pairs: {len(near_duplicates)}",
        flush=True
    )
    print(
        f"Invalid offsets: {len(missing_offsets)}",
        flush=True
    )
    print("Audit completed. No Qdrant data was modified.", flush=True)


if __name__ == "__main__":
    main()
