
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

from app.services.chunking_service import chunk_document


SOURCE_PATH = Path("reports/handbook_extracted_text.txt")
REPORT_PATH = Path("reports/generated_chunk_duplicate_audit.json")

THRESHOLD = 0.85


def normalize_content(content):
    return re.sub(r"\s+", " ", content).strip().casefold()


def save_report(report):
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )


def main():
    text = SOURCE_PATH.read_text(encoding="utf-8")

    chunks = chunk_document(
        text=text,
        metadata={"filename": "handbook_test"}
    )

    print("Generated chunks:", len(chunks), flush=True)

    normalized = [
        normalize_content(chunk["content"])
        for chunk in chunks
    ]

    # Exact duplicate detection
    groups = defaultdict(list)

    for chunk, content in zip(chunks, normalized):
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        groups[digest].append(chunk)

    exact_groups = [
        {
            "chunk_ids": [c["chunk_id"] for c in group],
            "start_indices": [
                c["metadata"]["start_index"] for c in group
            ],
            "count": len(group)
        }
        for group in groups.values()
        if len(group) > 1
    ]

    invalid_offsets = [
        {
            "chunk_id": c["chunk_id"],
            "start_index": c["metadata"]["start_index"]
        }
        for c in chunks
        if c["metadata"]["start_index"] < 0
    ]

    duplicate_ids = {
        chunk_id
        for group in exact_groups
        for chunk_id in group["chunk_ids"]
    }

    # Save initial report immediately
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_chunks": len(chunks),
        "exact_duplicate_group_count": len(exact_groups),
        "chunks_in_exact_duplicate_groups": len(duplicate_ids),
        "near_duplicate_pair_count": 0,
        "near_duplicate_threshold": THRESHOLD,
        "invalid_offset_count": len(invalid_offsets),
        "exact_duplicate_groups": exact_groups,
        "near_duplicate_pairs": [],
        "invalid_offsets": invalid_offsets,
        "audit_status": "near_duplicate_analysis_in_progress"
    }

    save_report(report)

    print("Initial report saved.", flush=True)
    print("Starting near-duplicate analysis...", flush=True)

    # Near-duplicate analysis
    near_pairs = []
    total_pairs = len(chunks) * (len(chunks) - 1) // 2
    checked = 0

    for i in range(len(chunks)):
        first = normalized[i]

        for j in range(i + 1, len(chunks)):
            second = normalized[j]
            checked += 1

            if first and second and first != second:
                ratio = min(len(first), len(second)) / max(
                    len(first), len(second)
                )

                if ratio >= THRESHOLD:
                    matcher = SequenceMatcher(
                        None,
                        first,
                        second,
                        autojunk=False
                    )

                    if matcher.quick_ratio() >= THRESHOLD:
                        similarity = matcher.ratio()

                        if similarity >= THRESHOLD:
                            near_pairs.append({
                                "chunk_id_1": chunks[i]["chunk_id"],
                                "chunk_id_2": chunks[j]["chunk_id"],
                                "similarity": round(similarity, 4)
                            })

            if checked % 10000 == 0:
                print(
                    f"Progress: {checked}/{total_pairs} "
                    f"({checked / total_pairs * 100:.1f}%)",
                    flush=True
                )

    report["near_duplicate_pair_count"] = len(near_pairs)
    report["near_duplicate_pairs"] = near_pairs
    report["audit_status"] = "completed"

    save_report(report)

    print("\nAudit completed.", flush=True)
    print("Exact duplicate groups:", len(exact_groups))
    print("Chunks in exact duplicate groups:", len(duplicate_ids))
    print("Near duplicate pairs:", len(near_pairs))
    print("Invalid offsets:", len(invalid_offsets))
    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    main()
