
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

from pypdf import PdfReader


PDF_PATH = Path(
    "uploads/03b07802-62c7-4388-8bb3-5efd1b018ad7.pdf"
)

REPORT_PATH = Path(
    "reports/pdf_duplicate_page_audit.json"
)

NEAR_DUPLICATE_THRESHOLD = 0.90
PROGRESS_INTERVAL = 10


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def save_report(report: dict):
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )


def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(PDF_PATH)

    print("Reading PDF...", flush=True)

    reader = PdfReader(str(PDF_PATH))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        extracted_text = page.extract_text() or ""

        pages.append({
            "page_number": page_number,
            "text": normalize_text(extracted_text)
        })

        if page_number % 25 == 0:
            print(
                f"Extracted {page_number}/{len(reader.pages)} pages",
                flush=True
            )

    print("\nTotal PDF pages:", len(pages), flush=True)

    # 1. Exact duplicate page detection
    hash_groups = defaultdict(list)

    for page in pages:
        content = page["text"]

        if not content:
            continue

        digest = hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

        hash_groups[digest].append(page["page_number"])

    exact_duplicate_groups = [
        {
            "page_numbers": page_numbers,
            "count": len(page_numbers)
        }
        for page_numbers in hash_groups.values()
        if len(page_numbers) > 1
    ]

    # 2. Preliminary report
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_pdf": str(PDF_PATH),
        "total_pages": len(pages),
        "exact_duplicate_group_count": len(exact_duplicate_groups),
        "exact_duplicate_groups": exact_duplicate_groups,
        "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
        "near_duplicate_page_pairs": [],
        "near_duplicate_pair_count": 0,
        "audit_status": "near_duplicate_analysis_in_progress"
    }

    save_report(report)

    print(
        "Exact duplicate page groups:",
        len(exact_duplicate_groups),
        flush=True
    )

    print("Initial report saved.", flush=True)

    # 3. Near-duplicate page detection
    near_pairs = []

    total_pairs = len(pages) * (len(pages) - 1) // 2
    checked = 0

    for i in range(len(pages)):
        first = pages[i]["text"]

        if not first:
            continue

        for j in range(i + 1, len(pages)):
            second = pages[j]["text"]
            checked += 1

            if not second or first == second:
                continue

            # Cheap length-based filtering
            length_ratio = min(
                len(first),
                len(second)
            ) / max(
                len(first),
                len(second)
            )

            if length_ratio < NEAR_DUPLICATE_THRESHOLD:
                continue

            # Fast similarity comparison
            matcher = SequenceMatcher(
                None,
                first,
                second
            )

            if matcher.quick_ratio() < NEAR_DUPLICATE_THRESHOLD:
                continue

            similarity = matcher.ratio()

            if similarity >= NEAR_DUPLICATE_THRESHOLD:
                near_pairs.append({
                    "page_1": pages[i]["page_number"],
                    "page_2": pages[j]["page_number"],
                    "similarity": round(similarity, 4)
                })

        # Visible progress after every page
        print(
            f"Compared page {i + 1}/{len(pages)} | "
            f"Pairs checked: {checked}/{total_pairs} | "
            f"Near duplicates found: {len(near_pairs)}",
            flush=True
        )

        # Save intermediate progress
        if (i + 1) % PROGRESS_INTERVAL == 0:
            report["near_duplicate_page_pairs"] = near_pairs
            report["near_duplicate_pair_count"] = len(near_pairs)
            report["audit_status"] = (
                "near_duplicate_analysis_in_progress"
            )
            save_report(report)

    # 4. Final report
    report["near_duplicate_page_pairs"] = near_pairs
    report["near_duplicate_pair_count"] = len(near_pairs)
    report["audit_status"] = "completed"
    report["completed_at"] = datetime.now(timezone.utc).isoformat()

    save_report(report)

    print("\n--- PDF Page Audit Results ---")
    print("Total pages:", len(pages))
    print("Exact duplicate groups:", len(exact_duplicate_groups))
    print("Near duplicate page pairs:", len(near_pairs))
    print("Report:", REPORT_PATH)
    print("Audit status: completed")


if __name__ == "__main__":
    main()
