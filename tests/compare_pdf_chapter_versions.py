
from collections import defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
import json
import re

from pypdf import PdfReader


PDF_PATH = Path(
    "uploads/03b07802-62c7-4388-8bb3-5efd1b018ad7.pdf"
)

REPORT_DIR = Path("reports")
JSON_REPORT = REPORT_DIR / "pdf_chapter_version_comparison.json"
TEXT_REPORT = REPORT_DIR / "pdf_chapter_version_comparison.txt"

# Page numbers are 1-based and inclusive.
CHAPTERS = {
    "chapter_6": {
        "title": "Combined AWS + CI/CD Troubleshooting Playbook",
        "start": 56,
        "end": 78,
    },
    "chapter_7": {
        "title": "Original CI/CD Troubleshooting Playbook Source",
        "start": 79,
        "end": 93,
    },
    "chapter_8": {
        "title": "AWS Runbook Updated v2 DOCX",
        "start": 94,
        "end": 110,
    },
    "chapter_9": {
        "title": "AWS Runbook Addendum",
        "start": 111,
        "end": 112,
    },
    "chapter_10": {
        "title": "AWS Runbook Updated DOCX",
        "start": 113,
        "end": 127,
    },
    "chapter_11": {
        "title": "Original AWS Runbook DOCX",
        "start": 128,
        "end": 135,
    },
    "chapter_12": {
        "title": "Original AWS Runbook PDF",
        "start": 136,
        "end": 147,
    },
    "chapter_13": {
        "title": "Updated AWS Runbook PDF",
        "start": 148,
        "end": 168,
    },
    "chapter_14": {
        "title": "Updated v2 AWS Runbook PDF",
        "start": 169,
        "end": 191,
    },
}

SIMILARITY_THRESHOLD = 0.75
HIGH_SIMILARITY_THRESHOLD = 0.90
MIN_TEXT_LENGTH = 100


def normalize_text(text: str) -> str:
    text = text.casefold()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_pages():
    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"Source PDF not found: {PDF_PATH}"
        )

    reader = PdfReader(str(PDF_PATH))

    if len(reader.pages) != 197:
        raise ValueError(
            f"Expected 197 pages, found {len(reader.pages)}"
        )

    pages = {}

    for page_number, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        normalized = normalize_text(raw_text)

        pages[page_number] = {
            "raw_text": raw_text,
            "normalized_text": normalized,
            "character_count": len(normalized),
            "hash": sha256(
                normalized.encode("utf-8")
            ).hexdigest(),
        }

    return pages


def get_chapter_pages(pages, chapter):
    return [
        page_number
        for page_number in range(
            chapter["start"],
            chapter["end"] + 1
        )
        if pages[page_number]["character_count"] >= MIN_TEXT_LENGTH
    ]


def compare_page_groups(pages, chapter_a, chapter_b):
    pages_a = get_chapter_pages(pages, chapter_a)
    pages_b = get_chapter_pages(pages, chapter_b)

    matches = []

    for page_a in pages_a:
        text_a = pages[page_a]["normalized_text"]

        for page_b in pages_b:
            text_b = pages[page_b]["normalized_text"]

            # Avoid expensive comparisons when lengths differ greatly.
            shorter = min(len(text_a), len(text_b))
            longer = max(len(text_a), len(text_b))

            if not longer or shorter / longer < 0.50:
                continue

            matcher = SequenceMatcher(
                None,
                text_a,
                text_b,
                autojunk=True
            )

            ratio = matcher.ratio()

            if ratio >= SIMILARITY_THRESHOLD:
                matches.append({
                    "page_a": page_a,
                    "page_b": page_b,
                    "similarity": round(ratio, 4),
                    "classification": (
                        "very_high"
                        if ratio >= HIGH_SIMILARITY_THRESHOLD
                        else "high"
                    ),
                })

    matches.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return {
        "chapter_a": chapter_a,
        "chapter_b": chapter_b,
        "pages_compared_a": len(pages_a),
        "pages_compared_b": len(pages_b),
        "matching_page_pairs": len(matches),
        "very_high_similarity_pairs": sum(
            item["similarity"] >= HIGH_SIMILARITY_THRESHOLD
            for item in matches
        ),
        "matches": matches,
    }


def build_comparison_pairs():
    return [
        ("chapter_6", "chapter_7"),
        ("chapter_8", "chapter_10"),
        ("chapter_8", "chapter_14"),
        ("chapter_10", "chapter_11"),
        ("chapter_10", "chapter_12"),
        ("chapter_10", "chapter_13"),
        ("chapter_10", "chapter_14"),
        ("chapter_11", "chapter_12"),
        ("chapter_12", "chapter_13"),
        ("chapter_13", "chapter_14"),
        ("chapter_9", "chapter_8"),
        ("chapter_9", "chapter_10"),
        ("chapter_9", "chapter_14"),
    ]


def build_report(pages):
    comparisons = []

    for chapter_a_key, chapter_b_key in build_comparison_pairs():
        chapter_a = CHAPTERS[chapter_a_key]
        chapter_b = CHAPTERS[chapter_b_key]

        print(
            f"Comparing {chapter_a_key} "
            f"with {chapter_b_key}..."
        )

        result = compare_page_groups(
            pages,
            chapter_a,
            chapter_b
        )

        result["chapter_a_key"] = chapter_a_key
        result["chapter_b_key"] = chapter_b_key

        comparisons.append(result)

    return {
        "source_pdf": str(PDF_PATH),
        "total_pages": len(pages),
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "high_similarity_threshold": HIGH_SIMILARITY_THRESHOLD,
        "comparison_count": len(comparisons),
        "chapters": CHAPTERS,
        "comparisons": comparisons,
        "limitations": [
            "Page similarity is based on extracted text, not visual layout.",
            "A high similarity score does not prove two pages are interchangeable.",
            "Low similarity does not prove the content is unique.",
            "This report does not delete, modify, or re-ingest any source data.",
            "Passage-level semantic comparison requires a separate review.",
        ],
    }


def write_text_report(report):
    lines = [
        "JARVIS CHAPTER VERSION COMPARISON",
        "=" * 80,
        f"Source PDF: {report['source_pdf']}",
        f"Total pages: {report['total_pages']}",
        f"Comparison groups: {report['comparison_count']}",
        f"Similarity threshold: {report['similarity_threshold']}",
        "",
        "COMPARISON RESULTS",
        "=" * 80,
    ]

    for comparison in report["comparisons"]:
        key_a = comparison["chapter_a_key"]
        key_b = comparison["chapter_b_key"]

        lines.extend([
            "",
            f"{key_a} vs {key_b}",
            "-" * 80,
            f"Matching page pairs: {comparison['matching_page_pairs']}",
            (
                "Very high similarity pairs: "
                f"{comparison['very_high_similarity_pairs']}"
            ),
        ])

        for match in comparison["matches"]:
            lines.append(
                f"Page {match['page_a']} vs "
                f"Page {match['page_b']} | "
                f"Similarity: {match['similarity']:.4f} | "
                f"{match['classification']}"
            )

    lines.extend([
        "",
        "LIMITATIONS",
        "=" * 80,
    ])

    lines.extend(
        f"- {item}"
        for item in report["limitations"]
    )

    TEXT_REPORT.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Extracting PDF pages...")
    pages = extract_pages()

    print(f"Extracted {len(pages)} pages.")

    report = build_report(pages)

    JSON_REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    write_text_report(report)

    print("\nComparison completed.")
    print(f"JSON report: {JSON_REPORT}")
    print(f"Text report: {TEXT_REPORT}")

    for comparison in report["comparisons"]:
        print(
            f"{comparison['chapter_a_key']} vs "
            f"{comparison['chapter_b_key']}: "
            f"{comparison['matching_page_pairs']} matching pairs"
        )


if __name__ == "__main__":
    main()
