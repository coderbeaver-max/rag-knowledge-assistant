
from collections import Counter, defaultdict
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
JSON_REPORT = REPORT_DIR / "pdf_paragraph_version_comparison.json"
TEXT_REPORT = REPORT_DIR / "pdf_paragraph_version_comparison.txt"

# Page numbers are 1-based and inclusive.
CHAPTERS = {
    "chapter_6": {"start": 56, "end": 78},
    "chapter_7": {"start": 79, "end": 93},
    "chapter_8": {"start": 94, "end": 110},
    "chapter_9": {"start": 111, "end": 112},
    "chapter_10": {"start": 113, "end": 127},
    "chapter_11": {"start": 128, "end": 135},
    "chapter_12": {"start": 136, "end": 147},
    "chapter_13": {"start": 148, "end": 168},
    "chapter_14": {"start": 169, "end": 191},
}

COMPARISON_PAIRS = [
    ("chapter_6", "chapter_7"),
    ("chapter_13", "chapter_14"),
    ("chapter_8", "chapter_14"),
    ("chapter_10", "chapter_11"),
    ("chapter_12", "chapter_13"),
]

FUZZY_THRESHOLD = 0.90
MIN_PARAGRAPH_LENGTH = 80
MAX_EXCERPT_LENGTH = 300


def normalize_paragraph(text: str) -> str:
    text = text.casefold()
    text = re.sub(r"\s+", " ", text)
    text = text.strip()

    # Remove recurring consolidated-book page headers.
    text = re.sub(
        r"jarvis complete engineering book.*?"
        r"indexed edition.*?\d{4}-\d{2}-\d{2}",
        "",
        text,
    )

    text = re.sub(r"\[pdf page \d+\]", "", text)
    return text.strip()


def extract_paragraphs(reader, chapter_key):
    chapter = CHAPTERS[chapter_key]
    paragraphs = []

    for page_number in range(
        chapter["start"],
        chapter["end"] + 1,
    ):
        page_text = reader.pages[page_number - 1].extract_text() or ""

        # Split on blank lines. Keep page number for traceability.
        raw_paragraphs = re.split(
            r"\n\s*\n",
            page_text
        )

        for raw in raw_paragraphs:
            normalized = normalize_paragraph(raw)

            if len(normalized) < MIN_PARAGRAPH_LENGTH:
                continue

            paragraphs.append({
                "page": page_number,
                "text": normalized,
                "hash": sha256(
                    normalized.encode("utf-8")
                ).hexdigest(),
            })

    return paragraphs


def build_exact_matches(paragraphs_a, paragraphs_b):
    """
    Match repeated paragraphs as occurrences, not just unique strings.
    This preserves duplicate counts.
    """
    index_b = defaultdict(list)

    for position, paragraph in enumerate(paragraphs_b):
        index_b[paragraph["hash"]].append(position)

    used_b = set()
    matches = []
    unmatched_a = []

    for paragraph_a in paragraphs_a:
        candidates = index_b.get(paragraph_a["hash"], [])

        available = [
            position
            for position in candidates
            if position not in used_b
        ]

        if not available:
            unmatched_a.append(paragraph_a)
            continue

        position_b = available[0]
        used_b.add(position_b)
        paragraph_b = paragraphs_b[position_b]

        matches.append({
            "page_a": paragraph_a["page"],
            "page_b": paragraph_b["page"],
            "similarity": 1.0,
            "match_type": "exact",
            "text_a": paragraph_a["text"],
            "text_b": paragraph_b["text"],
        })

    unmatched_b = [
        paragraph
        for position, paragraph in enumerate(paragraphs_b)
        if position not in used_b
    ]

    return matches, unmatched_a, unmatched_b


def build_fuzzy_matches(unmatched_a, unmatched_b):
    """
    Compare only paragraphs not already matched exactly.

    Greedy one-to-one matching prevents one paragraph from being
    counted as a match for multiple paragraphs in the other version.
    """
    candidates = []

    for index_a, paragraph_a in enumerate(unmatched_a):
        text_a = paragraph_a["text"]

        for index_b, paragraph_b in enumerate(unmatched_b):
            text_b = paragraph_b["text"]

            shorter = min(len(text_a), len(text_b))
            longer = max(len(text_a), len(text_b))

            if not longer or shorter / longer < 0.70:
                continue

            matcher = SequenceMatcher(
                None,
                text_a,
                text_b,
                autojunk=True,
            )

            # Cheap candidate filter before full ratio.
            if matcher.quick_ratio() < FUZZY_THRESHOLD:
                continue

            score = matcher.ratio()

            if score >= FUZZY_THRESHOLD:
                candidates.append({
                    "index_a": index_a,
                    "index_b": index_b,
                    "similarity": round(score, 4),
                })

    candidates.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    used_a = set()
    used_b = set()
    matches = []

    for candidate in candidates:
        index_a = candidate["index_a"]
        index_b = candidate["index_b"]

        if index_a in used_a or index_b in used_b:
            continue

        used_a.add(index_a)
        used_b.add(index_b)

        paragraph_a = unmatched_a[index_a]
        paragraph_b = unmatched_b[index_b]

        matches.append({
            "page_a": paragraph_a["page"],
            "page_b": paragraph_b["page"],
            "similarity": candidate["similarity"],
            "match_type": "near_duplicate",
            "text_a": paragraph_a["text"],
            "text_b": paragraph_b["text"],
        })

    remaining_a = [
        paragraph
        for index, paragraph in enumerate(unmatched_a)
        if index not in used_a
    ]

    remaining_b = [
        paragraph
        for index, paragraph in enumerate(unmatched_b)
        if index not in used_b
    ]

    return matches, remaining_a, remaining_b


def compare_chapters(reader, chapter_a_key, chapter_b_key):
    print(
        f"\nExtracting {chapter_a_key} "
        f"and {chapter_b_key}..."
    )

    paragraphs_a = extract_paragraphs(
        reader,
        chapter_a_key,
    )
    paragraphs_b = extract_paragraphs(
        reader,
        chapter_b_key,
    )

    print(
        f"Paragraphs: {len(paragraphs_a)} vs "
        f"{len(paragraphs_b)}"
    )

    exact_matches, unmatched_a, unmatched_b = (
        build_exact_matches(
            paragraphs_a,
            paragraphs_b,
        )
    )

    fuzzy_matches, unique_a, unique_b = build_fuzzy_matches(
        unmatched_a,
        unmatched_b,
    )

    return {
        "chapter_a": chapter_a_key,
        "chapter_b": chapter_b_key,
        "paragraph_count_a": len(paragraphs_a),
        "paragraph_count_b": len(paragraphs_b),
        "exact_match_count": len(exact_matches),
        "near_duplicate_match_count": len(fuzzy_matches),
        "unique_paragraph_count_a": len(unique_a),
        "unique_paragraph_count_b": len(unique_b),
        "exact_matches": exact_matches,
        "near_duplicate_matches": fuzzy_matches,
        "unique_to_a": unique_a,
        "unique_to_b": unique_b,
    }


def shorten(text):
    if len(text) <= MAX_EXCERPT_LENGTH:
        return text

    return text[:MAX_EXCERPT_LENGTH] + "..."


def write_text_report(report):
    lines = [
        "JARVIS PARAGRAPH VERSION COMPARISON",
        "=" * 80,
        f"Source PDF: {report['source_pdf']}",
        f"Comparison count: {report['comparison_count']}",
        f"Fuzzy threshold: {FUZZY_THRESHOLD}",
        f"Minimum paragraph length: {MIN_PARAGRAPH_LENGTH}",
        "",
    ]

    for result in report["comparisons"]:
        lines.extend([
            "",
            "=" * 80,
            f"{result['chapter_a']} vs {result['chapter_b']}",
            "=" * 80,
            f"Paragraphs A: {result['paragraph_count_a']}",
            f"Paragraphs B: {result['paragraph_count_b']}",
            f"Exact matches: {result['exact_match_count']}",
            (
                "Near-duplicate matches: "
                f"{result['near_duplicate_match_count']}"
            ),
            f"Unique to A: {result['unique_paragraph_count_a']}",
            f"Unique to B: {result['unique_paragraph_count_b']}",
        ])

        lines.append("\nUNIQUE TO A")

        for paragraph in result["unique_to_a"]:
            lines.append(
                f"[Page {paragraph['page']}] "
                f"{shorten(paragraph['text'])}"
            )

        lines.append("\nUNIQUE TO B")

        for paragraph in result["unique_to_b"]:
            lines.append(
                f"[Page {paragraph['page']}] "
                f"{shorten(paragraph['text'])}"
            )

        lines.append("\nNEAR DUPLICATES")

        for match in result["near_duplicate_matches"]:
            lines.append(
                f"[Page {match['page_a']} vs "
                f"Page {match['page_b']}] "
                f"Similarity: {match['similarity']}"
            )
            lines.append(f"A: {shorten(match['text_a'])}")
            lines.append(f"B: {shorten(match['text_b'])}")

    lines.extend([
        "",
        "=" * 80,
        "INTERPRETATION LIMITATIONS",
        "=" * 80,
        "- Exact matches compare normalized extracted paragraphs.",
        "- Near duplicates use SequenceMatcher, not semantic meaning.",
        "- Paragraph splitting depends on PDF text extraction.",
        "- A unique paragraph may be a page-layout or extraction artifact.",
        "- Review unique passages before deciding which version to retain.",
        "- No source pages or Qdrant records were modified.",
    ])

    TEXT_REPORT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"Source PDF not found: {PDF_PATH}"
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    reader = PdfReader(str(PDF_PATH))

    if len(reader.pages) != 197:
        raise ValueError(
            f"Expected 197 pages, found {len(reader.pages)}"
        )

    comparisons = []

    for chapter_a, chapter_b in COMPARISON_PAIRS:
        result = compare_chapters(
            reader,
            chapter_a,
            chapter_b,
        )
        comparisons.append(result)

    report = {
        "source_pdf": str(PDF_PATH),
        "total_pages": len(reader.pages),
        "comparison_count": len(comparisons),
        "fuzzy_threshold": FUZZY_THRESHOLD,
        "minimum_paragraph_length": MIN_PARAGRAPH_LENGTH,
        "comparisons": comparisons,
        "read_only": True,
    }

    JSON_REPORT.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    write_text_report(report)

    print("\nParagraph comparison completed.")

    for result in comparisons:
        print(
            f"{result['chapter_a']} vs "
            f"{result['chapter_b']}: "
            f"{result['exact_match_count']} exact, "
            f"{result['near_duplicate_match_count']} near-duplicate, "
            f"{result['unique_paragraph_count_a']} unique A, "
            f"{result['unique_paragraph_count_b']} unique B"
        )

    print(f"\nJSON report: {JSON_REPORT}")
    print(f"Text report: {TEXT_REPORT}")


if __name__ == "__main__":
    main()
