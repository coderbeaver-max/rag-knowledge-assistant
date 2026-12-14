
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from pypdf import PdfReader


PDF_PATH = Path(
    "uploads/03b07802-62c7-4388-8bb3-5efd1b018ad7.pdf"
)

JSON_REPORT = Path("reports/pdf_document_inventory.json")
TEXT_REPORT = Path("reports/pdf_document_inventory.txt")


CHAPTER_PATTERN = re.compile(
    r"Chapter\s+(\d+)\s*:\s*(.*?)"
    r"(?=\s+Source file:|\r?\n|$)",
    re.IGNORECASE
)

SOURCE_PATTERN = re.compile(
    r"Source file:\s*(.+?)(?=\s*\|\s*Format:|\n|$)",
    re.IGNORECASE
)

PDF_PAGE_PATTERN = re.compile(
    r"\[PDF page\s+(\d+)\]",
    re.IGNORECASE
)


def normalize_filename(filename: str) -> str:
    return re.sub(r"\s+", " ", filename).strip()


def extract_page_inventory(reader):
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""

        chapters = []
        for match in CHAPTER_PATTERN.finditer(raw_text):
            chapters.append({
                "chapter_number": int(match.group(1)),
                "chapter_title": match.group(2).strip()
            })

        source_files = [
            normalize_filename(match.group(1))
            for match in SOURCE_PATTERN.finditer(raw_text)
        ]

        embedded_page_numbers = [
            int(match.group(1))
            for match in PDF_PAGE_PATTERN.finditer(raw_text)
        ]

        pages.append({
            "pdf_page": page_number,
            "character_count": len(raw_text),
            "chapters": chapters,
            "source_files": source_files,
            "embedded_pdf_pages": embedded_page_numbers,
            "text_preview": re.sub(
                r"\s+", " ", raw_text
            ).strip()[:350]
        })

        if page_number % 25 == 0:
            print(
                f"Inspected {page_number}/{len(reader.pages)} pages",
                flush=True
            )

    return pages


def build_chapter_inventory(pages):
    chapter_starts = []

    for page in pages:
        for chapter in page["chapters"]:
            chapter_starts.append({
                "chapter_number": chapter["chapter_number"],
                "chapter_title": chapter["chapter_title"],
                "start_page": page["pdf_page"],
                "source_files": page["source_files"].copy()
            })

    chapter_starts.sort(key=lambda item: item["start_page"])

    inventory = []

    for index, chapter in enumerate(chapter_starts):
        if index + 1 < len(chapter_starts):
            end_page = (
                chapter_starts[index + 1]["start_page"] - 1
            )
        else:
            end_page = len(pages)

        inventory.append({
            **chapter,
            "end_page": end_page,
            "page_count": end_page - chapter["start_page"] + 1
        })

    return inventory


def build_source_file_inventory(pages):
    source_occurrences = defaultdict(list)

    for page in pages:
        for filename in page["source_files"]:
            if page["pdf_page"] not in source_occurrences[filename]:
                source_occurrences[filename].append(
                    page["pdf_page"]
                )

    return [
        {
            "source_filename": filename,
            "first_appearance": min(page_numbers),
            "last_appearance": max(page_numbers),
            "pages_where_referenced": page_numbers,
            "reference_count": len(page_numbers)
        }
        for filename, page_numbers in sorted(
            source_occurrences.items()
        )
    ]


def build_report(pages, chapters, source_files):
    chapter_counts = Counter(
        chapter["chapter_number"]
        for chapter in chapters
    )

    duplicate_chapter_numbers = {
        str(number): count
        for number, count in chapter_counts.items()
        if count > 1
    }

    pages_without_metadata = [
        page["pdf_page"]
        for page in pages
        if not page["chapters"] and not page["source_files"]
    ]

    return {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "source_pdf": str(PDF_PATH),
        "total_pages": len(pages),
        "chapter_occurrence_count": len(chapters),
        "unique_chapter_numbers": len(chapter_counts),
        "source_file_count": len(source_files),
        "duplicate_chapter_numbers": duplicate_chapter_numbers,
        "pages_without_chapter_or_source_metadata": (
            pages_without_metadata
        ),
        "chapters": chapters,
        "source_files": source_files,
        "pages": pages
    }


def save_reports(report):
    JSON_REPORT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    JSON_REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    lines = [
        "JARVIS PDF DOCUMENT INVENTORY",
        "=" * 80,
        f"Generated: {report['generated_at']}",
        f"Source PDF: {report['source_pdf']}",
        f"Total pages: {report['total_pages']}",
        f"Chapter occurrences: {report['chapter_occurrence_count']}",
        f"Unique chapter numbers: {report['unique_chapter_numbers']}",
        f"Source files identified: {report['source_file_count']}",
        "",
        "CHAPTER INVENTORY",
        "=" * 80
    ]

    for chapter in report["chapters"]:
        source_names = (
            "; ".join(chapter["source_files"])
            if chapter["source_files"]
            else "Not identified"
        )

        lines.extend([
            (
                f"Chapter {chapter['chapter_number']}: "
                f"{chapter['chapter_title']}"
            ),
            (
                f"Pages: {chapter['start_page']}-"
                f"{chapter['end_page']} "
                f"({chapter['page_count']} pages)"
            ),
            f"Source file(s): {source_names}",
            "-" * 80
        ])

    lines.extend([
        "",
        "SOURCE FILE INVENTORY",
        "=" * 80
    ])

    for source in report["source_files"]:
        lines.extend([
            f"Filename: {source['source_filename']}",
            f"First appearance: page {source['first_appearance']}",
            f"Last appearance: page {source['last_appearance']}",
            f"Referenced on pages: {source['pages_where_referenced']}",
            f"Reference count: {source['reference_count']}",
            "-" * 80
        ])

    lines.extend([
        "",
        "PAGES WITHOUT CHAPTER OR SOURCE METADATA",
        "=" * 80,
        str(report["pages_without_chapter_or_source_metadata"])
    ])

    TEXT_REPORT.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(PDF_PATH)

    print("Reading source PDF...", flush=True)

    reader = PdfReader(str(PDF_PATH))

    pages = extract_page_inventory(reader)

    print("\nBuilding chapter inventory...", flush=True)

    chapters = build_chapter_inventory(pages)

    source_files = build_source_file_inventory(pages)

    report = build_report(
        pages,
        chapters,
        source_files
    )

    save_reports(report)

    print("\n--- Inventory Results ---")
    print("Total pages:", report["total_pages"])
    print("Chapter occurrences:", len(chapters))
    print("Unique chapter numbers:", report["unique_chapter_numbers"])
    print("Source files identified:", len(source_files))
    print(
        "Pages without metadata:",
        len(report["pages_without_chapter_or_source_metadata"])
    )

    print("\nReports created:")
    print(JSON_REPORT)
    print(TEXT_REPORT)


if __name__ == "__main__":
    main()
