
from pathlib import Path
from pypdf import PdfReader


def find_keyword_context(
    text: str,
    keyword: str,
    context_chars: int = 250
) -> list[str]:

    snippets = []

    searchable_text = text.lower()
    searchable_keyword = keyword.lower()

    search_from = 0
    last_snippet_end = -1

    while True:
        match_start = searchable_text.find(
            searchable_keyword,
            search_from
        )

        if match_start == -1:
            break

        match_end = match_start + len(searchable_keyword)

        snippet_start = max(0, match_start - context_chars)
        snippet_end = min(
            len(text),
            match_end + context_chars
        )

        # Avoid duplicate snippets when matches overlap.
        if snippet_start > last_snippet_end:
            snippet = text[snippet_start:snippet_end]

            if snippet_start > 0:
                snippet = "..." + snippet

            if snippet_end < len(text):
                snippet += "..."

            snippets.append(snippet)
            last_snippet_end = snippet_end

        search_from = match_end

    return snippets


def pdf_search_content(
    pdf_path: str,
    keywords: list[str],
    output_path: str,
    context_chars: int = 250
) -> None:

    pdf_file = Path(pdf_path)

    if not pdf_file.is_file():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_file.resolve()}"
        )

    reader = PdfReader(str(pdf_file))
    report = []

    report.append("SOURCE COVERAGE REPORT")
    report.append(f"PDF: {pdf_file.name}")
    report.append(f"Pages scanned: {len(reader.pages)}")
    report.append(f"Context window: {context_chars} characters")
    report.append("")

    for keyword in keywords:

        if not keyword.strip():
            continue

        found_pages = 0
        total_matches = 0

        report.append("=" * 80)
        report.append(f"SEARCH TERM: {keyword}")
        report.append("=" * 80)

        for page_number, page in enumerate(
            reader.pages,
            start=1
        ):

            text = page.extract_text() or ""

            snippets = find_keyword_context(
                text=text,
                keyword=keyword,
                context_chars=context_chars
            )

            if not snippets:
                continue

            found_pages += 1
            total_matches += len(snippets)

            for snippet_number, snippet in enumerate(
                snippets,
                start=1
            ):

                report.append(
                    f"\nPage {page_number} | Match {snippet_number}"
                )
                report.append("-" * 60)
                report.append(snippet)

        if found_pages == 0:
            report.append("No matches found.")

        report.append(
            f"\nSummary: {total_matches} matches "
            f"across {found_pages} pages."
        )
        report.append("")

    output_file = Path(output_path)
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print(
        f"Search completed. Report saved to: "
        f"{output_file.resolve()}"
    )


if __name__ == "__main__":

    PDF_PATH = (
        "uploads/"
        "03b07802-62c7-4388-8bb3-5efd1b018ad7.pdf"
    )

    OUTPUT_PATH = "reports/source_coverage_report.txt"

    KEYWORDS = [
        "migration",
        "Flyway",
        "Alembic",
        "exception",
        "HTTPException",
        "error handler",
        "JWT",
        "authentication",
        "authorization",
        "GitHub Actions",
        "deployment",
        "Railway"
    ]

    pdf_search_content(
        pdf_path=PDF_PATH,
        keywords=KEYWORDS,
        output_path=OUTPUT_PATH,
        context_chars=250
    )
