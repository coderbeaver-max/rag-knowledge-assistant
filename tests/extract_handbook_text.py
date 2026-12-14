
from pathlib import Path
from pypdf import PdfReader


PDF_PATH = Path(
    "uploads/03b07802-62c7-4388-8bb3-5efd1b018ad7.pdf"
)

OUTPUT_PATH = Path(
    "reports/handbook_extracted_text.txt"
)


def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"Original PDF not found: {PDF_PATH}"
        )

    reader = PdfReader(str(PDF_PATH))

    page_text = []

    for page_number, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        page_text.append(extracted)

    full_text = "\n".join(page_text)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_PATH.write_text(
        full_text,
        encoding="utf-8"
    )

    print("PDF extraction completed.")
    print("Pages:", len(reader.pages))
    print("Characters:", len(full_text))
    print("Output:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
