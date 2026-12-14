
from pathlib import Path

from pypdf import PdfReader
from qdrant_client import models

from app.services.chunking_service import chunk_document
from app.services.local_qdrant_service import (
    COLLECTION_NAME,
    store_local_chunks
)
from app.core.qdrant_config import get_qdrant_client


PDF_PATH = Path(
    "uploads/03b07802-62c7-4388-8bb3-5efd1b018ad7.pdf"
)

DOCUMENT_ID = "03b07802-62c7-4388-8bb3-5efd1b018ad7"

FILENAME = "JARVIS_Complete_Engineering_Book_Indexed_2026-10-25.pdf"


def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    print("Reading PDF...")

    reader = PdfReader(str(PDF_PATH))

    extracted_text = "\n".join(
        page.extract_text() or ""
        for page in reader.pages
    )

    if not extracted_text.strip():
        raise ValueError("No extractable text found in PDF")

    print("Extracted characters:", len(extracted_text))

    metadata = {
        "document_id": DOCUMENT_ID,
        "filename": FILENAME,
        "content_type": "application/pdf"
    }

    print("Creating token-aware chunks...")

    chunks = chunk_document(extracted_text, metadata)

    print("Total chunks generated:", len(chunks))

    if not chunks:
        raise ValueError("No chunks generated")

    print("Generating local embeddings and storing in Qdrant...")

    stored_count = store_local_chunks(chunks)

    print("Chunks submitted:", len(chunks))
    print("Chunks stored/upserted:", stored_count)

    client = get_qdrant_client()

    result = client.count(
        collection_name=COLLECTION_NAME,
        count_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=DOCUMENT_ID)
                )
            ]
        ),
        exact=True
    )

    print("Chunks found in Qdrant:", result.count)

    if result.count != len(chunks):
        raise RuntimeError(
            f"Expected {len(chunks)} chunks, found {result.count}"
        )

    print("Full handbook local ingestion verified.")


if __name__ == "__main__":
    main()
