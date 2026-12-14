from pathlib import Path
from pypdf import PdfReader

from app.services.chunking_service import chunk_document
from app.services.local_embedding_service import get_embedding_model


PDF_PATH = Path(
    "uploads/03b07802-62c7-4388-8bb3-5efd1b018ad7.pdf"
)

if not PDF_PATH.exists():
    raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

reader = PdfReader(str(PDF_PATH))

extracted_text = "\n".join(
    page.extract_text() or ""
    for page in reader.pages
)

print("Extracted characters:", len(extracted_text))

chunks = chunk_document(
    text=extracted_text,
    metadata={
        "document_id": "jarvis-handbook-local",
        "filename": "JARVIS_Complete_Engineering_Book_Indexed_2026-10-25.pdf",
        "content_type": "application/pdf"
    }
)

model = get_embedding_model()
tokenizer = model.tokenizer

token_counts = []

for chunk in chunks:
    count = len(
        tokenizer(
            chunk["content"],
            add_special_tokens=True,
            truncation=False
        )["input_ids"]
    )
    token_counts.append(count)

print("Total chunks:", len(chunks))
print("Minimum tokens:", min(token_counts))
print("Maximum tokens:", max(token_counts))
print("Average tokens:", round(sum(token_counts) / len(token_counts), 2))
print("Chunks exceeding limit:", sum(
    count > model.max_seq_length for count in token_counts
))

assert all(
    count <= model.max_seq_length
    for count in token_counts
)

print("Full handbook chunk validation passed.")