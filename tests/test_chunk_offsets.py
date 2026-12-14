
from pathlib import Path

from app.services.chunking_service import chunk_document
from app.services.local_embedding_service import get_embedding_model


PDF_TEXT_PATH = Path("reports/handbook_extracted_text.txt")
MAX_TOKENS = 256

if not PDF_TEXT_PATH.exists():
    raise FileNotFoundError(f"Source text not found: {PDF_TEXT_PATH}")

text = PDF_TEXT_PATH.read_text(encoding="utf-8")

chunks = chunk_document(
    text=text,
    metadata={"filename": "handbook_test"}
)

if not chunks:
    raise ValueError("No chunks were generated.")

# 1. Token-count verification
model = get_embedding_model()
tokenizer = model.tokenizer

token_counts = [
    len(tokenizer.encode(
        chunk["content"],
        add_special_tokens=True
    ))
    for chunk in chunks
]

print("\n--- Token Verification ---")
print("Minimum tokens:", min(token_counts))
print("Maximum tokens:", max(token_counts))
print("Average tokens:", round(sum(token_counts) / len(token_counts), 2))

exceeding_chunks = [
    (index, count)
    for index, count in enumerate(token_counts)
    if count > MAX_TOKENS
]

print("Chunks exceeding 256:", len(exceeding_chunks))

assert not exceeding_chunks, (
    f"Chunks exceed token limit: {exceeding_chunks[:10]}"
)

# 2. Source-offset verification
invalid_offsets = [
    chunk for chunk in chunks
    if chunk["metadata"]["start_index"] < 0
]

print("\n--- Offset Verification ---")
print("Total chunks:", len(chunks))
print("Invalid offsets:", len(invalid_offsets))

assert not invalid_offsets, "Invalid chunk offsets detected."

# 3. Verify each chunk matches its recorded source position
for chunk in chunks:
    start = chunk["metadata"]["start_index"]
    content = chunk["content"]

    assert text[start:start + len(content)] == content, (
        f"Source mismatch in chunk {chunk['chunk_id']}"
    )

# 4. Verify starting positions are increasing
offsets = [
    chunk["metadata"]["start_index"]
    for chunk in chunks
]

assert all(
    offsets[i] < offsets[i + 1]
    for i in range(len(offsets) - 1)
), "Chunk offsets are not strictly increasing."

# 5. Display first five chunks
print("\n--- First Five Chunks ---")

for chunk in chunks[:5]:
    start = chunk["metadata"]["start_index"]
    content = chunk["content"]

    print(
        f"Chunk {chunk['chunk_id']}: "
        f"start={start}, "
        f"source_match={text[start:start + len(content)] == content}"
    )

print("\nAll chunk verification checks passed.")
