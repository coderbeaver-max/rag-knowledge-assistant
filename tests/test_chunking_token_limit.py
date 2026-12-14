from app.services.chunking_service import chunk_document
from app.services.local_embedding_service import get_embedding_model


model = get_embedding_model()
tokenizer = model.tokenizer

sample_text = """
JARVIS is an AI assistant for engineering documentation.
""" * 200

chunks = chunk_document(
    text=sample_text,
    metadata={
        "document_id": "test-document",
        "filename": "test.txt",
        "content_type": "text/plain"
    }
)

print("Total chunks:", len(chunks))

for chunk in chunks:

    token_count = len(
        tokenizer(
            chunk["content"],
            add_special_tokens=True,
            truncation=False
        )["input_ids"]
    )

    print(
        f"Chunk {chunk['chunk_id']}: "
        f"{token_count} tokens, "
        f"within limit: {token_count <= model.max_seq_length}"
    )

    assert token_count <= model.max_seq_length

print("All chunks passed token-limit validation.")