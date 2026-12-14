from app.services.local_embedding_service import get_embedding_model

model = get_embedding_model()
tokenizer = model.tokenizer

sample_chunks = [
    "JARVIS is an AI assistant designed for engineering documentation.",
    "RAG combines document retrieval with language model generation."
]

for index, text in enumerate(sample_chunks):
    tokens = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False
    )["input_ids"]

    print(
        f"Chunk {index + 1}: "
        f"{len(tokens)} tokens, "
        f"within limit: {len(tokens) <= model.max_seq_length}"
    )