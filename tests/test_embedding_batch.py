from app.services.embedding_service import generate_embeddings


texts = [
    "JARVIS is an AI assistant.",
    "RAG retrieves relevant information from documents.",
    "Qdrant stores and searches vector embeddings."
]

vectors = generate_embeddings(texts)

print("Input texts:", len(texts))
print("Generated vectors:", len(vectors))

for index, vector in enumerate(vectors):
    magnitude = sum(value * value for value in vector) ** 0.5

    print(
        f"Vector {index + 1}: "
        f"dimensions={len(vector)}, "
        f"magnitude={magnitude:.6f}"
    )