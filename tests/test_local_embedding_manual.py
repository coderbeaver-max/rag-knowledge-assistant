from app.services.local_embedding_service import (
    generate_local_embedding,
    generate_local_embeddings
)


text = "JARVIS retrieves information from engineering documentation."

vector = generate_local_embedding(text)

print("Single vector dimensions:", len(vector))

magnitude = sum(value * value for value in vector) ** 0.5
print("Single vector magnitude:", round(magnitude, 6))


texts = [
    "JARVIS is an AI assistant.",
    "Qdrant is a vector database.",
    "RAG retrieves relevant document chunks."
]

vectors = generate_local_embeddings(texts)

print("Batch input count:", len(texts))
print("Batch vector count:", len(vectors))

for index, item in enumerate(vectors):
    magnitude = sum(value * value for value in item) ** 0.5

    print(
        f"Vector {index + 1}: "
        f"dimensions={len(item)}, "
        f"magnitude={magnitude:.6f}"
    )