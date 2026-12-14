from app.services.embedding_service import generate_embedding


text = """
JARVIS is an AI assistant designed to retrieve
information from engineering documentation.
"""

vector = generate_embedding(text)

print("Vector dimensions:", len(vector))
print("First five values:", vector[:5])

magnitude = sum(value * value for value in vector) ** 0.5

print("Vector magnitude:", magnitude)