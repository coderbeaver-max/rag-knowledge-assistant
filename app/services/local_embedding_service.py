
from functools import lru_cache

from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 32
EXPECTED_DIMENSION = 384


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the local embedding model."""
    return SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )


def generate_local_embeddings(texts: list[str]) -> list[list[float]]:
    """Generate normalized embeddings for multiple texts."""
    if not texts:
        return []

    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("All texts must be non-empty strings")

    model = get_embedding_model()

    vectors = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True
    )

    if vectors.shape[1] != EXPECTED_DIMENSION:
        raise ValueError(
            f"Expected {EXPECTED_DIMENSION}-dimensional embeddings, "
            f"received {vectors.shape[1]}"
        )

    return vectors.tolist()


def generate_local_embedding(text: str) -> list[float]:
    """Generate a normalized embedding for one text."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text cannot be empty")

    vectors = generate_local_embeddings([text])

    if len(vectors) != 1:
        raise RuntimeError("Failed to generate a single embedding")

    return vectors[0]
