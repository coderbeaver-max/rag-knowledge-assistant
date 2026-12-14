
from __future__ import annotations

import logging
import os
from functools import lru_cache

from qdrant_client import QdrantClient


logger = logging.getLogger(__name__)

QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6333"
)

QDRANT_TIMEOUT = float(
    os.getenv("QDRANT_TIMEOUT", "10")
)


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Create and cache the local Qdrant client."""

    logger.info("Initializing Qdrant client: %s", QDRANT_URL)

    return QdrantClient(
        url=QDRANT_URL,
        timeout=QDRANT_TIMEOUT
    )


def close_qdrant_client() -> None:
    """Close the cached Qdrant client during application shutdown."""

    if get_qdrant_client.cache_info().currsize == 0:
        return

    client = get_qdrant_client()

    try:
        client.close()
        logger.info("Qdrant client closed")
    except Exception:
        logger.exception("Failed to close Qdrant client")
    finally:
        get_qdrant_client.cache_clear()
