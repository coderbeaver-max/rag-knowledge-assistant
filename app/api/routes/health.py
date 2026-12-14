
from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, status
from fastapi.responses import JSONResponse

from app.core.qdrant_config import get_qdrant_client
from app.services.local_qdrant_service import (
    check_local_collection
)


logger = logging.getLogger(__name__)

router = APIRouter(tags=["Health"])


@router.get("/health")
async def health_check() -> JSONResponse:
    """Check API and local Qdrant collection availability."""

    checks: dict[str, Any] = {
        "api": "healthy",
        "qdrant": "unavailable",
        "collection": "unavailable"
    }

    try:
        client = get_qdrant_client()
        client.get_collections()
        checks["qdrant"] = "healthy"

        collection_available = check_local_collection()

        checks["collection"] = (
            "healthy" if collection_available else "unavailable"
        )

    except Exception:
        logger.exception("Health check failed")

    is_healthy = all(
        value == "healthy"
        for value in checks.values()
    )

    response = {
        "status": "healthy" if is_healthy else "degraded",
        "checks": checks
    }

    return JSONResponse(
        content=response,
        status_code=(
            status.HTTP_200_OK
            if is_healthy
            else status.HTTP_503_SERVICE_UNAVAILABLE
        )
    )
