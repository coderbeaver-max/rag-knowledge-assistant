from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import ask, documents, document_deletion, health
from app.core.logging_config import configure_logging
from app.core.observability import configure_langsmith
from app.core.qdrant_config import (
    get_qdrant_client,
    close_qdrant_client
)
from app.services.local_qdrant_service import create_local_collection
from app.middleware.request_logging import RequestLoggingMiddleware


configure_logging()

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown resources."""

    logger.info("Starting RAG Knowledge Assistant")
    configure_langsmith()

    try:
        client = get_qdrant_client()
        client.get_collections()
        logger.info("Qdrant connection established")

        result = create_local_collection()
        logger.info("Local Qdrant collection: %s", result)

    except Exception:
        logger.exception("Qdrant initialization failed during startup")

    yield

    logger.info("Shutting down RAG Knowledge Assistant")
    close_qdrant_client()


app = FastAPI(
    title="RAG Knowledge Assistant",
    description="Local document retrieval with Gemini-powered answers",
    version="1.0.0",
    lifespan=lifespan
)


app.add_middleware(RequestLoggingMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"]
)


app.include_router(health.router)
app.include_router(documents.router)
app.include_router(document_deletion.router)
app.include_router(ask.router)


@app.get("/")
async def root():
    return {
        "name": "RAG Knowledge Assistant",
        "status": "running",
        "docs": "/docs",
        "health": "/health"
    }
