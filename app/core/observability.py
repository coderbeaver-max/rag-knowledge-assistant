"""Optional LangSmith tracing configuration."""

from __future__ import annotations

import logging
import os

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


def configure_langsmith() -> bool:
    """Enable LangSmith tracing when credentials and opt-in are configured."""

    enabled = os.getenv("LANGSMITH_TRACING", "false").strip().lower() in {
        "1", "true", "yes", "on"
    }
    api_key = os.getenv("LANGSMITH_API_KEY")

    if enabled and api_key:
        # LangSmith/LangChain read these process-level settings automatically.
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault(
            "LANGCHAIN_PROJECT",
            os.getenv("LANGSMITH_PROJECT", "rag-knowledge-assistant"),
        )
        logger.info(
            "LangSmith tracing enabled for project: %s",
            os.environ["LANGCHAIN_PROJECT"],
        )
        return True

    if enabled and not api_key:
        logger.warning(
            "LANGSMITH_TRACING is enabled but LANGSMITH_API_KEY is missing; "
            "tracing will remain disabled."
        )
    else:
        logger.info("LangSmith tracing is disabled")

    return False
