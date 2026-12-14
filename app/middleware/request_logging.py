
from __future__ import annotations

import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response


logger = logging.getLogger(__name__)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log incoming requests, response status, and processing duration."""

    async def dispatch(
        self,
        request: Request,
        call_next
    ) -> Response:
        request_id = str(uuid.uuid4())
        start_time = time.perf_counter()

        request.state.request_id = request_id

        logger.info(
            "Request started | id=%s | method=%s | path=%s",
            request_id,
            request.method,
            request.url.path
        )

        try:
            response = await call_next(request)

            duration_ms = (
                time.perf_counter() - start_time
            ) * 1000

            response.headers["X-Request-ID"] = request_id

            logger.info(
                "Request completed | id=%s | method=%s | path=%s "
                "| status=%s | duration_ms=%.2f",
                request_id,
                request.method,
                request.url.path,
                response.status_code,
                duration_ms
            )

            return response

        except Exception:
            duration_ms = (
                time.perf_counter() - start_time
            ) * 1000

            logger.exception(
                "Request failed | id=%s | method=%s | path=%s "
                "| duration_ms=%.2f",
                request_id,
                request.method,
                request.url.path,
                duration_ms
            )

            raise
