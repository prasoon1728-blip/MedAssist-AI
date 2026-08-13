"""MedAssist AI — FastAPI application entry point."""
from __future__ import annotations

import logging
import time
import uuid

from fastapi import FastAPI, Request, Response

from .api.routes import router
from .logging_config import setup_logging

setup_logging()
logger = logging.getLogger("medassist.http")

app = FastAPI(
    title="MedAssist AI",
    version="1.0.0",
    description=(
        "A grounded medical-document Q&A assistant. Upload a medical PDF, "
        "then ask questions answered from its content with page-level source attribution."
    ),
)


@app.middleware("http")
async def request_latency_middleware(request: Request, call_next) -> Response:
    request_id = uuid.uuid4().hex[:8]
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        "request completed",
        extra={
            "request_id": request_id,
            "endpoint": f"{request.method} {request.url.path}",
            "latency_ms": latency_ms,
        },
    )
    response.headers["X-Request-ID"] = request_id
    return response


app.include_router(router)
