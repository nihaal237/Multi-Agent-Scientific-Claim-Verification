"""FastAPI application for scientific claim verification."""

import logging
import os
import time
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request, Query
from fastapi.responses import Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from src.api import history_store
from src.api.tracing import trace_verification
from src.api.metrics import (
    HTTP_REQUESTS, HTTP_LATENCY,
    VERIFICATIONS, VERIFICATION_FAILURES,
)
from pydantic import BaseModel, Field, field_validator

from src.api.model_service import (
    MODEL_NAME,
    MODEL_VERSION,
    service,
)


logger = logging.getLogger(__name__)

app = FastAPI(
    title="Scientific Claim Verification API",
    description="Multi-agent scientific claim verification using MLflow",
    version="2.0.0",
)


@app.middleware("http")
async def collect_request_metrics(request: Request, call_next):
    start = time.perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        if request.url.path != "/metrics":
            route = request.scope.get("route")
            route_name = getattr(route, "path", "unmatched")
            method = request.method

            HTTP_REQUESTS.labels(
                method, route_name, str(status_code)
            ).inc()

            HTTP_LATENCY.labels(
                method, route_name
            ).observe(time.perf_counter() - start)


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


class VerifyRequest(BaseModel):
    claim: str = Field(min_length=5, max_length=2000)

    @field_validator("claim")
    @classmethod
    def validate_claim(cls, value):
        value = value.strip()
        if len(value) < 5:
            raise ValueError("Claim must contain at least 5 characters")
        return value


class VerifyResponse(BaseModel):
    claim: str
    verdict: str
    confidence: float
    confidence_type: str
    evidence: list | dict | str
    paper_ids: list | dict | str
    report: dict | list | str | None = None
    model_name: str
    model_version: str
    latency_seconds: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if service.status != "ready":
        raise HTTPException(
            status_code=503,
            detail={"status": service.status},
        )

    return {"status": "ready"}


@app.get("/model-info")
def model_info():
    return {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "model_uri": f"models:/{MODEL_NAME}/{MODEL_VERSION}",
        "load_status": service.status,
    }




def _require_history_enabled():
    # Local demonstration only until user authentication is implemented.
    if os.getenv("HISTORY_READ_ENABLED", "false").lower() != "true":
        raise HTTPException(status_code=404, detail="Not found")


@app.get("/history")
def verification_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    _require_history_enabled()
    try:
        return history_store.list_verifications(limit=limit, offset=offset)
    except Exception:
        logger.exception("Unable to retrieve verification history")
        raise HTTPException(
            status_code=503,
            detail="Verification history is currently unavailable",
        )


@app.get("/history/{record_id}")
def verification_history_detail(record_id: UUID):
    _require_history_enabled()
    try:
        record = history_store.get_verification(record_id)
    except Exception:
        logger.exception("Unable to retrieve verification record")
        raise HTTPException(
            status_code=503,
            detail="Verification history is currently unavailable",
        )

    if record is None:
        raise HTTPException(status_code=404, detail="Record not found")

    return record


@app.post("/verify", response_model=VerifyResponse)
def verify(request: VerifyRequest):
    start = time.perf_counter()

    try:
        result = service.verify(request.claim)
    except Exception:
        VERIFICATION_FAILURES.inc()
        # Do not expose MLflow credentials, remote URLs containing
        # secrets, filesystem paths, or internal stack traces to clients.
        logger.exception("Scientific claim verification failed")
        raise HTTPException(
            status_code=503,
            detail="Verification service is currently unavailable",
        )

    VERIFICATIONS.labels(
        verdict=str(result["verdict"])
    ).inc()

    result["latency_seconds"] = round(
        time.perf_counter() - start, 3
    )

    # Validate and normalize data before storing it as JSONB.
    response = VerifyResponse.model_validate(result)
    payload = response.model_dump(mode="json")

    # Database availability must not affect the scientific verdict.
    if os.getenv("DATABASE_HOST"):
        try:
            history_store.save_verification(payload)
        except Exception:
            logger.exception("Could not save verification history")

    trace_verification(payload)

    return response
