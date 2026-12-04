"""FastAPI application for scientific claim verification."""

import logging
import time

from fastapi import FastAPI, HTTPException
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


@app.post("/verify", response_model=VerifyResponse)
def verify(request: VerifyRequest):
    start = time.perf_counter()

    try:
        result = service.verify(request.claim)
    except Exception:
        # Do not expose MLflow credentials, remote URLs containing
        # secrets, filesystem paths, or internal stack traces to clients.
        logger.exception("Scientific claim verification failed")
        raise HTTPException(
            status_code=503,
            detail="Verification service is currently unavailable",
        )

    result["latency_seconds"] = round(
        time.perf_counter() - start, 3
    )
    return result
