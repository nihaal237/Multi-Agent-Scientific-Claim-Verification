"""Prometheus metrics for VeriSci API."""

from prometheus_client import Counter, Gauge, Histogram

from src.api.model_service import service


HTTP_REQUESTS = Counter(
    "verisci_http_requests_total",
    "Total HTTP requests handled by the VeriSci API",
    ["method", "route", "status_code"],
)

HTTP_LATENCY = Histogram(
    "verisci_http_request_duration_seconds",
    "HTTP request duration, including model loading",
    ["method", "route"],
    buckets=(
        0.01, 0.05, 0.1, 0.25, 0.5, 1,
        2, 5, 10, 20, 40, 60, 120, 300, 600, 900
    ),
)

VERIFICATIONS = Counter(
    "verisci_verifications_total",
    "Completed scientific claim verifications",
    ["verdict"],
)

VERIFICATION_FAILURES = Counter(
    "verisci_verification_failures_total",
    "Failed scientific claim verification attempts",
)

MODEL_READY = Gauge(
    "verisci_model_ready",
    "Whether the scientific verifier is loaded and ready",
)

MODEL_READY.set_function(
    lambda: 1 if service.status == "ready" else 0
)
