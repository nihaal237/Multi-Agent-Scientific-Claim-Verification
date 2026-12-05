"""Optional Langfuse tracing for scientific verifications."""

import logging
import os

logger = logging.getLogger(__name__)


def trace_verification(result: dict):
    """Record a completed verification without affecting inference."""

    if os.getenv("LANGFUSE_ENABLED", "false").lower() != "true":
        return

    if not (
        os.getenv("LANGFUSE_PUBLIC_KEY")
        and os.getenv("LANGFUSE_SECRET_KEY")
    ):
        logger.warning("Langfuse enabled but credentials are missing")
        return

    try:
        from langfuse import get_client

        client = get_client()

        # Request-summary observation, not an internal execution trace.
        # Avoid uploading submitted claim text or evidence.
        with client.start_as_current_observation(
            as_type="span",
            name="verisci-verification-summary",
        ) as span:
            span.update(
                input={
                    "model_name": str(result.get("model_name", "")),
                    "model_version": str(result.get("model_version", "")),
                    "claim_length": len(str(result.get("claim", ""))),
                },
                output={
                    "verdict": str(result.get("verdict", "")),
                    "vote_agreement": result.get("confidence"),
                    "latency_seconds": result.get("latency_seconds"),
                },
            )

    except Exception:
        # Observability failures must never break the scientific verifier.
        logger.exception("Langfuse tracing failed")
