CREATE TABLE IF NOT EXISTS verification_history (
    id UUID PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    claim TEXT NOT NULL,
    verdict TEXT NOT NULL,
    confidence DOUBLE PRECISION,
    model_version TEXT,
    latency_seconds DOUBLE PRECISION,
    result JSONB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_verification_history_created
    ON verification_history (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_verification_history_verdict
    ON verification_history (verdict);
