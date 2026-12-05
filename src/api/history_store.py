from pathlib import Path
import os
from uuid import UUID, uuid4

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb


def _connection():
    host = os.getenv("DATABASE_HOST")
    if not host:
        raise RuntimeError("DATABASE_HOST is not configured")

    return psycopg.connect(
        host=host,
        port=int(os.getenv("DATABASE_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "verisci"),
        user=os.getenv("POSTGRES_USER", "verisci"),
        password=os.environ["POSTGRES_PASSWORD"],
        connect_timeout=3,
        row_factory=dict_row,
    )


def save_verification(result: dict) -> str:
    record_id = uuid4()

    with _connection() as conn:
        conn.execute(
            """
            INSERT INTO verification_history (
                id, claim, verdict, confidence,
                model_version, latency_seconds, result
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (
                record_id,
                result["claim"],
                result["verdict"],
                result.get("confidence"),
                str(result.get("model_version", "")),
                result.get("latency_seconds"),
                Jsonb(result),
            ),
        )

    return str(record_id)


def list_verifications(limit: int = 20, offset: int = 0) -> list:
    with _connection() as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, claim, verdict,
                   confidence, model_version, latency_seconds
            FROM verification_history
            ORDER BY created_at DESC, id DESC
            LIMIT %s OFFSET %s
            """,
            (limit, offset),
        ).fetchall()

    return [{**row, "id": str(row["id"])} for row in rows]


def get_verification(record_id: UUID) -> dict | None:
    with _connection() as conn:
        row = conn.execute(
            """
            SELECT id, created_at, claim, verdict,
                   confidence, model_version, latency_seconds, result
            FROM verification_history
            WHERE id = %s
            """,
            (record_id,),
        ).fetchone()

    if row is None:
        return None

    return {**row, "id": str(row["id"])}
