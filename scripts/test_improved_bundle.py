"""Test the improved MLflow pipeline using local bundled artifacts."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import yaml
from huggingface_hub import snapshot_download

from scripts.register_improved_pipeline import ScientificClaimPipeline

ROOT = Path.cwd()

REVISIONS = {
    "scientific_model": (
        "rishhh/verisci-claim-verifier-sentence-nli-refute",
        "612ed740fd24b024eef4e3e836470d0f39c0a2ee",
    ),
    "embedding_model": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    ),
    "reranker_model": (
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    ),
}

artifacts = {
    "documents": str(ROOT / "data/processed/documents.jsonl"),
    "qdrant": str(ROOT / "artifacts/index/qdrant"),
}

for config in ("verification", "retrieval", "hybrid"):
    artifacts[f"{config}_config"] = str(
        ROOT / f"configs/{config}.yaml"
    )

for key, (model_id, revision) in REVISIONS.items():
    artifacts[key] = snapshot_download(
        repo_id=model_id,
        revision=revision,
        local_files_only=True,
    )

for key, path in artifacts.items():
    if not Path(path).exists():
        raise FileNotFoundError(f"{key}: {path}")

print("All required artifacts exist.", flush=True)

pipeline = ScientificClaimPipeline()

try:
    print("Loading bundled pipeline...", flush=True)
    pipeline.load_context(SimpleNamespace(artifacts=artifacts))

    claim = (
        "Sildenafil improves erectile function in men who experience "
        "sexual dysfunction as a result of SSRI antidepressants."
    )

    print("Running bundled inference...", flush=True)
    result = pipeline.predict(
        None,
        pd.DataFrame({"claim": [claim]})
    )

    print("\n=== BUNDLED PIPELINE RESULT ===")
    print(result[[
        "verdict",
        "confidence",
        "vote_agreement",
        "confidence_type"
    ]].to_string(index=False))

    assert result.iloc[0]["verdict"] == "SUPPORT"
    assert result.iloc[0]["confidence_type"] == (
        "weighted_vote_agreement"
    )

    evidence = json.loads(result.iloc[0]["evidence_sentences"])
    assert len(evidence) > 0

    print("\nPASS: Bundled improved pipeline works.")

finally:
    pipeline.close()
