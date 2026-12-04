"""Test actual MLflow serialization of the improved verifier."""

import json
import shutil
import tempfile
from pathlib import Path

import mlflow.pyfunc
import pandas as pd
from huggingface_hub import snapshot_download

from scripts.register_improved_pipeline import ScientificClaimPipeline

ROOT = Path.cwd().resolve()

MODELS = {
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

ALLOWED = {
    "config.json",
    "config_sentence_transformers.json",
    "modules.json",
    "sentence_bert_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.txt",
    "merges.txt",
    "spm.model",
    "sentencepiece.bpe.model",
    "model.safetensors",
    "1_Pooling/config.json",
    "0_Transformer/config.json",
}

def main():
    with tempfile.TemporaryDirectory(
        prefix="scifact_mlflow_serialization_"
    ) as temp:
        root = Path(temp)
        artifacts = {
            "documents": str(ROOT / "data/processed/documents.jsonl"),
            "qdrant": str(ROOT / "artifacts/index/qdrant"),
        }

        for name in ("verification", "retrieval", "hybrid"):
            artifacts[f"{name}_config"] = str(
                ROOT / f"configs/{name}.yaml"
            )

        print("Preparing pinned model bundles...", flush=True)

        for key, (repo_id, revision) in MODELS.items():
            snapshot = Path(snapshot_download(
                repo_id=repo_id,
                revision=revision,
                local_files_only=True,
            ))

            target = root / "staging" / "models" / key
            target.mkdir(parents=True)

            for source in snapshot.rglob("*"):
                if not source.is_file():
                    continue

                relative = source.relative_to(snapshot)

                if relative.as_posix() not in ALLOWED:
                    continue

                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination, follow_symlinks=True)

            assert (target / "config.json").exists()
            assert (target / "model.safetensors").exists()

            artifacts[key] = str(target)
            print("Prepared:", key, flush=True)

        # Match the production registration code layout.
        code_root = root / "staging" / "code"
        shutil.copytree(
            ROOT / "src",
            code_root / "src",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

        model_path = root / "serialized_model"

        print("\nSaving model with MLflow...", flush=True)

        mlflow.pyfunc.save_model(
            path=str(model_path),
            python_model=ScientificClaimPipeline(),
            artifacts=artifacts,
            code_paths=[str(code_root / "src")],
            pip_requirements=[
                "mlflow==3.18.0",
                "pandas>=2,<3",
                "PyYAML>=6,<7",
                "torch>=2.2,<3",
                "transformers==4.57.6",
                "huggingface-hub==0.36.0",
                "sentence-transformers>=3,<6",
                "rank-bm25==0.2.2",
                "qdrant-client>=1.12,<2",
                "langgraph>=0.2,<2",
                "numpy>=1.26,<3",
                "sentencepiece>=0.2,<1",
            ],
        )

        print("Saved successfully.", flush=True)
        print("Reloading serialized model...", flush=True)

        model = mlflow.pyfunc.load_model(str(model_path))

        claim = (
            "Sildenafil improves erectile function in men who "
            "experience sexual dysfunction as a result of "
            "SSRI antidepressants."
        )

        result = model.predict(
            pd.DataFrame({"claim": [claim]})
        )

        print("\n=== SERIALIZED MODEL TEST ===")
        print(
            result[
                ["verdict", "confidence", "confidence_type"]
            ].to_string(index=False)
        )

        assert result.iloc[0]["verdict"] == "SUPPORT"
        assert result.iloc[0]["confidence_type"] == (
            "weighted_vote_agreement"
        )

        evidence = json.loads(
            result.iloc[0]["evidence_sentences"]
        )
        assert evidence

        print("\nPASS: MLflow save, reload and inference succeeded.")

        # Close the temporary Qdrant database before cleanup.
        underlying = model.unwrap_python_model()
        underlying.close()

if __name__ == "__main__":
    main()
