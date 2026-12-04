"""Log improved verifier evaluation results to DagsHub MLflow."""

import json
import os
import subprocess
from pathlib import Path

import mlflow
from dotenv import load_dotenv

load_dotenv()

uri = os.getenv("MLFLOW_TRACKING_URI")
user = os.getenv("DAGSHUB_USER")
token = os.getenv("DAGSHUB_TOKEN")

if not uri or not uri.startswith("https://") or not user or not token:
    raise RuntimeError("Check DagsHub MLflow credentials in .env")

os.environ["MLFLOW_TRACKING_USERNAME"] = user
os.environ["MLFLOW_TRACKING_PASSWORD"] = token

mlflow.set_tracking_uri(uri)
mlflow.set_experiment(
    os.getenv("MLFLOW_EXPERIMENT_NAME", "scientific-claim-verification")
)

datasets = {
    "tuning_131": {
        "metrics": Path("reports/experimental_agent_131_metrics.json"),
        "predictions": Path("reports/experimental_agent_131.jsonl"),
        "count": 131,
    },
    "reserved_57": {
        "metrics": Path("reports/experimental_agent_57_metrics.json"),
        "predictions": Path("reports/experimental_agent_57.jsonl"),
        "count": 57,
    },
}

commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], text=True
).strip()

with mlflow.start_run(run_name="improved-verifier-v1-evaluation") as run:
    mlflow.log_params({
        "pipeline": "hybrid-scientific-nli-weighted-voting",
        "scientific_model": "rishhh/verisci-claim-verifier-sentence-nli-refute",
        "scientific_model_revision": "612ed740fd24b024eef4e3e836470d0f39c0a2ee",
        "embedding_model_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "reranker_revision": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
        "evaluation_configuration": "before_relevance_safeguard",
        "git_commit_at_logging": commit,
    })

    mlflow.set_tags({
        "evaluation_source": "SciFact development split",
        "holdout_description": "57 reserved within development set",
        "three_class_validation": "not_established",
        "notes": "Scores predate the conservative -6 relevance safeguard",
    })

    for name, paths in datasets.items():
        metrics_path = paths["metrics"]
        predictions_path = paths["predictions"]

        for path in (metrics_path, predictions_path):
            if not path.is_file():
                raise FileNotFoundError(path)

        metrics = json.loads(
            metrics_path.read_text(encoding="utf-8")
        )

        assert metrics["evaluated_claims"] == paths["count"]

        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                mlflow.log_metric(f"{name}_{key}", float(value))

        mlflow.log_artifact(
            str(metrics_path), artifact_path=f"evaluation/{name}"
        )
        mlflow.log_artifact(
            str(predictions_path), artifact_path=f"evaluation/{name}"
        )

    mlflow.log_artifact(
        "reports/accuracy_split.json",
        artifact_path="evaluation/splits"
    )

    print("\nSUCCESS: Improved evaluation results logged.")
    print("MLflow run ID:", run.info.run_id)
    print("Tuning claims: 131")
    print("Reserved claims: 57")
