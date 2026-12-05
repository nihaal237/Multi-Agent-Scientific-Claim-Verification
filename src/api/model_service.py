"""MLflow-backed inference service for the scientific verifier."""

import json
import os
import threading
from pathlib import Path

import mlflow
import pandas as pd
from dotenv import load_dotenv


MODEL_NAME = os.getenv("MODEL_NAME", "ScientificClaimVerifier")
MODEL_VERSION = os.getenv("MODEL_VERSION", "4")

# load_dotenv with an explicit path works with PowerShell and python -.
load_dotenv(".env", override=False)


class ModelService:
    def __init__(self):
        self.model = None
        self.status = "unloaded"
        self._load_lock = threading.Lock()
        # The registered pyfunc changes the working directory during predict.
        # Only one prediction can run in this process at a time.
        self._predict_lock = threading.Lock()

    def load(self):
        if self.model is not None:
            return self.model

        with self._load_lock:
            if self.model is not None:
                return self.model

            self.status = "loading"

            try:
                tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
                if not tracking_uri:
                    raise RuntimeError(
                        "MLFLOW_TRACKING_URI is not configured"
                    )

                username = os.getenv("DAGSHUB_USER")
                token = os.getenv("DAGSHUB_TOKEN")

                if username and token:
                    os.environ["MLFLOW_TRACKING_USERNAME"] = username
                    os.environ["MLFLOW_TRACKING_PASSWORD"] = token

                mlflow.set_tracking_uri(tracking_uri)

                uri = f"models:/{MODEL_NAME}/{MODEL_VERSION}"

                cache_dir = os.getenv("MODEL_CACHE_DIR")

                if cache_dir:
                    cache_root = Path(cache_dir)
                    cache_root.mkdir(parents=True, exist_ok=True)

                    # This cache is dedicated to the pinned model version.
                    marker = cache_root / "model_path.txt"
                    model_path = None

                    if marker.exists():
                        candidate = Path(
                            marker.read_text(encoding="utf-8").strip()
                        )
                        if candidate.is_dir() and (
                            candidate / "MLmodel"
                        ).is_file():
                            model_path = candidate

                    if model_path is None:
                        downloaded = mlflow.artifacts.download_artifacts(
                            artifact_uri=uri,
                            dst_path=str(cache_root),
                        )
                        model_path = Path(downloaded).resolve()

                        if not (model_path / "MLmodel").is_file():
                            raise RuntimeError(
                                "Downloaded artifact has no MLmodel file"
                            )

                        marker.write_text(
                            str(model_path),
                            encoding="utf-8",
                        )

                    self.model = mlflow.pyfunc.load_model(
                        str(model_path)
                    )
                else:
                    # Original local development behavior.
                    self.model = mlflow.pyfunc.load_model(uri)
                self.status = "ready"

            except Exception:
                self.status = "error"
                raise

        return self.model

    def verify(self, claim):
        model = self.load()

        with self._predict_lock:
            prediction = model.predict(
                pd.DataFrame({"claim": [claim]})
            )

        if prediction.empty:
            raise RuntimeError("Model returned no prediction")

        record = prediction.iloc[0].to_dict()

        def decode(value):
            if isinstance(value, str):
                try:
                    return json.loads(value)
                except (ValueError, TypeError):
                    return value

            if isinstance(value, (list, dict)):
                return value

            if value is None:
                return None

            try:
                if pd.isna(value):
                    return None
            except (TypeError, ValueError):
                pass

            return value

        evidence = decode(record.get("evidence_sentences"))
        paper_ids = decode(record.get("paper_ids"))
        report = decode(record.get("report_json"))

        return {
            "claim": claim,
            "verdict": str(record["verdict"]),
            "confidence": float(record["confidence"]),
            "confidence_type": str(
                record.get(
                    "confidence_type",
                    "weighted_vote_agreement"
                )
            ),
            "evidence": evidence if evidence is not None else [],
            "paper_ids": paper_ids if paper_ids is not None else [],
            "report": report,
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
        }


service = ModelService()
