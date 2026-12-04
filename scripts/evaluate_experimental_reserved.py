"""Evaluate the improved hybrid LangGraph verifier on tuning claims."""

import json
from pathlib import Path
from statistics import mean

from sklearn.metrics import f1_score, confusion_matrix
from src.agents.experimental_workflow import ExperimentalVerifier

SPLIT_PATH = Path("reports/accuracy_split.json")
CLAIMS_PATH = Path("data/processed/claims_dev.jsonl")
OUTPUT_PATH = Path("reports/experimental_agent_57.jsonl")
METRICS_PATH = Path("reports/experimental_agent_57_metrics.json")


def load_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def evaluate():
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    tuning_ids = {str(x) for x in split["evaluation_ids"]}

    claims = load_jsonl(CLAIMS_PATH)
    claims = sorted(
        [c for c in claims if str(c["id"]) in tuning_ids],
        key=lambda c: str(c["id"])
    )

    completed = {}
    if OUTPUT_PATH.exists():
        for row in load_jsonl(OUTPUT_PATH):
            completed[str(row["id"])] = row

    remaining = [
        claim for claim in claims
        if str(claim["id"]) not in completed
    ]

    print("Total reserved claims:", len(claims))
    print("Already completed:", len(completed))
    print("Remaining:", len(remaining), flush=True)

    if remaining:
        verifier = ExperimentalVerifier()

        try:
            for index, claim in enumerate(remaining, 1):
                labels = {
                    entry["label"]
                    for entries in claim["evidence"].values()
                    for entry in entries
                }

                if len(labels) != 1:
                    continue

                gold_label = next(iter(labels))

                gold_evidence = {
                    (str(doc_id), int(sid))
                    for doc_id, entries in claim["evidence"].items()
                    for entry in entries
                    for sid in entry.get("sentences", [])
                }

                result = verifier.run(claim["claim"])

                predicted_evidence = {
                    (str(item["doc_id"]), int(item["sentence_id"]))
                    for item in result["evidence"]
                }

                true_positives = len(
                    gold_evidence & predicted_evidence
                )

                precision = (
                    true_positives / len(predicted_evidence)
                    if predicted_evidence else 0
                )

                recall = (
                    true_positives / len(gold_evidence)
                    if gold_evidence else 0
                )

                evidence_f1 = (
                    2 * precision * recall / (precision + recall)
                    if precision + recall else 0
                )

                record = {
                    "id": claim["id"],
                    "gold_label": gold_label,
                    "pred_label": result["verdict"],
                    "evidence_precision": precision,
                    "evidence_recall": recall,
                    "evidence_f1": evidence_f1,
                    "joint_correct": int(
                        result["verdict"] == gold_label
                        and true_positives > 0
                    ),
                    "latency_seconds": result["latency_seconds"],
                    "confidence": result["confidence"],
                    "retrieved_paper_ids": result["paper_ids"],
                    "selected_evidence": result["evidence"]
                }

                # Append immediately so interrupted runs can resume.
                with OUTPUT_PATH.open("a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )

                completed[str(claim["id"])] = record

                print(
                    f"{index}/{len(remaining)} | "
                    f"ID={claim['id']} | "
                    f"Gold={gold_label} | "
                    f"Pred={result['verdict']} | "
                    f"Evidence F1={evidence_f1:.3f} | "
                    f"Latency={result['latency_seconds']:.1f}s",
                    flush=True
                )

        finally:
            verifier.close()

    rows = [
        completed[str(c["id"])]
        for c in claims
        if str(c["id"]) in completed
    ]

    if len(rows) != len(claims):
        print(
            f"\nIncomplete evaluation: "
            f"{len(rows)}/{len(claims)} claims."
        )
        return

    gold = [r["gold_label"] for r in rows]
    predicted = [r["pred_label"] for r in rows]

    metrics = {
        "evaluated_claims": len(rows),
        "accuracy": mean(
            g == p for g, p in zip(gold, predicted)
        ),
        "label_macro_f1": float(
            f1_score(
                gold,
                predicted,
                labels=["SUPPORT", "CONTRADICT"],
                average="macro",
                zero_division=0
            )
        ),
        "evidence_precision": mean(
            r["evidence_precision"] for r in rows
        ),
        "evidence_recall": mean(
            r["evidence_recall"] for r in rows
        ),
        "evidence_f1": mean(
            r["evidence_f1"] for r in rows
        ),
        "joint_correctness": mean(
            r["joint_correct"] for r in rows
        ),
        "mean_latency_seconds": mean(
            r["latency_seconds"] for r in rows
        ),
        "abstentions": sum(
            p == "INSUFFICIENT EVIDENCE" for p in predicted
        )
    }

    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    print("\n========== FINAL RESULTS ==========")
    print(json.dumps(metrics, indent=2))

    print("\nCONFUSION MATRIX")
    labels = [
        "SUPPORT",
        "CONTRADICT",
        "INSUFFICIENT EVIDENCE"
    ]

    print("Rows = actual; columns = predicted")
    print("Labels:", labels)
    print(
        confusion_matrix(
            gold, predicted, labels=labels
        )
    )

    print("\nSaved predictions:", OUTPUT_PATH)
    print("Saved metrics:", METRICS_PATH)


if __name__ == "__main__":
    evaluate()
