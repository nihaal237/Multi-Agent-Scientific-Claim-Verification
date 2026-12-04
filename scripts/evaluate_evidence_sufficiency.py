"""Evaluate relevance and NLI signals for evidence sufficiency."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import torch
from sentence_transformers import CrossEncoder
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

INPUT = Path("reports/evidence_sufficiency_pairs.jsonl")
OUTPUT = Path("reports/evidence_sufficiency_scored.jsonl")
SUMMARY = Path("reports/evidence_sufficiency_summary.json")

RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
VERIFIER = "rishhh/verisci-claim-verifier-sentence-nli-refute"

BATCH_SIZE = 16


def load_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def describe(values):
    if not values:
        return {}
    values = sorted(values)
    return {
        "count": len(values),
        "mean": round(mean(values), 4),
        "median": round(median(values), 4),
        "min": round(values[0], 4),
        "max": round(values[-1], 4),
    }


def main():
    rows = load_jsonl(INPUT)
    print("Loaded pairs:", len(rows), flush=True)

    print("Loading sentence relevance model...", flush=True)
    reranker = CrossEncoder(RERANKER)

    print("Loading scientific verifier...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(VERIFIER)
    model = AutoModelForSequenceClassification.from_pretrained(VERIFIER)
    model.eval()

    labels = {
        int(i): str(label)
        for i, label in model.config.id2label.items()
    }
    print("Verifier labels:", labels, flush=True)

    # Compute relevance for every pair, including synthetic negatives.
    pairs = [(r["claim"], r["evidence"]) for r in rows]
    relevance = reranker.predict(
        pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=True
    )

    probabilities = []

    with torch.inference_mode():
        for start in range(0, len(rows), BATCH_SIZE):
            batch = rows[start:start + BATCH_SIZE]

            inputs = tokenizer(
                [r["claim"] for r in batch],
                [r["evidence"] for r in batch],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            )

            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            probabilities.extend(probs.cpu().tolist())

            print(
                f"NLI scored {min(start+BATCH_SIZE,len(rows))}"
                f"/{len(rows)}",
                flush=True
            )

    scored = []

    for row, score, probs in zip(
        rows, relevance, probabilities
    ):
        probability_map = {
            labels[i]: float(p)
            for i, p in enumerate(probs)
        }

        scored.append({
            **row,
            "relevance_score": float(score),
            "nli_probabilities": probability_map,
            "nli_prediction": labels[
                max(range(len(probs)), key=lambda i: probs[i])
            ],
        })

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", encoding="utf-8") as f:
        for item in scored:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    grouped = defaultdict(list)

    for item in scored:
        grouped[item["group"]].append(item)

    summary = {}

    for group, items in grouped.items():
        relevance_values = [
            r["relevance_score"] for r in items
        ]

        nei_values = [
            r["nli_probabilities"]["NOT_ENOUGH_INFO"]
            for r in items
        ]

        neutral_count = sum(
            r["nli_prediction"] == "NOT_ENOUGH_INFO"
            for r in items
        )

        summary[group] = {
            "examples": len(items),
            "relevance": describe(relevance_values),
            "neutral_probability": describe(nei_values),
            "neutral_argmax_rate": neutral_count / len(items)
        }

    SUMMARY.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n========== RESULTS ==========")
    print(json.dumps(summary, indent=2))

    print("\nSaved scored pairs:", OUTPUT)
    print("Saved summary:", SUMMARY)


if __name__ == "__main__":
    main()
