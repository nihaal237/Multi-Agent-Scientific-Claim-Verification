"""Experimental scientific claim verification workflow."""

from collections import Counter
from pathlib import Path
import time

import torch
import yaml
from langgraph.graph import StateGraph, END
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.agents.sufficiency_policy import apply_sufficiency_policy
from src.agents.workflow import State, Verifier
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.hybrid import HybridRetriever


MODEL_NAME = "rishhh/verisci-claim-verifier-sentence-nli-refute"


class ExperimentalVerifier(Verifier):
    def __init__(self):
        # Do not call super().__init__(), which loads the original NLI model.
        self.mode = "agent"
        self.cfg = yaml.safe_load(
            Path("configs/verification.yaml").read_text(encoding="utf-8")
        )

        self.bm25 = BM25Retriever()
        self.documents = {
            str(doc["doc_id"]): doc
            for doc in self.bm25.documents
        }

        self.hybrid = HybridRetriever()

        model_source = self.cfg.get("scientific_model_path", MODEL_NAME)

        self.tokenizer = AutoTokenizer.from_pretrained(model_source)
        self.scientific_model = (
            AutoModelForSequenceClassification.from_pretrained(model_source)
        )
        self.scientific_model.eval()

        self.label_ids = {
            label: int(index)
            for index, label in self.scientific_model.config.id2label.items()
        }

        graph = StateGraph(State)

        graph.add_node("analyze", self.analyze)
        graph.add_node("retrieve", self.retrieve)
        graph.add_node("select", self.select)
        graph.add_node("verify", self.verify)
        graph.add_node("report", self.report)

        graph.set_entry_point("analyze")
        graph.add_edge("analyze", "retrieve")
        graph.add_edge("retrieve", "select")
        graph.add_edge("select", "verify")
        graph.add_edge("verify", "report")
        graph.add_edge("report", END)

        self.graph = graph.compile()

    def retrieve(self, state):
        papers = self.hybrid.search(state["claim"])
        return {"papers": papers, "retries": 0}

    def select(self, state):
        candidates = []

        for paper in state["papers"]:
            doc = self.documents.get(str(paper["doc_id"]))

            if doc is None:
                continue

            for sid, sentence in enumerate(doc["sentences"]):
                candidates.append({
                    "doc_id": str(doc["doc_id"]),
                    "sentence_id": sid,
                    "title": doc["title"],
                    "text": sentence,
                })

        if not candidates:
            return {"evidence": []}

        scores = self.hybrid.reranker.predict(
            [(state["claim"], c["text"]) for c in candidates],
            batch_size=16,
        )

        ranked = sorted(
            zip(candidates, scores),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )

        selected = []
        per_paper = Counter()

        for candidate, score in ranked:
            doc_id = candidate["doc_id"]

            if per_paper[doc_id] >= int(self.cfg["max_sentences_per_paper"]):
                continue

            candidate = dict(candidate)
            candidate["score"] = float(score)

            selected.append(candidate)
            per_paper[doc_id] += 1

            if len(selected) >= int(self.cfg["max_evidence"]):
                break

        return {"evidence": selected}

    def verify(self, state):
        evidence = state["evidence"]

        sufficiency = apply_sufficiency_policy(
            verdict="SUPPORT",
            evidence=evidence,
        )

        if sufficiency["abstained"]:
            return {
                "verdict": "INSUFFICIENT EVIDENCE",
                "confidence": 0.0,
            }

        inputs = self.tokenizer(
            [state["claim"]] * len(evidence),
            [item["text"] for item in evidence],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )

        with torch.inference_mode():
            probabilities = torch.softmax(
                self.scientific_model(**inputs).logits,
                dim=-1,
            )

        support_votes = 0.0
        refute_votes = 0.0

        for rank, probs in enumerate(probabilities):
            weight = 1.0 / (rank + 1)

            support = float(probs[self.label_ids["SUPPORTS"]])
            refute = float(probs[self.label_ids["REFUTES"]])
            neutral = float(probs[self.label_ids["NOT_ENOUGH_INFO"]])

            if support >= refute and support >= neutral:
                support_votes += weight
            elif refute > support and refute >= neutral:
                refute_votes += weight

        if support_votes == 0 and refute_votes == 0:
            verdict = "INSUFFICIENT EVIDENCE"
            confidence = 0.0
        else:
            verdict = (
                "SUPPORT"
                if support_votes >= refute_votes
                else "CONTRADICT"
            )

            confidence = (
                max(support_votes, refute_votes)
                / (support_votes + refute_votes)
            )

        return {
            "verdict": verdict,
            "confidence": confidence,
        }

    def report(self, state):
        return {
            "report": {
                "claim": state["claim"],
                "verdict": state["verdict"],
                "confidence": state["confidence"],
                "vote_agreement": state["confidence"],
                "confidence_type": "weighted_vote_agreement",
                "evidence": state["evidence"],
                "paper_ids": [
                    str(paper["doc_id"])
                    for paper in state["papers"]
                ],
                "retry_count": 0,
                "explanation": (
                    "Verdict is based on rank-weighted scientific "
                    "evidence predictions, not scientific consensus. "
                    "Confidence is weighted vote agreement, not a "
                    "calibrated probability of correctness."
                ),
            }
        }
