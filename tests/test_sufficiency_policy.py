"""Regression tests for experimental verifier sufficiency safeguards."""

import unittest

from src.agents.experimental_workflow import ExperimentalVerifier
from src.agents.sufficiency_policy import apply_sufficiency_policy


class TestSufficiencyPolicy(unittest.TestCase):

    def test_no_evidence_abstains(self):
        result = apply_sufficiency_policy("SUPPORT", [])
        self.assertTrue(result["abstained"])
        self.assertEqual(result["verdict"], "INSUFFICIENT EVIDENCE")

    def test_very_low_relevance_abstains(self):
        result = apply_sufficiency_policy(
            "CONTRADICT",
            [{"score": -7.0}, {"score": -8.0}]
        )
        self.assertEqual(result["verdict"], "INSUFFICIENT EVIDENCE")

    def test_acceptable_relevance_preserves_verdict(self):
        result = apply_sufficiency_policy(
            "CONTRADICT",
            [{"score": -5.13}, {"score": -7.0}]
        )
        self.assertEqual(result["verdict"], "CONTRADICT")
        self.assertFalse(result["abstained"])

    def test_exact_threshold_preserves_verdict(self):
        result = apply_sufficiency_policy(
            "SUPPORT",
            [{"score": -6.0}]
        )
        self.assertEqual(result["verdict"], "SUPPORT")

    def test_workflow_abstains_before_model_inference(self):
        # Avoid calling __init__: this test must not load any models.
        verifier = ExperimentalVerifier.__new__(ExperimentalVerifier)

        for evidence in (
            [],
            [{"score": -7.0, "text": "Unrelated sentence"}],
        ):
            with self.subTest(evidence=evidence):
                result = verifier.verify({
                    "claim": "Test claim",
                    "evidence": evidence,
                })
                self.assertEqual(
                    result["verdict"],
                    "INSUFFICIENT EVIDENCE"
                )
                self.assertEqual(result["confidence"], 0.0)

    def test_report_explains_confidence(self):
        verifier = ExperimentalVerifier.__new__(ExperimentalVerifier)

        result = verifier.report({
            "claim": "Test claim",
            "verdict": "SUPPORT",
            "confidence": 1.0,
            "evidence": [],
            "papers": [],
        })["report"]

        self.assertEqual(result["vote_agreement"], 1.0)
        self.assertEqual(
            result["confidence_type"],
            "weighted_vote_agreement"
        )
        self.assertIn(
            "not a calibrated probability",
            result["explanation"]
        )


if __name__ == "__main__":
    unittest.main()
