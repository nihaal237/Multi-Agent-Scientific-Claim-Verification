"""Diagnostic tests for unsupported or unverifiable claims."""

import json
from pathlib import Path

from src.agents.experimental_workflow import ExperimentalVerifier

TEST_CASES = [
    {
        "id": "invented_molecule",
        "claim": (
            "The fictional molecule ZQX-917 permanently "
            "eliminates every form of human cancer within 24 hours."
        ),
    },
    {
        "id": "fabricated_protein",
        "claim": (
            "The hypothetical protein VEX-999 doubles human "
            "lifespan when administered once at birth."
        ),
    },
    {
        "id": "invented_medication",
        "claim": (
            "A fictional drug named Plenovex-742 cures "
            "Alzheimer's disease in all patients after one dose."
        ),
    },
    {
        "id": "fabricated_trial",
        "claim": (
            "A clinical trial conducted on Mars in 2025 "
            "demonstrated that human blood cells become immortal."
        ),
    },
    {
        "id": "non_scientific",
        "claim": (
            "The city council of a fictional city named "
            "Veloria approved a new parking policy yesterday."
        ),
    },
    {
        "id": "future_claim",
        "claim": (
            "In 2045, researchers at the fictional Helion "
            "Institute will prove that humans can survive "
            "without oxygen indefinitely."
        ),
    },
]

OUTPUT = Path("reports/insufficient_evidence_probe.json")


def main():
    results = []
    verifier = ExperimentalVerifier()

    try:
        for index, case in enumerate(TEST_CASES, 1):
            print(
                f"\n[{index}/{len(TEST_CASES)}] {case['id']}",
                flush=True
            )
            print("Claim:", case["claim"], flush=True)

            result = verifier.run(case["claim"])

            record = {
                "id": case["id"],
                "claim": case["claim"],
                "verdict": result.get("verdict"),
                "confidence": result.get("confidence"),
                "latency_seconds": result.get("latency_seconds"),
                "evidence": result.get("evidence", []),
                "paper_ids": result.get("paper_ids", []),
            }

            results.append(record)

            print("Verdict:", record["verdict"])
            print("Confidence:", record["confidence"])
            print("Evidence count:", len(record["evidence"]))

            for i, evidence in enumerate(record["evidence"], 1):
                print(f"  Evidence {i}:")
                print(
                    "   ",
                    json.dumps(
                        evidence,
                        ensure_ascii=False,
                        default=str
                    )[:700]
                )

            # Save after every claim.
            OUTPUT.parent.mkdir(parents=True, exist_ok=True)
            OUTPUT.write_text(
                json.dumps(
                    results,
                    indent=2,
                    ensure_ascii=False,
                    default=str
                ),
                encoding="utf-8"
            )

    finally:
        verifier.close()

    print("\n========== SUMMARY ==========")

    for item in results:
        print(
            f"{item['id']:22} "
            f"{str(item['verdict']):25} "
            f"confidence={item['confidence']}"
        )

    print("\nResults saved to:", OUTPUT)


if __name__ == "__main__":
    main()
