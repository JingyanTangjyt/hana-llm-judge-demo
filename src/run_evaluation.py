"""
run_evaluation.py

Main entry point. Runs the LLM-as-a-Judge pipeline over the full dataset,
compares each judge decision against human ground truth, and writes results
to results/evaluation_results.json.

Usage:
    python src/run_evaluation.py

If ANTHROPIC_API_KEY is set in the environment, this makes real Claude API
calls. Otherwise it runs in MOCK mode using pre-validated responses (see
judge.py for details on what MOCK mode means and why it's there).
"""

import json
from pathlib import Path

from judge import load_rubric, call_judge_model, get_mode

DATA_PATH = Path(__file__).parent.parent / "data" / "dataset.json"
RESULTS_PATH = Path(__file__).parent.parent / "results" / "evaluation_results.json"


def load_dataset():
    with open(DATA_PATH, "r") as f:
        return json.load(f)


def evaluate_case(case: dict, rubric: dict) -> dict:
    judge_response = call_judge_model(case, rubric)

    ground_truth = case["human_ground_truth"]
    decision_match = judge_response["decision"] == ground_truth["expected_decision"]

    score_diffs = {}
    for dim_key in ground_truth["expected_scores"]:
        judge_score = judge_response["scores"].get(dim_key)
        human_score = ground_truth["expected_scores"][dim_key]
        score_diffs[dim_key] = {
            "judge_score": judge_score,
            "human_score": human_score,
            "abs_diff": abs(judge_score - human_score) if judge_score is not None else None,
        }

    return {
        "case_id": case["case_id"],
        "title": case["title"],
        "judge_decision": judge_response["decision"],
        "human_decision": ground_truth["expected_decision"],
        "decision_match": decision_match,
        "judge_reasoning": judge_response["reasoning"],
        "human_reasoner_comment": ground_truth["reviewer_comment"],
        "score_comparison": score_diffs,
    }


def main():
    mode = get_mode()
    print(f"Running evaluation in {mode} mode...")
    if mode == "MOCK":
        print("  (No ANTHROPIC_API_KEY found in environment -- using pre-validated mock "
              "judge responses. Set ANTHROPIC_API_KEY to run with the live Claude API.)")

    rubric = load_rubric()
    dataset = load_dataset()

    results = []
    for case in dataset:
        print(f"  Evaluating {case['case_id']}...")
        result = evaluate_case(case, rubric)
        results.append(result)
        match_str = "MATCH" if result["decision_match"] else "MISMATCH"
        print(f"    -> Judge: {result['judge_decision']} | Human: {result['human_decision']} | {match_str}")

    n_match = sum(1 for r in results if r["decision_match"])
    accuracy = n_match / len(results) if results else 0.0

    output = {
        "mode": mode,
        "model": "claude-sonnet-4-6" if mode == "LIVE" else "mock (pre-validated)",
        "n_cases": len(results),
        "decision_accuracy": round(accuracy, 4),
        "results": results,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nDone. {n_match}/{len(results)} decisions matched human ground truth "
          f"({accuracy:.1%} accuracy).")
    print(f"Full results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
