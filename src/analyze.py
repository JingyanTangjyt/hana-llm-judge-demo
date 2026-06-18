"""
analyze.py

Statistical analysis of judge performance against human ground truth.

Computes, per rubric dimension and overall:
  - Pearson correlation (linear agreement between judge and human scores)
  - Spearman correlation (rank-order agreement -- more robust to the fact
    that "is a 7 really different from an 8" is fuzzier than "is this case
    worse than that one")
  - Mean absolute error
  - Decision-level accuracy (ACCEPT/REJECT match rate)

This corresponds directly to the JD requirement: "benchmark how well an
LLM judge correlates with human decisions."

Usage:
    python src/analyze.py
    (run run_evaluation.py first to generate results/evaluation_results.json)
"""

import json
from pathlib import Path

from scipy.stats import pearsonr, spearmanr

RESULTS_PATH = Path(__file__).parent.parent / "results" / "evaluation_results.json"
ANALYSIS_PATH = Path(__file__).parent.parent / "results" / "analysis_report.json"


def load_results():
    with open(RESULTS_PATH, "r") as f:
        return json.load(f)


def compute_dimension_stats(results: list, dim_key: str) -> dict:
    judge_scores = []
    human_scores = []
    for r in results:
        comp = r["score_comparison"].get(dim_key)
        if comp and comp["judge_score"] is not None:
            judge_scores.append(comp["judge_score"])
            human_scores.append(comp["human_score"])

    n = len(judge_scores)
    if n < 2:
        return {"n": n, "note": "Not enough data points to compute correlation (need >= 2)."}

    # Guard against zero-variance input, which makes pearsonr/spearmanr
    # return NaN rather than raise -- worth surfacing explicitly rather
    # than silently reporting "nan" in the report.
    if len(set(judge_scores)) < 2 or len(set(human_scores)) < 2:
        pearson_r, pearson_p = float("nan"), float("nan")
        spearman_r, spearman_p = float("nan"), float("nan")
        note = "Zero variance in judge or human scores for this dimension -- correlation undefined."
    else:
        pearson_r, pearson_p = pearsonr(judge_scores, human_scores)
        spearman_r, spearman_p = spearmanr(judge_scores, human_scores)
        note = None

    mae = sum(abs(j - h) for j, h in zip(judge_scores, human_scores)) / n

    out = {
        "n": n,
        "pearson_r": round(pearson_r, 4) if pearson_r == pearson_r else None,  # NaN check
        "pearson_p": round(pearson_p, 4) if pearson_p == pearson_p else None,
        "spearman_r": round(spearman_r, 4) if spearman_r == spearman_r else None,
        "spearman_p": round(spearman_p, 4) if spearman_p == spearman_p else None,
        "mean_absolute_error": round(mae, 4),
    }
    if note:
        out["note"] = note
    return out


def main():
    data = load_results()
    results = data["results"]

    dimension_keys = [
        "hana_efficiency_and_resource",
        "transaction_and_concurrency_safety",
        "security_and_tenant_isolation",
        "code_maintainability_and_intent",
    ]

    print(f"Analyzing {len(results)} cases (mode: {data['mode']}, model: {data['model']})\n")

    per_dimension = {}
    for dim_key in dimension_keys:
        stats = compute_dimension_stats(results, dim_key)
        per_dimension[dim_key] = stats
        print(f"{dim_key}:")
        if "note" in stats and stats.get("n", 0) < 2:
            print(f"  {stats['note']}")
        else:
            print(f"  Pearson r = {stats['pearson_r']} (p={stats['pearson_p']})")
            print(f"  Spearman r = {stats['spearman_r']} (p={stats['spearman_p']})")
            print(f"  MAE = {stats['mean_absolute_error']}")
        print()

    n_match = sum(1 for r in results if r["decision_match"])
    decision_accuracy = n_match / len(results) if results else 0.0

    print(f"Decision-level accuracy (ACCEPT/REJECT vs. human ground truth): "
          f"{n_match}/{len(results)} ({decision_accuracy:.1%})")

    mismatches = [r for r in results if not r["decision_match"]]
    if mismatches:
        print("\nMismatched cases:")
        for r in mismatches:
            print(f"  - {r['case_id']}: judge said {r['judge_decision']}, "
                  f"human said {r['human_decision']}")

    report = {
        "mode": data["mode"],
        "model": data["model"],
        "n_cases": len(results),
        "decision_accuracy": round(decision_accuracy, 4),
        "n_decision_mismatches": len(mismatches),
        "mismatched_case_ids": [r["case_id"] for r in mismatches],
        "per_dimension_correlation": per_dimension,
    }

    ANALYSIS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(ANALYSIS_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nFull analysis report written to {ANALYSIS_PATH}")


if __name__ == "__main__":
    main()
