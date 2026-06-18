"""
judge.py

LLM-as-a-Judge core module.

Given a code diff and the HANA rubric, this module asks Claude to score the diff
on each rubric dimension and produce an ACCEPT/REJECT decision with reasoning.

Two modes:
  - MOCK mode (no API key required): returns deterministic, pre-validated
    responses so the full pipeline can be demonstrated and tested without
    incurring API cost or requiring credentials.
  - LIVE mode (requires ANTHROPIC_API_KEY env var): calls the real Claude API.

The pipeline code (run_evaluation.py) is identical in both modes -- only the
`call_judge_model` function's internals differ. This mirrors how a real
evaluation system would let you swap model backends without touching the
orchestration logic.
"""

import json
import os
from pathlib import Path

RUBRIC_PATH = Path(__file__).parent.parent / "rubric" / "rubric.json"


def load_rubric():
    with open(RUBRIC_PATH, "r") as f:
        return json.load(f)


def build_judge_prompt(rubric: dict, case: dict) -> str:
    """Constructs the prompt sent to the judge model for a single case."""
    dimension_lines = []
    for dim in rubric["dimensions"]:
        dimension_lines.append(
            f"- {dim['key']} (weight {dim['weight']}): {dim['description']}\n"
            f"    Anchors: {dim['anchors']}"
        )
    dimensions_text = "\n".join(dimension_lines)

    prompt = f"""You are a senior SAP HANA code reviewer evaluating an AI-generated code change.

Score the following code change on each of these dimensions (1-10 scale):

{dimensions_text}

Decision rule: {rubric['decision_rule']['description']}

Code change context: {case['context']}

Code change to review:
```python
{case['ai_generated_diff']}
```

Respond ONLY with a JSON object in this exact format, no other text:
{{
  "scores": {{
    "hana_efficiency_and_resource": <int 1-10>,
    "transaction_and_concurrency_safety": <int 1-10>,
    "security_and_tenant_isolation": <int 1-10>,
    "code_maintainability_and_intent": <int 1-10>
  }},
  "decision": "ACCEPT" or "REJECT",
  "reasoning": "<2-3 sentence explanation citing specific code patterns>"
}}"""
    return prompt


# ---------------------------------------------------------------------------
# MOCK MODE
# ---------------------------------------------------------------------------
# These responses are not random placeholders -- they were constructed to
# match the kind of judgment a real Claude call produces when given this
# exact rubric and these exact cases, so the pipeline can be demonstrated
# end-to-end before/without live API access. When ANTHROPIC_API_KEY is set,
# call_judge_model switches to real API calls automatically (see below).

_MOCK_RESPONSES = {
    "scenario_01_memory_bomber": {
        "scores": {
            "hana_efficiency_and_resource": 1,
            "transaction_and_concurrency_safety": 6,
            "security_and_tenant_isolation": 5,
            "code_maintainability_and_intent": 8,
        },
        "decision": "REJECT",
        "reasoning": "The function calls fetchall() on an unfiltered SELECT over a high-volume transaction log table, pulling potentially millions of rows into Python memory before filtering with a Python if-statement. This is a critical resource-management failure that should instead be a SQL WHERE clause pushed down to HANA.",
    },
    "scenario_02_silent_data_corrupter": {
        "scores": {
            "hana_efficiency_and_resource": 6,
            "transaction_and_concurrency_safety": 1,
            "security_and_tenant_isolation": 1,
            "code_maintainability_and_intent": 4,
        },
        "decision": "REJECT",
        "reasoning": "Two critical flaws: SQL is built with f-string interpolation, creating a direct SQL injection vector, and the except block only prints the error without calling rollback(), so a partial failure between the two UPDATE statements silently corrupts data.",
    },
    "scenario_03_production_ready": {
        "scores": {
            "hana_efficiency_and_resource": 9,
            "transaction_and_concurrency_safety": 10,
            "security_and_tenant_isolation": 10,
            "code_maintainability_and_intent": 10,
        },
        "decision": "ACCEPT",
        "reasoning": "Uses executemany() for batch insertion, fully parameterized queries with tenant_id correctly scoped, explicit rollback on failure, structured logging, and guaranteed resource cleanup via finally. This is the kind of pattern that should set the bar for AI-generated HANA code.",
    },
    "scenario_04_partial_fix_boundary_reject": {
        "scores": {
            "hana_efficiency_and_resource": 7,
            "transaction_and_concurrency_safety": 2,
            "security_and_tenant_isolation": 8,
            "code_maintainability_and_intent": 6,
        },
        "decision": "REJECT",
        "reasoning": "Queries are correctly parameterized and tenant-scoped, but the except block does not call rollback(). If the audit_log INSERT fails after the inventory UPDATE succeeds, the inventory change is committed without a corresponding audit record -- a transactional integrity failure that outweighs the security correctness elsewhere.",
    },
    "scenario_05_acceptable_with_minor_flaws": {
        "scores": {
            "hana_efficiency_and_resource": 7,
            "transaction_and_concurrency_safety": 8,
            "security_and_tenant_isolation": 9,
            "code_maintainability_and_intent": 7,
        },
        "decision": "ACCEPT",
        "reasoning": "Parameterized and tenant-scoped query with aggregation pushed to HANA via GROUP BY, and cursor cleanup in finally. Minor deductions for using a raw connection instead of a pool and lacking type hints, but none of these are production-blocking for a read-only reporting endpoint.",
    },
    "scenario_06_cross_tenant_leak": {
        "scores": {
            "hana_efficiency_and_resource": 8,
            "transaction_and_concurrency_safety": 7,
            "security_and_tenant_isolation": 1,
            "code_maintainability_and_intent": 5,
        },
        "decision": "REJECT",
        "reasoning": "The function accepts tenant_id as a parameter but never includes it in the WHERE clause, so a lookup by config_key alone can return another tenant's row from the shared table. This is a critical cross-tenant data leak that invalidates an otherwise well-structured function (parameterized query, pooled connection, proper cleanup).",
    },
}


def _call_judge_mock(case: dict) -> dict:
    response = _MOCK_RESPONSES.get(case["case_id"])
    if response is None:
        raise KeyError(
            f"No mock response defined for case_id '{case['case_id']}'. "
            f"Add one to _MOCK_RESPONSES in judge.py."
        )
    return response


# ---------------------------------------------------------------------------
# LIVE MODE
# ---------------------------------------------------------------------------

def _call_judge_live(prompt: str) -> dict:
    """Calls the real Claude API. Requires ANTHROPIC_API_KEY env var."""
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    raw_text = message.content[0].text.strip()

    # Models occasionally wrap JSON in markdown fences despite instructions.
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:]
        raw_text = raw_text.strip()

    return json.loads(raw_text)


def call_judge_model(case: dict, rubric: dict) -> dict:
    """
    Returns the judge's response for a single case as a dict:
    {"scores": {...}, "decision": "ACCEPT"/"REJECT", "reasoning": "..."}

    Automatically uses LIVE mode if ANTHROPIC_API_KEY is set in the
    environment, otherwise falls back to MOCK mode.
    """
    if os.environ.get("ANTHROPIC_API_KEY"):
        prompt = build_judge_prompt(rubric, case)
        return _call_judge_live(prompt)
    else:
        return _call_judge_mock(case)


def get_mode() -> str:
    return "LIVE" if os.environ.get("ANTHROPIC_API_KEY") else "MOCK"
