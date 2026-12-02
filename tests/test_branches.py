"""Branches the happy-path demo does not take still have to work.

Each test drives the real node or router function with a minimal runtime. The
point is that the graph drawn in ``docs/graph.png`` is not aspirational: the
refusal, the retry, the human hand-off and the decision router all execute.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from app.nodes.debate.consensus import decide_next
from app.nodes.recommend import human_review
from app.nodes.route import after_route
from app.nodes.verify import retry_prepare, retry_router


class _Budgets:
    def __init__(self) -> None:
        self.used = {"forged_tools": 0, "experiments": 0}

    def consume(self, key: str) -> None:
        self.used[key] = self.used.get(key, 0) + 1

    def exhausted(self, key: str) -> bool:
        return False


class _Context:
    def __init__(self) -> None:
        self.budgets = _Budgets()
        self.settings = SimpleNamespace(max_repair_attempts=2)
        self.events: list[dict[str, Any]] = []

    def emit(self, node: str, message: str, **fields: Any) -> None:
        self.events.append({"node": node, "message": message, **fields})


def _runtime() -> SimpleNamespace:
    return SimpleNamespace(context=_Context())


def test_decide_next_routes_each_plan_action() -> None:
    runtime = _runtime()

    assert decide_next({"consensus_plan": {"next_action": "EXPERIMENT"}}, runtime) == "run_experiment"
    assert decide_next({"consensus_plan": {"next_action": "FORGE_TOOL"}}, runtime) == "toolforge"
    assert decide_next({"consensus_plan": {"next_action": "PROPOSE_PATCH"}}, runtime) == "debate_exit"
    assert decide_next({}, runtime) == "debate_exit"


def test_retry_prepare_counts_the_attempt() -> None:
    runtime = _runtime()

    result = retry_prepare({"repair_attempt": 1}, runtime)

    assert result["repair_attempt"] == 2
    assert result["retry_decision"] == "RETRY"
    assert runtime.context.events[-1]["node"] == "retry_prepare"


def test_retry_router_stops_when_the_budget_is_spent() -> None:
    runtime = _runtime()

    assert retry_router({"verification_result": {"status": "PASS"}}, runtime) == "final_report"
    for category in (
        "BUILD_FAILURE",
        "CORRECTNESS_FAILURE",
        "QUALITY_REGRESSION",
        "PERFORMANCE_REGRESSION",
    ):
        assert (
            retry_router(
                {
                    "verification_result": {"status": "REJECT", "failure_category": category},
                    "repair_attempt": 0,
                },
                runtime,
            )
            == "retry_prepare"
        )
    assert (
        retry_router(
            {
                "verification_result": {"status": "REJECT", "failure_category": "BUILD_FAILURE"},
                "repair_attempt": 2,
            },
            runtime,
        )
        == "final_report"
    )
    assert (
        retry_router(
            {
                "verification_result": {"status": "REJECT", "failure_category": "INCONCLUSIVE"},
                "repair_attempt": 0,
            },
            runtime,
        )
        == "final_report"
    )


def test_retry_prepare_carries_the_failure_evidence() -> None:
    runtime = _runtime()
    result = retry_prepare(
        {
            "repair_attempt": 0,
            "verification_result": {
                "status": "REJECT",
                "failure_category": "PERFORMANCE_REGRESSION",
                "failure_evidence_ids": ["VERIFY-004"],
                "gates": [
                    {"gate": "performance", "passed": False, "mandatory": True, "detail": "still slow"},
                    {"gate": "build", "passed": True, "mandatory": True, "detail": "ok"},
                ],
            },
        },
        runtime,
    )

    assert result["repair_attempt"] == 1
    retry = result["retry_context"]
    assert retry["failure_category"] == "PERFORMANCE_REGRESSION"
    assert retry["failure_evidence_ids"] == ["VERIFY-004"]
    assert [gate["gate"] for gate in retry["failed_gates"]] == ["performance"]
    assert "Throughput" in retry["instruction"]
    assert runtime.context.events[-1]["node"] == "retry_prepare"


def test_human_review_is_a_real_terminal_branch() -> None:
    runtime = _runtime()

    result = human_review({"specialist_decision": {"needs_human": True}}, runtime)

    assert result["repair_decision"] == "NEEDS_HUMAN"
    assert result["run_status"] == "needs_human"
    assert result["recommendations"][0]["patch_justified"] is False
    assert runtime.context.events[-1]["node"] == "human_review"


def test_route_fans_out_to_all_diagnostics_or_hands_off() -> None:
    diagnostics = after_route({"routing_decision": {"human_review": False}})
    assert diagnostics == [
        "retrieve_history",
        "reproduce_incident",
        "gpu_diagnostics",
        "training_diagnostics",
        "source_inspection",
        "analyze_logs",
    ]

    assert after_route({"routing_decision": {"human_review": True}}) == ["human_review"]
