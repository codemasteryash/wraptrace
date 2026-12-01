"""N12 — turn the consensus into a repair decision.

The model does not decide whether to patch. The consensus status and the
deterministic evidence floor decide. This node only translates.
"""

from __future__ import annotations

from typing import Any

from langgraph.runtime import Runtime

from app.graph.context import RunContext
from app.graph.state import WarpTraceState
from app.models.schemas import Recommendation


def recommend(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    plan = state.get("consensus_plan") or {}
    status = plan.get("status")
    action = plan.get("next_action")

    if action == "PROPOSE_PATCH" and status in {"CONSENSUS", "QUALIFIED_CONSENSUS"}:
        decision = "PROPOSE_PATCH"
    elif action in {"HUMAN_REVIEW", "STOP"} or status == "UNRESOLVED":
        decision = "NEEDS_HUMAN"
    else:
        decision = "RECOMMEND_ONLY"

    code_files = list((state.get("code_context") or {}).get("files", {}).keys())
    recommendation = Recommendation(
        finding=plan.get("agreed_diagnosis") or "No agreed diagnosis was reached.",
        evidence_ids=plan.get("supporting_evidence_ids", []),
        affected_files=code_files,
        expected_benefit=(
            "Restore throughput to the recorded baseline without changing model quality."
            if decision == "PROPOSE_PATCH"
            else ""
        ),
        risks=plan.get("dissent", []),
        patch_justified=decision == "PROPOSE_PATCH",
    )

    ctx.emit(
        "recommend",
        f"repair decision: {decision}",
        decision=decision,
        consensus=status,
    )
    return {
        "recommendations": [recommendation.model_dump()],
        "repair_decision": decision,
        "current_node": "recommend",
    }


def human_review(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    decision = state.get("specialist_decision") or {}
    ctx.emit(
        "human_review",
        "routed to human review: "
        + (
            "classifier confidence below threshold" if decision.get("needs_human") else "consensus unresolved"
        ),
    )
    return {
        "repair_decision": "NEEDS_HUMAN",
        "run_status": "needs_human",
        "recommendations": [
            {
                "finding": "The evidence does not support an autonomous repair.",
                "evidence_ids": [],
                "affected_files": [],
                "expected_benefit": "",
                "risks": ["Unresolved incident requires an engineer."],
                "patch_justified": False,
            }
        ],
        "current_node": "human_review",
    }


__all__ = ["recommend", "human_review"]
