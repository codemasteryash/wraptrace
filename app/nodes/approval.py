"""N14 — human approval gate.

`interrupt()` suspends the graph with the diff attached. The run resumes only
when a human supplies a decision. The default is refusal: a missing or malformed
decision never applies a patch.
"""

from __future__ import annotations

from typing import Any

from langgraph.runtime import Runtime
from langgraph.types import interrupt

from app.graph.context import RunContext
from app.graph.state import WarpTraceState


def approval_gate(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    patch = state.get("candidate_patch") or {}

    if not patch.get("diff"):
        return {
            "approval_status": "NO_PATCH",
            "current_node": "approval_gate",
        }

    verification = state.get("verification_result") or {}
    comparison = state.get("profile_comparison") or {}
    request = {
        "run_id": ctx.run_id,
        "diff": patch.get("diff", ""),
        "changed_existing_files": patch.get("changed_existing_files", []),
        "rationale": state.get("patch_rationale", ""),
        "consensus": state.get("consensus_status"),
        "verification": {
            "status": verification.get("status"),
            "reason": verification.get("reason"),
            "gates": verification.get("gates", []),
        },
        "comparison": comparison,
    }

    if not ctx.settings.approval_required:
        ctx.emit("approval_gate", "auto-approved (approval_required=false)")
        return {
            "approval_status": "APPROVED",
            "approval_request": request,
            "current_node": "approval_gate",
        }

    decision = interrupt(request)

    if not isinstance(decision, dict):
        ctx.emit("approval_gate", "approval rejected: malformed decision")
        return {
            "approval_status": "REJECTED",
            "approval_request": request,
            "current_node": "approval_gate",
        }

    approved = bool(decision.get("approved"))
    ctx.emit(
        "approval_gate",
        f"patch {'approved' if approved else 'rejected'} by {decision.get('approver', 'unknown')}",
        approver=decision.get("approver"),
        comment=decision.get("comment"),
    )
    return {
        "approval_status": "APPROVED" if approved else "REJECTED",
        "approval_request": {**request, "decision": decision},
        "current_node": "approval_gate",
    }


def after_approval(state: WarpTraceState) -> str:
    if state.get("approval_status") == "APPROVED":
        return "promote_patch"
    return "final_report"


__all__ = ["approval_gate", "after_approval"]
