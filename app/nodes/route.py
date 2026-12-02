"""N05 — deterministic routing.

The classifier's label selects a fixed branch set. No model output is allowed to
grant a capability that the table does not already contain.
"""

from __future__ import annotations

from typing import Any

from langgraph.runtime import Runtime

from app.graph.context import RunContext
from app.graph.state import WarpTraceState


def route_incident(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    decision = state.get("specialist_decision") or {}
    branches = list(decision.get("routing") or ["HUMAN_REVIEW"])
    human_review = bool(decision.get("needs_human")) or "HUMAN_REVIEW" in branches

    routing: dict[str, Any] = {
        "branches": branches,
        "human_review": human_review,
        "reason": (
            "classifier requested human review"
            if human_review
            else f"{decision.get('incident_type', 'UNKNOWN')} routes to {', '.join(branches)}"
        ),
    }

    ctx.emit(
        "route_incident",
        routing["reason"],
        branches=branches,
        human_review=human_review,
    )
    return {"routing_decision": routing, "current_node": "route_incident"}


def after_route(state: WarpTraceState) -> list[str]:
    routing = state.get("routing_decision") or {}
    if routing.get("human_review"):
        return ["human_review"]
    # All six are always triggered. Each node no-ops when its branch was not
    # selected, which keeps the static join below safe. `analyze_logs` is an
    # append-only sixth branch; the original five edges are unchanged.
    return [
        "retrieve_history",
        "reproduce_incident",
        "gpu_diagnostics",
        "training_diagnostics",
        "source_inspection",
        "analyze_logs",
    ]


__all__ = ["route_incident", "after_route"]
