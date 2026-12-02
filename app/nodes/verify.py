"""N16 — run the deterministic verifier and record per-gate provenance."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.runtime import Runtime

from app.graph.context import RunContext
from app.graph.state import WarpTraceState
from app.nodes.common import add_evidence, evidence_snapshot
from app.verification.verifier import run_verification

_WEIGHT = {
    "build": "repository",
    "correctness": "measurement",
    "quality": "measurement",
    "performance": "measurement",
}

# A category is repairable only when another patch can plausibly change the gate
# that failed. An INCONCLUSIVE verdict is not repairable: the patch is not known
# to be wrong, and retrying would only burn the budget.
_REPAIRABLE = {
    "BUILD_FAILURE",
    "CORRECTNESS_FAILURE",
    "QUALITY_REGRESSION",
    "PERFORMANCE_REGRESSION",
}

_REPAIR_INSTRUCTIONS = {
    "BUILD_FAILURE": (
        "The patched tree did not run. Read the build gate's stderr and correct only "
        "the lines that broke execution."
    ),
    "CORRECTNESS_FAILURE": (
        "The patched script produced different outputs. Preserve the published "
        "semantics while keeping the throughput change."
    ),
    "QUALITY_REGRESSION": (
        "Validation accuracy regressed beyond tolerance. Narrow the patch so it does "
        "not change training or model behaviour."
    ),
    "PERFORMANCE_REGRESSION": (
        "Throughput is still below baseline. Target the input pipeline or the "
        "configuration that the evidence identifies, not unrelated code."
    ),
}


def verify(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    worktree = state.get("worktree_id")

    if not worktree or not Path(worktree).is_dir():
        ctx.emit("verify", "cannot verify: no patched worktree")
        return {
            "verification_result": {
                "status": "REJECT",
                "gates": [],
                "reason": "no patched worktree was available",
                "blocked_by_fixture": False,
            },
            "run_status": "failed",
            "current_node": "verify",
        }

    result = run_verification(ctx, Path(worktree), state)

    for gate in result.gates:
        add_evidence(
            ctx,
            key=f"verify.{gate.gate}",
            kind="verification",
            source="deterministic-verifier",
            summary=f"{gate.gate} gate: {'pass' if gate.passed else 'fail'} - {gate.detail}",
            weight_class=_WEIGHT.get(gate.gate, "measurement") if gate.passed else "assertion",
            detail=gate.metrics,
            artifact_path=gate.artifact_path,
            trusted=gate.passed,
            source_mode=gate.source_mode,
        )

    artifact = ctx.artifacts.write_json(ctx.run_id, "verification.json", result.model_dump())

    ctx.emit(
        "verify",
        f"verdict {result.status} ({len(result.failed_gates)} failed gate(s))",
        status=result.status,
        blocked_by_fixture=result.blocked_by_fixture,
    )

    return {
        "verification_result": {**result.model_dump(), "artifact_path": artifact},
        "run_status": result.status.lower(),
        "current_node": "verify",
        **evidence_snapshot(ctx),
    }


def retry_router(state: WarpTraceState, runtime: Runtime[RunContext]) -> str:
    result = state.get("verification_result") or {}
    if result.get("status") != "REJECT":
        return "final_report"

    category = str(result.get("failure_category") or "UNKNOWN")
    if category not in _REPAIRABLE:
        runtime.context.emit(
            "retry_router",
            f"no retry for failure category {category}",
            category=category,
        )
        return "final_report"

    attempt = int(state.get("repair_attempt") or 0)
    if attempt < runtime.context.settings.max_repair_attempts:
        return "retry_prepare"
    return "final_report"


def retry_prepare(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    attempt = int(state.get("repair_attempt") or 0) + 1
    result = state.get("verification_result") or {}
    category = str(result.get("failure_category") or "UNKNOWN")
    failed_gates = [
        gate for gate in result.get("gates", []) if gate.get("mandatory", True) and not gate.get("passed")
    ]
    retry_context = {
        "attempt": attempt,
        "failure_category": category,
        "failed_gates": failed_gates,
        "failure_evidence_ids": list(result.get("failure_evidence_ids") or []),
        "previous_patch": state.get("candidate_patch"),
        "instruction": _REPAIR_INSTRUCTIONS.get(
            category, "Repair the failure without changing unrelated behaviour."
        ),
    }
    runtime.context.emit(
        "retry_prepare",
        f"repair attempt {attempt} targeting {category}",
        category=category,
        failed_gates=[gate.get("gate") for gate in failed_gates],
        attempt=attempt,
    )
    return {
        "repair_attempt": attempt,
        "retry_decision": "RETRY",
        "retry_context": retry_context,
        "current_node": "retry_prepare",
    }


__all__ = ["verify", "retry_router", "retry_prepare"]
