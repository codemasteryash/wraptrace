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
    attempt = int(state.get("repair_attempt") or 0)
    if attempt < runtime.context.settings.max_repair_attempts:
        return "retry_prepare"
    return "final_report"


def retry_prepare(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    attempt = int(state.get("repair_attempt") or 0) + 1
    runtime.context.emit("retry_prepare", f"repair attempt {attempt}")
    return {
        "repair_attempt": attempt,
        "retry_decision": "RETRY",
        "current_node": "retry_prepare",
    }


__all__ = ["verify", "retry_router", "retry_prepare"]
