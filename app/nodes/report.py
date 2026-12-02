"""N18 — compose the final report.

The report is deterministic. The model's contribution was the debate and the
patch; the verdict, the gate table and the evidence index are rendered from state
so they cannot drift from what actually happened.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langgraph.runtime import Runtime

from app.graph.context import RunContext
from app.graph.state import WarpTraceState


def _run_status(state: WarpTraceState) -> str:
    if state.get("approval_status") == "REJECTED":
        return "rejected"
    if state.get("repair_decision") == "NEEDS_HUMAN":
        return "needs_human"
    verification = state.get("verification_result") or {}
    status = verification.get("status")
    if status == "PASS":
        return "completed"
    if status == "INCONCLUSIVE":
        return "inconclusive"
    if status == "REJECT":
        return "rejected"
    if state.get("approval_status") == "NO_PATCH":
        return "recommendation_only"
    return "completed"


def final_report(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    plan = state.get("consensus_plan") or {}
    verification = state.get("verification_result") or {}
    patch = state.get("candidate_patch") or {}
    evidence = ctx.ledger.all()

    claims = []
    if plan.get("agreed_diagnosis"):
        claims.append(
            {
                "claim": plan["agreed_diagnosis"],
                "evidence_ids": plan.get("supporting_evidence_ids", []),
                "supported": bool(plan.get("supporting_evidence_ids")),
            }
        )
    for gate in verification.get("gates", []):
        claims.append(
            {
                "claim": f"{gate['gate']} gate {'passed' if gate['passed'] else 'failed'}: {gate.get('detail', '')}",
                "evidence_ids": [
                    item["evidence_id"] for item in evidence if item.get("key") == f"verify.{gate['gate']}"
                ],
                "supported": True,
            }
        )

    metrics = {
        "metrics": ctx.metrics.snapshot(),
        "budgets": ctx.budgets.snapshot(),
    }
    metrics_artifact = ctx.artifacts.write_json(ctx.run_id, "metrics.json", metrics)

    report = {
        "run_id": ctx.run_id,
        "run_mode": ctx.modes.run_mode,
        "layer_modes": ctx.modes.as_dict(),
        "status": _run_status(state),
        "incident": {
            "text": state.get("incident_text", ""),
            "repository": state.get("repo_root"),
            "base_sha": state.get("base_sha"),
            "target_sha": state.get("target_sha"),
            "type": (state.get("specialist_decision") or {}).get("incident_type"),
            "severity": (state.get("specialist_decision") or {}).get("severity"),
            "confidence": (state.get("specialist_decision") or {}).get("confidence"),
        },
        "diagnosis": {
            "consensus_status": plan.get("status"),
            "root_cause_hypothesis_id": plan.get("root_cause_hypothesis_id"),
            "agreed_diagnosis": plan.get("agreed_diagnosis"),
            "rationale": plan.get("rationale"),
            "dissent": plan.get("dissent", []),
            "missing_evidence": plan.get("missing_evidence", []),
            "next_action": plan.get("next_action"),
        },
        "hypotheses": [
            hypothesis
            for opinion in state.get("opinions", [])
            for hypothesis in opinion.get("hypotheses", [])
        ],
        "experiments": state.get("investigation_experiments", []),
        "patch": {
            "proposed": bool(patch.get("diff")),
            "changed_existing_files": patch.get("changed_existing_files", []),
            "rationale": state.get("patch_rationale"),
            "applied": bool(state.get("applied_patch_ref")),
            "worktree": state.get("worktree_id"),
            "diff_artifact": state.get("applied_patch_ref"),
            "approval": state.get("approval_status"),
        },
        "verification": verification,
        "recommendations": state.get("recommendations", []),
        "metrics": metrics,
        "metrics_artifact": metrics_artifact,
        "claims": claims,
        "evidence": [
            {
                "evidence_id": item["evidence_id"],
                "key": item.get("key"),
                "source": item["source"],
                "source_mode": item["source_mode"],
                "kind": item["kind"],
                "weight": item["weight"],
                "trusted": item["trusted"],
                "summary": item["summary"],
                "artifact_path": item.get("artifact_path"),
            }
            for item in evidence
        ],
        "errors": state.get("errors", []),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }

    artifact = ctx.artifacts.write_json(ctx.run_id, "report.json", report)
    report["artifact_path"] = artifact

    ctx.emit(
        "final_report",
        f"report complete: {report['status']} ({report['run_mode']} mode)",
        status=report["status"],
        artifact=artifact,
    )
    return {
        "final_report": report,
        "run_status": report["status"],
        "current_node": "final_report",
    }


__all__ = ["final_report"]
