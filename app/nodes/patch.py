"""N13 — author a minimal patch to existing files.

The model writes the diff. Python validates it before it can reach a worktree:
existing files only, inside the repository, no creation, deletion or rename.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime

from app.evidence.patch_lifecycle import PatchLifecycleStore
from app.graph.context import RunContext
from app.graph.state import WarpTraceState
from app.models.schemas import PatchProposal
from app.nodes.debate.parsing import content_text, parse_model
from app.nodes.debate.turns import PatchTurn
from app.prompts import PATCH_AUTHOR_SYSTEM, patch_user
from app.tools.patch_ops import diff_sha256, repository_snapshot
from app.tools.policy import PatchPolicy


def patch_proposal(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    plan = state.get("consensus_plan") or {}
    model = ctx.llm.for_role("patch_author")

    user = patch_user(
        state=state,
        consensus=plan,
        observations=ctx.ledger.all(),
    )

    try:
        response = model.invoke([SystemMessage(content=PATCH_AUTHOR_SYSTEM), HumanMessage(content=user)])
        turn = parse_model(content_text(response.content), PatchTurn)
    except Exception as exc:  # noqa: BLE001
        ctx.emit("patch_proposal", f"patch authoring failed: {exc}")
        return {
            "candidate_patch": None,
            "repair_decision": "NEEDS_HUMAN",
            "patch_validation": {"status": "rejected", "reason": str(exc), "attempts": []},
            "errors": [{"node": "patch_proposal", "error": str(exc)}],
            "current_node": "patch_proposal",
        }

    if not turn.diff.strip():
        ctx.emit("patch_proposal", "model returned an empty diff")
        return {
            "candidate_patch": None,
            "repair_decision": "RECOMMEND_ONLY",
            "patch_validation": {"status": "empty", "reason": "model returned an empty diff", "attempts": []},
            "current_node": "patch_proposal",
        }

    try:
        touched = PatchPolicy(ctx.policy).validate(turn.diff)
    except Exception as exc:  # noqa: BLE001
        ctx.emit("patch_proposal", f"patch rejected by policy: {exc}")
        return {
            "candidate_patch": None,
            "repair_decision": "NEEDS_HUMAN",
            "patch_validation": {"status": "rejected", "reason": str(exc), "attempts": []},
            "errors": [{"node": "patch_proposal", "error": str(exc)}],
            "current_node": "patch_proposal",
        }

    declared = sorted(set(turn.changed_existing_files)) if turn.changed_existing_files else touched
    if declared != touched:
        message = f"declared files {declared} do not match diff files {touched}"
        ctx.emit("patch_proposal", message)
        return {
            "candidate_patch": None,
            "repair_decision": "NEEDS_HUMAN",
            "patch_validation": {"status": "rejected", "reason": message, "attempts": []},
            "errors": [{"node": "patch_proposal", "error": message}],
            "current_node": "patch_proposal",
        }

    diff_ref = ctx.artifacts.write_text(ctx.run_id, "patch.diff", turn.diff)
    proposal = PatchProposal(
        diff=turn.diff,
        changed_existing_files=touched,
        rationale=turn.rationale,
        base_sha=state.get("target_sha") or state.get("base_sha"),
    )
    digest = diff_sha256(turn.diff)
    repo_snapshot = repository_snapshot(ctx.repo_root, touched)
    try:
        lifecycle = PatchLifecycleStore(ctx.settings.artifact_root / "patch_lifecycle.sqlite3")
        record = lifecycle.start_candidate(
            ctx.run_id,
            candidate_id=f"{ctx.run_id}:{digest[:16]}",
            candidate_sha256=digest,
            details={
                "diff_ref": diff_ref,
                "changed_existing_files": touched,
                "rationale": turn.rationale,
                "base_sha": state.get("target_sha") or state.get("base_sha"),
                "repo_root": str(ctx.repo_root),
                "repo_snapshot": repo_snapshot,
            },
        )
    except Exception as exc:  # noqa: BLE001 - an untracked patch must not proceed
        message = f"patch lifecycle could not be recorded: {exc}"
        ctx.emit("patch_proposal", message)
        return {
            "candidate_patch": None,
            "repair_decision": "NEEDS_HUMAN",
            "patch_validation": {"status": "rejected", "reason": message, "attempts": []},
            "errors": [{"node": "patch_proposal", "error": message}],
            "current_node": "patch_proposal",
        }

    ctx.emit(
        "patch_proposal",
        f"patch proposed for {', '.join(touched)}",
        files=touched,
        artifact=diff_ref,
        lifecycle_state=record["state"],
    )
    return {
        "candidate_patch": proposal.model_dump(),
        "candidate_sha256": digest,
        "candidate_repo_snapshot": repo_snapshot,
        "patch_rationale": turn.rationale,
        "patch_lifecycle_state": record["state"],
        "patch_validation": {
            "status": "policy-passed",
            "files": touched,
            "checks": ["existing-files-only", "no-create", "no-delete", "no-rename"],
            "attempts": [],
        },
        "current_node": "patch_proposal",
    }


__all__ = ["patch_proposal"]
