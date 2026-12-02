"""N15 / N17b — apply patch to an isolated copy, and promote to the real repo after approval.

``apply_patch`` creates a disposable copy (an isolated git worktree, or a directory
copy when the target is not a git repository) so the original repository is never
touched during verification. Only after ``verify`` measures the improvement and
``approval_gate`` approves it does ``promote_patch`` apply the verified diff to
the real repository.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from langgraph.runtime import Runtime

from app.evidence.profile_db import ProfileDatabase
from app.graph.context import RunContext
from app.graph.state import WarpTraceState
from app.nodes.common import add_evidence, evidence_snapshot
from app.tools.policy import PatchPolicy


def _run(argv: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def _attempt_record(mode: str, result: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    return {
        "mode": mode,
        "returncode": result.returncode,
        "stderr": (result.stderr or "").strip()[:1000],
    }


def _reject(
    *,
    worktree: Path | None,
    validation: dict[str, Any],
    message: str,
) -> dict[str, Any]:
    validation["status"] = "rejected"
    validation["reason"] = message
    return {
        "worktree_id": str(worktree) if worktree else None,
        "applied_patch_ref": None,
        "patch_validation": validation,
        "errors": [{"node": "apply_patch", "error": message}],
        "current_node": "apply_patch",
    }


def _validate_patch_policy(
    ctx: RunContext,
    patch: dict[str, Any],
) -> tuple[list[str], str]:
    diff = str(patch.get("diff") or "")
    touched = PatchPolicy(ctx.policy).validate(diff)
    declared = sorted(set(patch.get("changed_existing_files") or []))
    if declared and declared != touched:
        raise ValueError(f"declared files {declared} do not match diff files {touched}")
    return touched, diff


_APPLY_STRATEGIES: tuple[tuple[str, str, list[str]], ...] = (
    ("exact", "check", []),
    ("recount", "check-recount", ["--recount"]),
    ("recount-ignore-whitespace", "check-recount-ws", ["--recount", "--ignore-whitespace"]),
    ("recount-c1", "check-recount-c1", ["--recount", "--ignore-whitespace", "-C1"]),
    (
        "recount-unidiff-zero",
        "check-recount-zero",
        ["--recount", "--ignore-whitespace", "--unidiff-zero"],
    ),
)


def _apply_diff_to_directory(
    diff_path: Path,
    target_dir: Path,
    validation: dict[str, Any],
) -> str | None:
    """Validate and apply ``diff_path`` inside ``target_dir`` with bounded flag fallbacks."""
    chosen_flags: list[str] | None = None
    last_err = ""
    for idx, (mode_name, attempt_name, flags) in enumerate(_APPLY_STRATEGIES):
        probe = _run(["git", "apply", "--check", *flags, str(diff_path)], cwd=target_dir)
        validation["attempts"].append(_attempt_record(attempt_name, probe))
        if idx > 0:
            validation["repair_attempt"] = 1
        if probe.returncode == 0:
            chosen_flags = flags
            validation["mode"] = mode_name
            break
        err_text = probe.stderr.strip()[:600]
        if err_text and not last_err:
            last_err = err_text

    if chosen_flags is None:
        final_err = (validation["attempts"][-1]["stderr"] if validation["attempts"] else "") or last_err
        return f"patch does not apply cleanly after one recount repair attempt: {last_err or final_err}"

    applied = _run(["git", "apply", *chosen_flags, str(diff_path)], cwd=target_dir)
    validation["attempts"].append(_attempt_record("apply", applied))
    if applied.returncode != 0:
        return f"git apply failed: {applied.stderr.strip()[:1000]}"

    validation["status"] = "applied"
    validation.setdefault("mode", "exact")
    return None


def _create_isolated_copy(
    ctx: RunContext,
    worktree: Path,
    target_ref: str,
) -> str | None:
    if worktree.exists():
        _run(["git", "worktree", "remove", "--force", str(worktree)], cwd=ctx.repo_root)
        if worktree.exists():
            shutil.rmtree(worktree, ignore_errors=True)
    worktree.parent.mkdir(parents=True, exist_ok=True)

    if (ctx.repo_root / ".git").exists():
        added = _run(
            ["git", "worktree", "add", "--detach", str(worktree), target_ref],
            cwd=ctx.repo_root,
        )
        if added.returncode != 0:
            return f"git worktree add failed: {added.stderr.strip()[:1000]}"
        return None

    shutil.copytree(
        ctx.repo_root,
        worktree,
        ignore=shutil.ignore_patterns(".git", "venv", ".venv", "__pycache__", "artifacts"),
    )
    return None


def apply_patch(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    patch = state.get("candidate_patch") or {}
    if not str(patch.get("diff") or "").strip():
        return {
            "worktree_id": None,
            "applied_patch_ref": None,
            "patch_validation": {"status": "rejected", "reason": "no diff to apply", "attempts": []},
            "errors": [{"node": "apply_patch", "error": "no diff to apply"}],
            "current_node": "apply_patch",
        }

    validation: dict[str, Any] = {"status": "checking", "attempts": [], "repair_attempt": 0}
    try:
        touched, diff = _validate_patch_policy(ctx, patch)
    except Exception as exc:  # noqa: BLE001 - policy rejection is data
        message = f"patch rejected by policy: {exc}"
        ctx.emit("apply_patch", message)
        return _reject(worktree=None, validation=validation, message=message)
    validation["files"] = touched

    diff_ref = ctx.artifacts.write_text(ctx.run_id, "patch.diff", diff)
    diff_path = Path(ctx.artifacts.path_for(diff_ref))

    worktree = ctx.settings.artifact_root / "worktrees" / ctx.run_id
    target = state.get("target_sha") or "HEAD"
    copy_error = _create_isolated_copy(ctx, worktree, target)
    if copy_error:
        return _reject(worktree=None, validation=validation, message=copy_error)

    apply_error = _apply_diff_to_directory(diff_path, worktree, validation)
    if apply_error:
        return _reject(worktree=worktree, validation=validation, message=apply_error)

    add_evidence(
        ctx,
        key="patch.applied",
        kind="source",
        source="git-worktree",
        summary=(
            f"patch applied to isolated copy {', '.join(touched)} "
            f"({validation['mode']})"
        ),
        weight_class="repository",
        artifact_path=diff_ref,
        detail={
            "worktree": str(worktree),
            "files": touched,
            "validation": validation,
        },
    )

    ctx.emit(
        "apply_patch",
        f"patch applied in isolated copy {worktree.name} ({validation['mode']})",
        worktree=str(worktree),
        mode=validation["mode"],
        repair_attempt=validation["repair_attempt"],
    )
    return {
        "worktree_id": str(worktree),
        "applied_patch_ref": diff_ref,
        "patch_validation": validation,
        "run_status": "verifying",
        "current_node": "apply_patch",
        **evidence_snapshot(ctx),
    }


def promote_patch(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    """Apply an approved, verified patch to the original repository."""
    ctx = runtime.context
    patch = state.get("candidate_patch") or {}
    approval_request = state.get("approval_request") or {}
    approver = (approval_request.get("decision") or {}).get("approver")
    profile_db = ProfileDatabase(ctx.settings.profile_db)

    if state.get("approval_status") != "APPROVED" or not str(patch.get("diff") or "").strip():
        profile_db.mark_promoted(
            run_id=ctx.run_id,
            approved=False,
            promoted=False,
            files=[],
            approver=approver,
        )
        return {
            "promoted_to_repo": False,
            "promotion_result": {"status": "skipped", "reason": "patch was not approved"},
            "current_node": "promote_patch",
        }

    validation: dict[str, Any] = {"status": "checking", "attempts": [], "repair_attempt": 0}
    try:
        touched, diff = _validate_patch_policy(ctx, patch)
    except Exception as exc:  # noqa: BLE001
        reason = f"promotion rejected by policy: {exc}"
        profile_db.mark_promoted(
            run_id=ctx.run_id,
            approved=True,
            promoted=False,
            files=[],
            approver=approver,
        )
        ctx.emit("promote_patch", reason)
        return {
            "promoted_to_repo": False,
            "promotion_result": {"status": "rejected", "reason": reason, "validation": validation},
            "errors": [{"node": "promote_patch", "error": reason}],
            "current_node": "promote_patch",
        }

    diff_ref = state.get("applied_patch_ref") or ctx.artifacts.write_text(ctx.run_id, "patch.diff", diff)
    diff_path = Path(ctx.artifacts.path_for(diff_ref))

    apply_error = _apply_diff_to_directory(diff_path, ctx.repo_root, validation)
    if apply_error:
        profile_db.mark_promoted(
            run_id=ctx.run_id,
            approved=True,
            promoted=False,
            files=touched,
            approver=approver,
        )
        ctx.emit("promote_patch", f"real repository patch failed: {apply_error}")
        return {
            "promoted_to_repo": False,
            "promotion_result": {
                "status": "failed",
                "reason": apply_error,
                "files": touched,
                "validation": validation,
            },
            "errors": [{"node": "promote_patch", "error": apply_error}],
            "current_node": "promote_patch",
        }

    profile_db.mark_promoted(
        run_id=ctx.run_id,
        approved=True,
        promoted=True,
        files=touched,
        approver=approver,
    )
    add_evidence(
        ctx,
        key="patch.promoted",
        kind="source",
        source="repo-apply",
        summary=f"approved patch applied to real repository: {', '.join(touched)}",
        weight_class="repository",
        artifact_path=diff_ref,
        detail={"repo_root": str(ctx.repo_root), "files": touched, "validation": validation},
    )
    ctx.emit(
        "promote_patch",
        f"applied verified patch to real repository ({', '.join(touched)})",
        files=touched,
        mode=validation["mode"],
    )
    return {
        "promoted_to_repo": True,
        "promotion_result": {
            "status": "promoted",
            "repo_root": str(ctx.repo_root),
            "files": touched,
            "mode": validation["mode"],
            "validation": validation,
        },
        "current_node": "promote_patch",
        **evidence_snapshot(ctx),
    }


__all__ = ["apply_patch", "promote_patch"]
