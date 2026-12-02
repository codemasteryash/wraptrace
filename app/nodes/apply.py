"""N15 — apply the approved patch in an isolated git worktree.

The repository itself is never modified. The worktree is disposable, which makes
a failed patch a cleanup problem rather than a data-loss problem.

Validation happens in three layers, cheapest first:

1. ``PatchPolicy`` — existing files only, no creation, deletion or rename.
2. ``git apply --check`` — the diff must match the target tree.
3. one deterministic repair attempt with ``git apply --recount`` — a model can
   miscount a hunk header even when the content is correct, and recounting is a
   bounded, explainable repair rather than a second guess at the patch.

Every attempt is recorded in ``patch_validation`` so a rejection is evidence, not
a silent failure.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from langgraph.runtime import Runtime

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


def apply_patch(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    patch = state.get("candidate_patch") or {}
    diff = patch.get("diff", "")

    if not diff.strip():
        return {
            "worktree_id": None,
            "applied_patch_ref": None,
            "patch_validation": {"status": "rejected", "reason": "no diff to apply", "attempts": []},
            "errors": [{"node": "apply_patch", "error": "no diff to apply"}],
            "current_node": "apply_patch",
        }

    validation: dict[str, Any] = {"status": "checking", "attempts": [], "repair_attempt": 0}

    try:
        touched = PatchPolicy(ctx.policy).validate(diff)
    except Exception as exc:  # noqa: BLE001 - policy rejection is data
        message = f"patch rejected by policy: {exc}"
        ctx.emit("apply_patch", message)
        return _reject(worktree=None, validation=validation, message=message)

    declared = sorted(set(patch.get("changed_existing_files") or []))
    if declared and declared != touched:
        message = f"declared files {declared} do not match diff files {touched}"
        ctx.emit("apply_patch", message)
        return _reject(worktree=None, validation=validation, message=message)
    validation["files"] = touched

    diff_ref = ctx.artifacts.write_text(ctx.run_id, "patch.diff", diff)
    diff_path = Path(ctx.artifacts.path_for(diff_ref))

    worktree = ctx.settings.artifact_root / "worktrees" / ctx.run_id
    if worktree.exists():
        _run(["git", "worktree", "remove", "--force", str(worktree)], cwd=ctx.repo_root)
        if worktree.exists():
            shutil.rmtree(worktree, ignore_errors=True)

    worktree.parent.mkdir(parents=True, exist_ok=True)
    target = state.get("target_sha") or "HEAD"
    added = _run(
        ["git", "worktree", "add", "--detach", str(worktree), target],
        cwd=ctx.repo_root,
    )
    if added.returncode != 0:
        return _reject(
            worktree=None,
            validation=validation,
            message=f"git worktree add failed: {added.stderr.strip()[:1000]}",
        )

    check = _run(["git", "apply", "--check", str(diff_path)], cwd=worktree)
    validation["attempts"].append(_attempt_record("check", check))
    apply_args = ["git", "apply"]
    if check.returncode != 0:
        # Exactly one repair attempt. `--recount` ignores the hunk counts in the
        # headers and derives them from the body; it cannot apply content that
        # does not match the tree, so it is a formatting repair, not a bypass.
        recount = _run(["git", "apply", "--check", "--recount", str(diff_path)], cwd=worktree)
        validation["attempts"].append(_attempt_record("check-recount", recount))
        validation["repair_attempt"] = 1
        if recount.returncode != 0:
            return _reject(
                worktree=worktree,
                validation=validation,
                message=(
                    "patch does not apply cleanly after one recount repair attempt: "
                    f"{check.stderr.strip()[:600] or recount.stderr.strip()[:600]}"
                ),
            )
        apply_args.append("--recount")
        validation["mode"] = "recount"

    applied = _run([*apply_args, str(diff_path)], cwd=worktree)
    validation["attempts"].append(_attempt_record("apply", applied))
    if applied.returncode != 0:
        return _reject(
            worktree=worktree,
            validation=validation,
            message=f"git apply failed: {applied.stderr.strip()[:1000]}",
        )

    validation["status"] = "applied"
    validation.setdefault("mode", "exact")

    add_evidence(
        ctx,
        key="patch.applied",
        kind="source",
        source="git-worktree",
        summary=(
            f"patch applied to {', '.join(patch.get('changed_existing_files', []))} "
            f"({validation['mode']})"
        ),
        weight_class="repository",
        artifact_path=diff_ref,
        detail={
            "worktree": str(worktree),
            "files": patch.get("changed_existing_files", []),
            "validation": validation,
        },
    )

    ctx.emit(
        "apply_patch",
        f"patch applied in worktree {worktree.name} ({validation['mode']})",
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


__all__ = ["apply_patch"]
