"""N15 — apply the approved patch in an isolated git worktree.

The repository itself is never modified. The worktree is disposable, which makes
a failed patch a cleanup problem rather than a data-loss problem.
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


def _run(argv: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def apply_patch(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    patch = state.get("candidate_patch") or {}
    diff = patch.get("diff", "")

    if not diff.strip():
        return {
            "worktree_id": None,
            "applied_patch_ref": None,
            "errors": [{"node": "apply_patch", "error": "no diff to apply"}],
            "current_node": "apply_patch",
        }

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
        return {
            "worktree_id": None,
            "applied_patch_ref": None,
            "errors": [
                {
                    "node": "apply_patch",
                    "error": f"git worktree add failed: {added.stderr.strip()[:1000]}",
                }
            ],
            "current_node": "apply_patch",
        }

    check = _run(["git", "apply", "--check", str(diff_path)], cwd=worktree)
    if check.returncode != 0:
        return {
            "worktree_id": str(worktree),
            "applied_patch_ref": None,
            "errors": [
                {
                    "node": "apply_patch",
                    "error": f"patch does not apply cleanly: {check.stderr.strip()[:1000]}",
                }
            ],
            "current_node": "apply_patch",
        }

    applied = _run(["git", "apply", str(diff_path)], cwd=worktree)
    if applied.returncode != 0:
        return {
            "worktree_id": str(worktree),
            "applied_patch_ref": None,
            "errors": [
                {
                    "node": "apply_patch",
                    "error": f"git apply failed: {applied.stderr.strip()[:1000]}",
                }
            ],
            "current_node": "apply_patch",
        }

    add_evidence(
        ctx,
        key="patch.applied",
        kind="source",
        source="git-worktree",
        summary=f"patch applied to {', '.join(patch.get('changed_existing_files', []))}",
        weight_class="repository",
        artifact_path=diff_ref,
        detail={"worktree": str(worktree), "files": patch.get("changed_existing_files", [])},
    )

    ctx.emit(
        "apply_patch",
        f"patch applied in worktree {worktree.name}",
        worktree=str(worktree),
    )
    return {
        "worktree_id": str(worktree),
        "applied_patch_ref": diff_ref,
        "run_status": "verifying",
        "current_node": "apply_patch",
        **evidence_snapshot(ctx),
    }


__all__ = ["apply_patch"]
