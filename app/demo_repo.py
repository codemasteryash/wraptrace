"""Build the two-commit demo repository.

The fixture repository is a real git repository because git history is source
evidence, not something to simulate. A fresh checkout must therefore be able to
rebuild the two commits the incident refers to. This module is the single
builder used by the bootstrap script and by the end-to-end tests.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from git import Actor, Repo

REPO_FILES = (
    "train.py",
    "README.md",
    "configs/train.baseline.yaml",
    "configs/train.regression.yaml",
    "runs/baseline/metrics.json",
    "runs/latest/metrics.json",
)

BASELINE_MESSAGE = "baseline: batch_size 64, num_workers 4"
REGRESSION_MESSAGE = "perf: raise batch_size to 512 and disable dataloader workers"

_ACTOR = Actor("WarpTrace Demo", "demo@warptrace.invalid")


def copy_demo_sources(source: Path, destination: Path) -> None:
    """Copy the tracked fixture files into a new repository directory."""
    destination.mkdir(parents=True, exist_ok=True)
    for relative in REPO_FILES:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)


def build_demo_history(repo_dir: Path) -> tuple[str, str]:
    """Create the baseline and regression commits, leaving ``train.yaml`` at regression."""
    repo = Repo.init(repo_dir)
    with repo.config_writer() as writer:
        writer.set_value("user", "name", _ACTOR.name)
        writer.set_value("user", "email", _ACTOR.email)

    baseline_config = (repo_dir / "configs" / "train.baseline.yaml").read_text(encoding="utf-8")
    regression_config = (repo_dir / "configs" / "train.regression.yaml").read_text(encoding="utf-8")
    train_config = repo_dir / "configs" / "train.yaml"

    # The baseline commit is the pre-regression configuration.
    train_config.write_text(baseline_config, encoding="utf-8")
    repo.git.add(A=True)
    baseline = repo.index.commit(BASELINE_MESSAGE, author=_ACTOR, committer=_ACTOR)
    repo.create_tag("baseline", ref=baseline)

    # The regression commit is exactly the config change the incident describes.
    train_config.write_text(regression_config, encoding="utf-8")
    repo.git.add(A=True)
    target = repo.index.commit(REGRESSION_MESSAGE, author=_ACTOR, committer=_ACTOR)
    return baseline.hexsha, target.hexsha


def ensure_demo_history(repo_dir: Path, source_dir: Path) -> tuple[str, str]:
    """Return (base, target) for the demo repository, building it if necessary.

    Existing history is reused rather than recreated: rebuilding would discard
    worktrees and change the commits a previous recording referred to. The
    tracked sources live in ``fixtures/repo_src``; ``fixtures/repo`` itself is
    generated so a clone never has to carry a nested ``.git`` directory.
    """
    if (repo_dir / ".git").exists():
        repo = Repo(repo_dir)
        try:
            return repo.commit("baseline").hexsha, repo.head.commit.hexsha
        except Exception as exc:  # noqa: BLE001 - a broken fixture repo is a setup error
            raise RuntimeError(
                f"fixture repository history is unusable: {repo_dir}. "
                "Delete fixtures/repo and rerun this script."
            ) from exc

    copy_demo_sources(source_dir, repo_dir)
    return build_demo_history(repo_dir)


def write_incident_shas(incident_path: Path, base: str, target: str) -> None:
    payload = json.loads(incident_path.read_text(encoding="utf-8"))
    payload["base_sha"] = base
    payload["target_sha"] = target
    incident_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
