"""Shared test helpers.

The end-to-end tests must not mutate the checked-in fixture repository or depend
on worktrees left behind by a previous demo. They build a fresh repository with
the same two commits, then run the real graph against it.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.demo_repo import build_demo_history, copy_demo_sources

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = PROJECT_ROOT / "fixtures"
INCIDENT_PATH = FIXTURES / "incidents" / "throughput-regression.json"


def incident_payload() -> dict:
    return json.loads(INCIDENT_PATH.read_text(encoding="utf-8"))


def make_fixture_repo(destination: Path) -> tuple[Path, str, str]:
    """Create the two-commit demo repository and return (root, base, target)."""
    copy_demo_sources(FIXTURES / "repo_src", destination)
    base, target = build_demo_history(destination)
    return destination, base, target
