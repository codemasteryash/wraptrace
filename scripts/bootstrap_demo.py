"""Prepare the checked-in demo repository and point the incident at it.

Run once after cloning if ``fixtures/repo/.git`` is absent. The project
repository intentionally does not track a nested ``.git`` directory:

    python scripts/bootstrap_demo.py

The script is idempotent. It never deletes existing history; if the history is
present it only refreshes the SHAs recorded in the incident payload.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.demo_repo import ensure_demo_history, write_incident_shas  # noqa: E402

REPO = ROOT / "fixtures" / "repo"
SOURCE = ROOT / "fixtures" / "repo_src"
INCIDENT = ROOT / "fixtures" / "incidents" / "throughput-regression.json"


def main() -> int:
    if not (SOURCE / "train.py").is_file():
        print(f"fixture sources are missing: {SOURCE}")
        return 1

    base, target = ensure_demo_history(REPO, SOURCE)
    write_incident_shas(INCIDENT, base, target)

    print(f"demo repository ready: {REPO}")
    print(f"  baseline {base}")
    print(f"  target   {target}")
    print(f"  incident {INCIDENT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
