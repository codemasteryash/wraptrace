"""File-backed artifact storage.

Graph state holds references, never payloads. Profiler traces, log bodies and
diffs are written here and addressed by a path relative to the artifact root, so
a checkpoint stays small and serialisable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.models.errors import PolicyViolation


class FileArtifactStore:
    def __init__(self, root: Path):
        self._root = root.resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    def _safe(self, relative_path: str) -> Path:
        if not relative_path or not relative_path.strip():
            raise PolicyViolation("empty artifact path")
        requested = Path(relative_path)
        if requested.is_absolute() or requested.root or ".." in requested.parts:
            raise PolicyViolation(f"artifact path escapes artifact root: {relative_path}")

        candidate = (self._root / requested).resolve()
        if not candidate.is_relative_to(self._root):
            raise PolicyViolation(f"artifact path escapes artifact root: {relative_path}")
        return candidate

    def write_text(self, run_id: str, name: str, content: str) -> str:
        relative = f"{run_id}/{name}"
        target = self._safe(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return relative

    def write_json(self, run_id: str, name: str, payload: Any) -> str:
        relative = f"{run_id}/{name}"
        target = self._safe(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return relative

    def read_text(self, relative_path: str) -> str:
        return self._safe(relative_path).read_text(encoding="utf-8")

    def read_json(self, relative_path: str) -> Any:
        return json.loads(self.read_text(relative_path))

    def exists(self, relative_path: str) -> bool:
        return self._safe(relative_path).is_file()

    def path_for(self, relative_path: str) -> str:
        return str(self._safe(relative_path))
