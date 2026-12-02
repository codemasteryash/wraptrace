"""Structured observability for a run.

Three separate ledgers, because they answer different questions:

* ``events.jsonl`` — what happened, in order, with a stable schema;
* ``metrics.json`` — how much it cost and how long it took;
* ``manifest.json`` — what code, configuration and provenance produced the run.

None of them may contain a credential. The manifest is built from an explicit
allowlist of settings fields rather than by dumping the settings object, so a new
secret cannot leak into an artifact by accident.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config.providers import ProviderModes
from app.config.settings import Settings


def utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_json(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def git_commit(repo_root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = completed.stdout.strip()
    return value if completed.returncode == 0 and value else None


def config_fingerprint(settings: Settings) -> dict[str, Any]:
    """Non-secret settings that change pipeline behaviour.

    Credentials are deliberately absent. Modes are recorded separately because
    the same investigation may legitimately run in fixture or live mode.
    """
    return {
        "models": {
            "classifier": settings.sie_model_classifier,
            "extractor": settings.sie_model_extractor,
            "embedding": settings.sie_model_embedding,
            "reranker": settings.sie_model_reranker,
            "redactor": settings.sie_model_redactor,
            "frontier": settings.frontier_model,
            "frontier_provider": settings.frontier_provider,
            "frontier_max_tokens": settings.frontier_max_tokens,
        },
        "budgets": {
            "max_repair_attempts": settings.max_repair_attempts,
            "max_investigation_tool_steps": settings.max_investigation_tool_steps,
            "max_debate_rounds": settings.max_debate_rounds,
            "max_specialist_calls": settings.max_specialist_calls,
            "max_forged_tools": settings.max_forged_tools,
            "max_tool_attempts": settings.max_tool_attempts,
            "max_experiments": settings.max_experiments,
            "max_benchmark_steps": settings.max_benchmark_steps,
            "max_mcp_calls": settings.max_mcp_calls,
            "max_generated_tool_calls": settings.max_generated_tool_calls,
            "toolforge_timeout_s": settings.toolforge_timeout_s,
            "toolforge_max_expression_depth": settings.toolforge_max_expression_depth,
        },
        "verification": {
            "performance_noise_sigma": settings.performance_noise_sigma,
            "performance_min_improvement": settings.performance_min_improvement,
            "performance_repeats": settings.performance_repeats,
            "quality_regression_tolerance": settings.quality_regression_tolerance,
            "correctness_tolerance": settings.correctness_tolerance,
            "verifier_timeout_s": settings.verifier_timeout_s,
        },
        "mcp": {
            "server": settings.warptrace_mcp_server or None,
            "agents": [item.strip() for item in settings.warptrace_mcp_agents.split(",") if item.strip()],
            "tools": [item.strip() for item in settings.warptrace_mcp_tools.split(",") if item.strip()],
            "timeout_s": settings.warptrace_mcp_timeout_s,
        },
    }


def build_manifest(
    *,
    run_id: str,
    settings: Settings,
    modes: ProviderModes,
    request: Any,
    graph_nodes: list[str] | None = None,
) -> dict[str, Any]:
    fingerprint = config_fingerprint(settings)
    fingerprint["incident"] = {
        "text_sha256": hashlib.sha256(str(request.incident_text).encode("utf-8")).hexdigest(),
        "base_sha": request.base_sha,
        "target_sha": request.target_sha,
        "training_command": request.training_command,
        "existing_script_paths": list(request.existing_script_paths),
    }
    return {
        "run_id": run_id,
        "created_at": utcnow(),
        "modes": modes.as_dict(),
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "executable": sys.executable,
            "code_commit": git_commit(settings.repository_root),
        },
        "paths": {
            "repository": str(settings.repository_root),
            "artifacts": str(settings.artifact_root),
            "fixtures": str(settings.fixture_root),
        },
        "config": fingerprint,
        "config_sha256": sha256_json(fingerprint),
        "graph_nodes": graph_nodes or [],
    }


@dataclass
class RunMetrics:
    """Counters and timing for one run.

    Labels are part of the key. ``llm_calls{role=gpu_specialist}`` and
    ``llm_calls{role=consensus}`` stay separate instead of collapsing into one
    number that cannot answer "where did the budget go?".
    """

    counters: dict[str, int] = field(default_factory=dict)
    values: dict[str, float] = field(default_factory=dict)
    started_at: float = field(default_factory=time.monotonic)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def increment(self, name: str, value: int = 1, **labels: Any) -> None:
        key = self._key(name, labels)
        with self._lock:
            self.counters[key] = self.counters.get(key, 0) + value

    def observe(self, name: str, value: float, **labels: Any) -> None:
        key = self._key(name, labels)
        with self._lock:
            self.values[key] = round(float(value), 4)

    @staticmethod
    def _key(name: str, labels: dict[str, Any]) -> str:
        if not labels:
            return name
        rendered = ",".join(f"{key}={labels[key]}" for key in sorted(labels))
        return f"{name}{{{rendered}}}"

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "counters": dict(sorted(self.counters.items())),
                "values": dict(sorted(self.values.items())),
                "elapsed_s": round(time.monotonic() - self.started_at, 3),
            }


class EventLog:
    """Append-only JSONL writer.

    A run must be inspectable while it is running, not only after it finishes.
    """

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, sort_keys=True, default=str)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def read(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        events = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                events.append(payload)
        return events


__all__ = [
    "EventLog",
    "RunMetrics",
    "build_manifest",
    "config_fingerprint",
    "git_commit",
    "sha256_json",
    "utcnow",
]
