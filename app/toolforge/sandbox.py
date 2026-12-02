"""Execute generated Toolforge code in a separate, minimal process.

The sandbox is deliberately modest and its limits are stated rather than
overclaimed: it isolates the process, clears the environment, runs in a
dedicated working directory, applies a wall-clock timeout, and accepts only a JSON
``{"value": number}`` on stdout. It is not a kernel sandbox. The generated code
is therefore also constrained by construction to arithmetic over numeric inputs;
the process boundary is the second line of defence, not the only one.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.models.schemas import ToolProposal
from app.toolforge.spec import numeric_binding


@dataclass
class SandboxRun:
    ok: bool
    value: float | None = None
    error: str | None = None
    stdout: str = ""
    stderr: str = ""


@dataclass
class SandboxReport:
    ok: bool
    runs: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def _clean_env() -> dict[str, str]:
    keep = {"SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "COMSPEC"}
    env = {key: value for key, value in os.environ.items() if key.upper() in keep}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_generated_tool(
    source_path: Path,
    values: dict[str, Any],
    *,
    timeout_s: float,
    workdir: Path,
) -> SandboxRun:
    workdir.mkdir(parents=True, exist_ok=True)
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-S", str(source_path)],
            input=json.dumps(values),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=str(workdir),
            env=_clean_env(),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return SandboxRun(ok=False, error=f"generated tool exceeded {timeout_s}s")
    except OSError as exc:
        return SandboxRun(ok=False, error=f"could not start the sandbox: {exc}")

    if completed.returncode != 0:
        return SandboxRun(
            ok=False,
            error=f"generated tool exited {completed.returncode}",
            stdout=completed.stdout[-2000:],
            stderr=completed.stderr[-2000:],
        )

    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        return SandboxRun(
            ok=False,
            error=f"generated tool did not emit JSON: {exc}",
            stdout=completed.stdout[-2000:],
            stderr=completed.stderr[-2000:],
        )

    if not isinstance(payload, dict) or set(payload) != {"value"}:
        return SandboxRun(ok=False, error="generated tool output must be exactly {'value': number}")
    value = payload["value"]
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value)):
        return SandboxRun(ok=False, error="generated tool value is not a finite number")
    return SandboxRun(ok=True, value=float(value), stdout=completed.stdout, stderr=completed.stderr)


def actual_inputs(proposal: ToolProposal, state: dict[str, Any]) -> tuple[dict[str, float], list[str]]:
    values: dict[str, float] = {}
    missing: list[str] = []
    for name, path in proposal.input_bindings.items():
        value = numeric_binding(state, path)
        if value is None:
            missing.append(f"{name} <- {path}")
        else:
            values[name] = value
    return values, missing


def synthetic_inputs(proposal: ToolProposal) -> dict[str, float]:
    names = sorted(proposal.input_schema.get("properties", {}))
    return {name: float(index + 1) for index, name in enumerate(names)}


def smoke_test(
    source_path: Path,
    proposal: ToolProposal,
    *,
    state: dict[str, Any],
    timeout_s: float,
    workdir: Path,
) -> SandboxReport:
    actual, missing = actual_inputs(proposal, state)
    if missing:
        return SandboxReport(ok=False, error=f"unresolved input bindings: {missing}")

    cases = [
        ("synthetic", synthetic_inputs(proposal)),
        ("actual", actual),
    ]
    runs: list[dict[str, Any]] = []
    for label, values in cases:
        result = run_generated_tool(source_path, values, timeout_s=timeout_s, workdir=workdir)
        runs.append(
            {
                "case": label,
                "inputs": values,
                "ok": result.ok,
                "value": result.value,
                "error": result.error,
                "stderr": result.stderr[-800:] if result.stderr else "",
            }
        )
        if not result.ok:
            return SandboxReport(ok=False, runs=runs, error=f"{label} case failed: {result.error}")

    return SandboxReport(ok=True, runs=runs)


__all__ = [
    "SandboxReport",
    "SandboxRun",
    "actual_inputs",
    "run_generated_tool",
    "smoke_test",
    "synthetic_inputs",
]
