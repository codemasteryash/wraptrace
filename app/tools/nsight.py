"""Nsight Systems (``nsys``) and Nsight Compute (``ncu``) profiling runners.

Every run executes both profilers when available and stores raw reports under
``artifacts/<run_id>/`` alongside parsed summaries for the SQL profile store.
When ``nsys`` or ``ncu`` is missing or the host lacks a CUDA GPU, the runner
returns a structured ``unavailable`` status without fabricating metrics.
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from app.config.providers import LayerMode
from app.config.settings import Settings
from app.evidence.artifacts import FileArtifactStore
from app.tools.policy import PathPolicy

_WINDOWS_NSIGHT_ROOT = Path("C:/Program Files/NVIDIA Corporation")


def find_nsight_binary(tool: str, configured: str = "") -> str | None:
    """Locate ``nsys`` or ``ncu`` binary, checking PATH and standard Windows installs."""
    if configured and Path(configured).is_file():
        return str(Path(configured))

    candidates = [tool, f"{tool}.exe", f"{tool}.bat"] if tool in {"nsys", "ncu"} else [tool]
    for candidate in candidates:
        resolved = shutil.which(candidate)
        if resolved:
            return resolved

    if _WINDOWS_NSIGHT_ROOT.is_dir():
        if tool == "ncu":
            matches = sorted(_WINDOWS_NSIGHT_ROOT.glob("Nsight Compute */ncu.bat"), reverse=True)
            if matches:
                return str(matches[0])
        elif tool == "nsys":
            matches = sorted(
                _WINDOWS_NSIGHT_ROOT.glob("Nsight Systems */target-windows-x64/nsys.exe"),
                reverse=True,
            )
            if matches:
                return str(matches[0])
    return None


def _command_argv(command: str, policy: PathPolicy, *, max_steps: int | None = None) -> list[str]:
    PathPolicy.validate_command(command)
    tokens = PathPolicy.command_argv(command)
    policy.require_existing(tokens[1])
    argv = [sys.executable, *tokens[1:]]
    if max_steps is not None and "--max-steps" not in argv:
        argv.extend(["--max-steps", str(max(1, max_steps))])
    return argv


def _to_float(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip().replace(",", "").rstrip("%")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_nsys_stats_csv(text: str) -> dict[str, Any]:
    """Parse ``nsys stats --format csv`` or ``cuda_gpu_kern_sum`` output."""
    rows: list[dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(text.strip()))
    total_ns = 0.0
    for row in reader:
        name = (
            row.get("Name")
            or row.get("Kernel Name")
            or row.get("name")
            or ""
        ).strip()
        if not name:
            continue
        total_time_ns = _to_float(row.get("Total Time (ns)") or row.get("Total Time"))
        avg_ns = _to_float(row.get("Avg (ns)") or row.get("Avg"))
        instances = _to_float(row.get("Instances") or row.get("Calls"))
        time_pct = _to_float(row.get("Time (%)") or row.get("Time %"))
        if total_time_ns is not None:
            total_ns += total_time_ns
        rows.append(
            {
                "name": name,
                "time_pct": time_pct,
                "total_time_ms": round(total_time_ns / 1e6, 4) if total_time_ns is not None else None,
                "avg_time_us": round(avg_ns / 1e3, 4) if avg_ns is not None else None,
                "instances": int(instances) if instances is not None else None,
            }
        )

    rows.sort(key=lambda item: float(item.get("total_time_ms") or 0.0), reverse=True)
    return {
        "kernel_count": len(rows),
        "total_kernel_time_ms": round(total_ns / 1e6, 4) if rows else None,
        "top_kernels": rows[:10],
    }


def parse_nsys_text_summary(text: str) -> dict[str, Any]:
    """Fallback parser for ``nsys profile --stats=true`` stdout tables."""
    # Columns: Time (%) | Total Time (ns) | Instances | Avg | Med | Min | Max | StdDev | Name
    pattern = re.compile(
        r"^\s*(\d+(?:\.\d+)?)\s+([\d,]+)\s+(\d+)\s+([\d,.]+)\s+"
        r"(?:[\d,.]+\s+){4}(.+?)\s*$"
    )
    rows: list[dict[str, Any]] = []
    total_ns = 0.0
    for line in text.splitlines():
        match = pattern.match(line)
        if not match:
            continue
        pct = _to_float(match.group(1))
        t_ns = _to_float(match.group(2))
        calls = _to_float(match.group(3))
        avg_ns = _to_float(match.group(4))
        name = match.group(5).strip()
        if t_ns is not None:
            total_ns += t_ns
        rows.append(
            {
                "name": name,
                "time_pct": pct,
                "total_time_ms": round(t_ns / 1e6, 4) if t_ns is not None else None,
                "avg_time_us": round(avg_ns / 1e3, 4) if avg_ns is not None else None,
                "instances": int(calls) if calls is not None else None,
            }
        )
    return {
        "kernel_count": len(rows),
        "total_kernel_time_ms": round(total_ns / 1e6, 4) if rows else None,
        "top_kernels": rows[:10],
    }


def parse_ncu_csv(text: str) -> dict[str, Any]:
    """Parse ``ncu --csv`` output into per-kernel and aggregate hardware metrics."""
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("==")]
    if not lines:
        return {"kernel_count": 0, "kernels": []}

    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    by_kernel: dict[str, dict[str, Any]] = {}
    sm_values: list[float] = []
    dram_values: list[float] = []
    occ_values: list[float] = []

    for row in reader:
        kernel = (row.get("Kernel Name") or row.get("Name") or "").strip()
        metric_name = (row.get("Metric Name") or "").strip()
        metric_value = _to_float(row.get("Metric Value"))
        if not kernel:
            continue
        entry = by_kernel.setdefault(kernel, {"kernel_name": kernel, "metrics": {}})
        if metric_name and metric_value is not None:
            entry["metrics"][metric_name] = metric_value
            lowered = metric_name.lower()
            if "sm__throughput" in lowered or "compute (sm) throughput" in lowered:
                sm_values.append(metric_value)
            elif "dram__throughput" in lowered or "memory throughput" in lowered:
                dram_values.append(metric_value)
            elif "achieved occupancy" in lowered or "occupancy" in lowered:
                occ_values.append(metric_value)

    kernels = list(by_kernel.values())[:10]
    return {
        "kernel_count": len(by_kernel),
        "avg_sm_throughput_pct": round(sum(sm_values) / len(sm_values), 2) if sm_values else None,
        "avg_dram_throughput_pct": round(sum(dram_values) / len(dram_values), 2) if dram_values else None,
        "avg_occupancy_pct": round(sum(occ_values) / len(occ_values), 2) if occ_values else None,
        "kernels": kernels,
    }


def _load_fixture(fixture_root: Path, run_id: str, filename: str) -> dict[str, Any] | None:
    path = fixture_root / "runs" / run_id / filename
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _has_nvidia_gpu() -> bool:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return False
    try:
        completed = subprocess.run(
            [executable, "-L"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0 and bool(completed.stdout.strip())


def _run_bounded(cmd: list[str], *, cwd: Path, timeout_s: float) -> tuple[int | None, str, str, bool]:
    """Run ``cmd`` and terminate its process tree if it exceeds ``timeout_s``."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        return proc.returncode, stdout or "", stderr or "", False
    except subprocess.TimeoutExpired:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                check=False,
            )
        else:
            proc.kill()
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        return None, stdout or "", stderr or "", True


def run_nsys(
    *,
    run_id: str,
    phase: str,
    cwd: Path,
    command: str | None,
    policy: PathPolicy,
    artifacts: FileArtifactStore,
    settings: Settings,
    mode: LayerMode,
    target_argv: list[str] | None = None,
) -> dict[str, Any]:
    """Execute ``nsys`` (or replay its fixture) and return structured summary."""
    if mode is LayerMode.FIXTURE:
        recorded = _load_fixture(settings.fixture_root, run_id, f"nsys_{phase}.json")
        if recorded is None and phase == "current":
            recorded = _load_fixture(settings.fixture_root, run_id, "nsys.json")
        if recorded is None:
            return {
                "status": "unavailable",
                "tool": "nsys",
                "phase": phase,
                "reason": "no nsys fixture recorded for this run",
            }
        return {**recorded, "tool": "nsys", "phase": phase, "source_mode": "fixture"}

    if target_argv is None:
        if not command:
            return {"status": "unavailable", "tool": "nsys", "phase": phase, "reason": "no training command"}
        try:
            resolved_argv = _command_argv(command, policy, max_steps=min(5, settings.max_benchmark_steps))
        except Exception as exc:  # noqa: BLE001
            return {"status": "unavailable", "tool": "nsys", "phase": phase, "reason": str(exc)}
    else:
        resolved_argv = list(target_argv)

    binary = find_nsight_binary("nsys", settings.nsys_path)
    if not binary:
        return {
            "status": "unavailable",
            "tool": "nsys",
            "phase": phase,
            "reason": "nsys binary is not installed on this host",
        }
    if not _has_nvidia_gpu():
        return {
            "status": "unavailable",
            "tool": "nsys",
            "phase": phase,
            "reason": "no NVIDIA GPU detected by nvidia-smi",
        }

    out_prefix = Path(artifacts.path_for(f"{run_id}/nsight/{phase}_nsys"))
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        binary,
        "profile",
        "--trace=cuda",
        "--sample=none",
        "--cpuctxsw=none",
        "--stats=true",
        "--force-overwrite=true",
        "-o",
        str(out_prefix),
        *resolved_argv,
    ]
    try:
        returncode, stdout, stderr, timed_out = _run_bounded(
            cmd,
            cwd=cwd,
            timeout_s=settings.nsight_timeout_s,
        )
    except OSError as exc:
        return {"status": "unavailable", "tool": "nsys", "phase": phase, "reason": str(exc)}

    if timed_out:
        return {"status": "timeout", "tool": "nsys", "phase": phase, "reason": "nsys timed out"}

    raw_ref = artifacts.write_text(
        run_id,
        f"nsight/{phase}_nsys_stdout.txt",
        f"EXIT {returncode}\n{stdout}\n--- STDERR ---\n{stderr}",
    )
    if returncode != 0:
        return {
            "status": "failed",
            "tool": "nsys",
            "phase": phase,
            "exit_code": returncode,
            "reason": (stderr or stdout).strip()[:500],
            "artifact_path": raw_ref,
        }

    summary = parse_nsys_text_summary(stdout)
    json_ref = artifacts.write_json(run_id, f"nsight/{phase}_nsys.json", summary)
    return {
        "status": "ok",
        "tool": "nsys",
        "phase": phase,
        "summary": summary,
        "artifact_path": json_ref,
        "raw_artifact_path": raw_ref,
        "source_mode": "live",
    }


def run_ncu(
    *,
    run_id: str,
    phase: str,
    cwd: Path,
    command: str | None,
    policy: PathPolicy,
    artifacts: FileArtifactStore,
    settings: Settings,
    mode: LayerMode,
    target_argv: list[str] | None = None,
) -> dict[str, Any]:
    """Execute ``ncu`` (or replay its fixture) and return structured summary."""
    if mode is LayerMode.FIXTURE:
        recorded = _load_fixture(settings.fixture_root, run_id, f"ncu_{phase}.json")
        if recorded is None and phase == "current":
            recorded = _load_fixture(settings.fixture_root, run_id, "ncu.json")
        if recorded is None:
            return {
                "status": "unavailable",
                "tool": "ncu",
                "phase": phase,
                "reason": "no ncu fixture recorded for this run",
            }
        return {**recorded, "tool": "ncu", "phase": phase, "source_mode": "fixture"}

    if target_argv is None:
        if not command:
            return {"status": "unavailable", "tool": "ncu", "phase": phase, "reason": "no training command"}
        try:
            resolved_argv = _command_argv(command, policy, max_steps=min(2, settings.max_benchmark_steps))
        except Exception as exc:  # noqa: BLE001
            return {"status": "unavailable", "tool": "ncu", "phase": phase, "reason": str(exc)}
    else:
        resolved_argv = list(target_argv)

    binary = find_nsight_binary("ncu", settings.ncu_path)
    if not binary:
        return {
            "status": "unavailable",
            "tool": "ncu",
            "phase": phase,
            "reason": "ncu binary is not installed on this host",
        }
    if not _has_nvidia_gpu():
        return {
            "status": "unavailable",
            "tool": "ncu",
            "phase": phase,
            "reason": "no NVIDIA GPU detected by nvidia-smi",
        }

    cmd = [
        binary,
        "--csv",
        "--set",
        "basic",
        "--launch-count",
        "10",
        *resolved_argv,
    ]
    try:
        returncode, stdout, stderr, timed_out = _run_bounded(
            cmd,
            cwd=cwd,
            timeout_s=settings.nsight_timeout_s,
        )
    except OSError as exc:
        return {"status": "unavailable", "tool": "ncu", "phase": phase, "reason": str(exc)}

    if timed_out:
        return {"status": "timeout", "tool": "ncu", "phase": phase, "reason": "ncu timed out"}

    raw_ref = artifacts.write_text(
        run_id,
        f"nsight/{phase}_ncu.csv",
        stdout or stderr,
    )
    if returncode != 0:
        return {
            "status": "failed",
            "tool": "ncu",
            "phase": phase,
            "exit_code": returncode,
            "reason": (stderr or stdout).strip()[:500],
            "artifact_path": raw_ref,
        }

    summary = parse_ncu_csv(stdout)
    json_ref = artifacts.write_json(run_id, f"nsight/{phase}_ncu.json", summary)
    return {
        "status": "ok",
        "tool": "ncu",
        "phase": phase,
        "summary": summary,
        "artifact_path": json_ref,
        "raw_artifact_path": raw_ref,
        "source_mode": "live",
    }


def profile_nsight_pair(
    *,
    run_id: str,
    phase: str,
    cwd: Path,
    command: str | None,
    policy: PathPolicy,
    artifacts: FileArtifactStore,
    settings: Settings,
    mode: LayerMode,
    target_argv: list[str] | None = None,
) -> dict[str, Any]:
    """Run both ``nsys`` and ``ncu`` for a single execution phase."""
    nsys_result = run_nsys(
        run_id=run_id,
        phase=phase,
        cwd=cwd,
        command=command,
        policy=policy,
        artifacts=artifacts,
        settings=settings,
        mode=mode,
        target_argv=target_argv,
    )
    ncu_result = run_ncu(
        run_id=run_id,
        phase=phase,
        cwd=cwd,
        command=command,
        policy=policy,
        artifacts=artifacts,
        settings=settings,
        mode=mode,
        target_argv=target_argv,
    )
    return {"nsys": nsys_result, "ncu": ncu_result}


__all__ = [
    "find_nsight_binary",
    "parse_ncu_csv",
    "parse_nsys_stats_csv",
    "parse_nsys_text_summary",
    "profile_nsight_pair",
    "run_ncu",
    "run_nsys",
]
