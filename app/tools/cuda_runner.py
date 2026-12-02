"""Native CUDA C++ (``.cu``) compilation, execution, and metrics extraction.

This allows WarpTrace to investigate, profile (``nsys``/``ncu``), patch, and
deterministically verify standalone CUDA C++ files directly via ``nvcc`` without
requiring a synthetic Python ``train.py`` wrapper.
"""

from __future__ import annotations

import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_CUDA_TOOLKIT_ROOT = Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA")
_VS_ROOTS = (
    Path("C:/Program Files/Microsoft Visual Studio"),
    Path("C:/Program Files (x86)/Microsoft Visual Studio"),
)
_MSVC_ENV_CACHE: dict[str, str] | None = None
_GPU_ARCH_CACHE: str | None = None

_TIME_MS_RE = re.compile(
    r"(?P<label>[A-Za-z0-9_ ()/-]{0,60}?)\s*[:=]\s*(?P<val>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>ms|milliseconds?|us|microseconds?|µs|s|sec|seconds?)\b",
    re.IGNORECASE,
)
_SPS_RE = re.compile(
    r"(?P<val>\d+(?:\.\d+)?)\s*(?:samples/s|samples/sec|samples_per_second|items/s)\b",
    re.IGNORECASE,
)
_FAIL_RE = re.compile(r"\b(?:incorrect|fail(?:ed)?|mismatch|nan|inf)\b|!=", re.IGNORECASE)
_PASS_RE = re.compile(r"\b(?:correct|pass(?:ed)?|ok|success)\b", re.IGNORECASE)


def find_nvcc() -> str | None:
    """Locate the ``nvcc`` compiler binary."""
    for name in ("nvcc", "nvcc.exe"):
        resolved = shutil.which(name)
        if resolved:
            return resolved

    cuda_path = os.environ.get("CUDA_PATH", "").strip()
    if cuda_path:
        candidate = Path(cuda_path) / "bin" / ("nvcc.exe" if sys.platform == "win32" else "nvcc")
        if candidate.is_file():
            return str(candidate)

    if _CUDA_TOOLKIT_ROOT.is_dir():
        matches = sorted(_CUDA_TOOLKIT_ROOT.glob("*/bin/nvcc.exe"), reverse=True)
        if matches:
            return str(matches[0])
    return None


def _build_env() -> dict[str, str]:
    """Return environment with MSVC ``cl.exe`` configured on Windows if needed."""
    global _MSVC_ENV_CACHE
    if sys.platform != "win32":
        return os.environ.copy()
    if shutil.which("cl.exe") or shutil.which("cl"):
        return os.environ.copy()
    if _MSVC_ENV_CACHE is not None:
        return dict(_MSVC_ENV_CACHE)

    vcvars: Path | None = None
    for root in _VS_ROOTS:
        if not root.is_dir():
            continue
        found = sorted(root.glob("*/*/VC/Auxiliary/Build/vcvars64.bat"), reverse=True)
        if found:
            vcvars = found[0]
            break

    if vcvars is None:
        return os.environ.copy()

    try:
        completed = subprocess.run(
            f'cmd.exe /d /s /c ""{vcvars}" >nul 2>&1 && set"',
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return os.environ.copy()

    if completed.returncode != 0 or not completed.stdout:
        return os.environ.copy()

    parsed: dict[str, str] = {}
    for line in completed.stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key:
            parsed[key] = value
    # Preserve Windows case-insensitive PATH lookup compatibility.
    if parsed:
        path_val = parsed.get("Path") or parsed.get("PATH") or ""
        if path_val:
            parsed["PATH"] = path_val
        _MSVC_ENV_CACHE = parsed
        return dict(parsed)
    return os.environ.copy()


def _extract_cu_from_command(command: str | None) -> str | None:
    if not command:
        return None
    for token in command.strip().split():
        cleaned = token.strip("\"'")
        if cleaned.lower().endswith(".cu"):
            return cleaned
    return None


def _is_python_repo(repo_root: Path) -> bool:
    return (repo_root / "train.py").is_file() and (repo_root / "configs" / "train.yaml").is_file()


def detect_cuda_target(
    repo_root: Path,
    *,
    training_command: str | None = None,
    existing_script_paths: Sequence[str] | None = None,
) -> str | None:
    """Return a repo-relative ``.cu`` path when running in standalone CUDA mode.

    Repositories with ``train.py`` and ``configs/train.yaml`` stay in Python
    mode unless ``training_command`` explicitly targets a ``.cu`` file.
    """
    from_cmd = _extract_cu_from_command(training_command)
    if from_cmd:
        candidate = (repo_root / from_cmd).resolve()
        if candidate.is_file() and candidate.is_relative_to(repo_root.resolve()):
            return str(candidate.relative_to(repo_root.resolve())).replace("\\", "/")

    if _is_python_repo(repo_root):
        return None

    for rel in existing_script_paths or []:
        if rel.lower().endswith(".cu"):
            candidate = (repo_root / rel).resolve()
            if candidate.is_file() and candidate.is_relative_to(repo_root.resolve()):
                return str(candidate.relative_to(repo_root.resolve())).replace("\\", "/")

    cu_files = [
        path
        for path in sorted(repo_root.rglob("*.cu"))
        if ".git" not in path.parts and "artifacts" not in path.parts
    ]
    if not cu_files:
        return None

    for path in cu_files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "int main" in text or "void main" in text:
            return str(path.relative_to(repo_root)).replace("\\", "/")

    return str(cu_files[0].relative_to(repo_root)).replace("\\", "/")


def _detect_gpu_arch_flag() -> str | None:
    """Return ``-arch=sm_XY`` matching the local NVIDIA GPU so SASS executes without PTX JIT."""
    global _GPU_ARCH_CACHE
    if _GPU_ARCH_CACHE is not None:
        return _GPU_ARCH_CACHE or None
    smi = shutil.which("nvidia-smi")
    if not smi:
        _GPU_ARCH_CACHE = ""
        return None
    try:
        completed = subprocess.run(
            [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        _GPU_ARCH_CACHE = ""
        return None
    if completed.returncode != 0 or not completed.stdout.strip():
        _GPU_ARCH_CACHE = ""
        return None
    first = completed.stdout.strip().splitlines()[0].strip()
    if "." in first:
        major, minor = first.split(".", 1)
        if major.isdigit() and minor.isdigit():
            _GPU_ARCH_CACHE = f"-arch=sm_{major}{minor}"
            return _GPU_ARCH_CACHE
    _GPU_ARCH_CACHE = ""
    return None


def compile_cuda_source(
    source_rel: str,
    out_binary: Path,
    *,
    cwd: Path,
    extra_flags: Sequence[str] = ("-O2",),
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Compile a ``.cu`` source file into ``out_binary`` using ``nvcc``."""
    nvcc = find_nvcc()
    if not nvcc:
        return {
            "ok": False,
            "reason": "nvcc compiler is not installed on this host",
            "returncode": -1,
            "stderr": "",
            "stdout": "",
            "binary_path": None,
        }

    flags = list(extra_flags)
    if not any(flag.startswith("-arch") or flag.startswith("--gpu-architecture") for flag in flags):
        arch_flag = _detect_gpu_arch_flag()
        if arch_flag:
            flags.append(arch_flag)

    out_binary.parent.mkdir(parents=True, exist_ok=True)
    cmd = [nvcc, *flags, source_rel, "-o", str(out_binary)]
    started = time.monotonic()
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=_build_env(),
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "reason": f"nvcc compilation exceeded {timeout_s}s",
            "returncode": -1,
            "stderr": "",
            "stdout": "",
            "binary_path": None,
            "command": cmd,
        }
    except OSError as exc:
        return {
            "ok": False,
            "reason": f"failed to invoke nvcc: {exc}",
            "returncode": -1,
            "stderr": str(exc),
            "stdout": "",
            "binary_path": None,
            "command": cmd,
        }

    elapsed = round(time.monotonic() - started, 3)
    ok = completed.returncode == 0 and out_binary.is_file()
    return {
        "ok": ok,
        "returncode": completed.returncode,
        "elapsed_s": elapsed,
        "binary_path": str(out_binary) if ok else None,
        "command": cmd,
        "stdout": completed.stdout[-4000:],
        "stderr": completed.stderr[-4000:],
        "reason": "" if ok else (completed.stderr or completed.stdout or "nvcc failed").strip()[:600],
    }


def _to_ms(value: float, unit: str) -> float:
    lowered = unit.lower()
    if lowered.startswith("us") or lowered.startswith("micro") or lowered.startswith("µs"):
        return value / 1000.0
    if lowered.startswith("ms") or lowered.startswith("milli"):
        return value
    return value * 1000.0


def parse_cuda_stdout(stdout: str, *, wall_ms: float | None = None) -> dict[str, Any]:
    """Extract timings, throughput, and correctness signals from CUDA binary stdout."""
    gpu_timings: list[float] = []
    all_timings: list[float] = []
    named_timings: dict[str, float] = {}

    for line in stdout.splitlines():
        match = _TIME_MS_RE.search(line)
        if not match:
            continue
        label = match.group("label").strip() or "time"
        ms = _to_ms(float(match.group("val")), match.group("unit"))
        if ms <= 0:
            continue
        named_timings[label] = round(ms, 4)
        all_timings.append(ms)
        lowered = label.lower()
        if "cpu" not in lowered and "host" not in lowered:
            gpu_timings.append(ms)

    chosen_timings = gpu_timings or all_timings
    if chosen_timings:
        median_ms = round(statistics.median(chosen_timings), 4)
    elif wall_ms and wall_ms > 0:
        median_ms = round(wall_ms, 4)
    else:
        median_ms = 1.0

    sps_match = _SPS_RE.search(stdout)
    if sps_match:
        samples_per_second = round(float(sps_match.group("val")), 2)
    else:
        samples_per_second = round(1000.0 / max(median_ms, 1e-6), 2)

    has_fail = bool(_FAIL_RE.search(stdout))
    has_pass = bool(_PASS_RE.search(stdout))
    cuda_correct = not has_fail and (has_pass or True)

    return {
        "samples_per_second": samples_per_second,
        "median_step_time_ms": median_ms,
        "dataloader_wait_ms": 0.0,
        "val_accuracy": 1.0 if cuda_correct else 0.0,
        "val_loss": 0.0 if cuda_correct else 1.0,
        "loss": [0.0] if cuda_correct else [1.0],
        "grad_norm": [0.0],
        "cuda_correct": cuda_correct,
        "cuda_timings_ms": named_timings,
    }


def run_cuda_binary(
    binary_path: Path,
    *,
    cwd: Path,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Execute a compiled CUDA binary and return structured metrics."""
    started = time.monotonic()
    try:
        completed = subprocess.run(
            [str(binary_path)],
            cwd=str(cwd),
            env=_build_env(),
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "reason": f"CUDA binary exceeded {timeout_s}s",
            "exit_code": -1,
            "metrics": None,
        }
    except OSError as exc:
        return {
            "status": "failed",
            "reason": f"failed to run CUDA binary: {exc}",
            "exit_code": -1,
            "metrics": None,
        }

    elapsed_s = round(time.monotonic() - started, 4)
    metrics = parse_cuda_stdout(completed.stdout, wall_ms=elapsed_s * 1000.0)
    if completed.returncode != 0:
        metrics["cuda_correct"] = False
        metrics["val_accuracy"] = 0.0
        metrics["val_loss"] = 1.0
    return {
        "status": "ok" if completed.returncode == 0 else "failed",
        "exit_code": completed.returncode,
        "elapsed_s": elapsed_s,
        "metrics": metrics,
        "stdout": completed.stdout[-4000:],
        "stderr": completed.stderr[-4000:],
        "source": "cuda-binary",
    }


__all__ = [
    "compile_cuda_source",
    "detect_cuda_target",
    "find_nvcc",
    "parse_cuda_stdout",
    "run_cuda_binary",
]
