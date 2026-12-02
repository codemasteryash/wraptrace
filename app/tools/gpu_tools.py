"""GPU, profiler and benchmark tools.

Live mode measures the machine it runs on. When no GPU is present the tool
reports ``unavailable`` — it does not invent numbers. Fixture mode replays a
recording and raises if the recording is missing.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config.providers import LayerMode
from app.evidence.profile_db import ProfileDatabase
from app.models.errors import FixtureMiss
from app.tools.cuda_runner import compile_cuda_source, detect_cuda_target, run_cuda_binary
from app.tools.nsight import profile_nsight_pair
from app.tools.registry import ToolDeps, ToolRegistry

GPU_AGENT = "gpu_specialist"
_SMI_FIELDS = "name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _nvidia_smi() -> dict[str, Any] | None:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    try:
        completed = subprocess.run(
            [executable, f"--query-gpu={_SMI_FIELDS}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if completed.returncode != 0 or not completed.stdout.strip():
        return None

    first = completed.stdout.strip().splitlines()[0]
    parts = [part.strip() for part in first.split(",")]
    if len(parts) < 6:
        return None

    def _number(raw: str) -> float | None:
        try:
            return float(raw)
        except ValueError:
            return None

    return {
        "gpu": parts[0],
        "gpu_memory_used_mb": _number(parts[1]),
        "gpu_memory_total_mb": _number(parts[2]),
        "gpu_utilization_percent": _number(parts[3]),
        "temperature_c": _number(parts[4]),
        "power_draw_w": _number(parts[5]),
    }


def _load_fixture(deps: ToolDeps, run_id: str, name: str) -> dict[str, Any]:
    path = deps.fixture_run_file(run_id, name)
    if not path.is_file():
        raise FixtureMiss(f"gpu_tools.{name}", f"run={run_id}", [str(path)])
    return json.loads(path.read_text(encoding="utf-8"))


def register_gpu_tools(registry: ToolRegistry, deps: ToolDeps) -> None:
    def collect_gpu_telemetry(run_id: str) -> dict[str, Any]:
        """Collect GPU utilisation, memory and temperature for a run."""
        if deps.tools_mode is LayerMode.FIXTURE:
            payload = _load_fixture(deps, run_id, "gpu.json")
            payload["status"] = "ok"
            payload["source"] = "fixture"
            return payload

        reading = _nvidia_smi()
        if reading is None:
            return {
                "status": "unavailable",
                "reason": "nvidia-smi is not available on this host",
                "run_id": run_id,
            }
        reading.update({"status": "ok", "run_id": run_id, "observed_at": _now(), "source": "nvidia-smi"})
        return reading

    def capture_profiler_trace(
        run_id: str, duration_s: float = 2.0, interval_s: float = 0.2
    ) -> dict[str, Any]:
        """Sample GPU utilisation over a short window to expose idle periods."""
        if deps.tools_mode is LayerMode.FIXTURE:
            payload = _load_fixture(deps, run_id, "profile.json")
            payload["status"] = "ok"
            payload["source"] = "fixture"
            return payload

        duration_s = max(0.5, min(duration_s, 10.0))
        interval_s = max(0.05, min(interval_s, 1.0))

        samples: list[dict[str, Any]] = []
        started = time.monotonic()
        while True:
            elapsed = time.monotonic() - started
            if elapsed >= duration_s:
                break
            reading = _nvidia_smi()
            if reading is None:
                return {"status": "unavailable", "reason": "nvidia-smi is not available on this host"}
            samples.append(
                {
                    "t_ms": round(elapsed * 1000),
                    "utilization_percent": reading["gpu_utilization_percent"],
                    "memory_used_mb": reading["gpu_memory_used_mb"],
                }
            )
            time.sleep(interval_s)

        util = [s["utilization_percent"] for s in samples if s["utilization_percent"] is not None]
        idle = [u for u in util if u < 20]
        summary = {
            "samples": len(samples),
            "mean_utilization_percent": round(sum(util) / len(util), 2) if util else None,
            "idle_fraction": round(len(idle) / len(util), 3) if util else None,
            "max_utilization_percent": max(util) if util else None,
        }
        artifact = deps.artifacts.write_json(run_id, "profile.json", {"samples": samples, "summary": summary})
        return {
            "status": "ok",
            "run_id": run_id,
            "summary": summary,
            "artifact_path": artifact,
            "source": "nvidia-smi-sampler",
        }

    def run_training_benchmark(run_id: str, max_steps: int = 5) -> dict[str, Any]:
        """Run the configured training command or standalone CUDA source."""
        if deps.tools_mode is LayerMode.FIXTURE:
            payload = _load_fixture(deps, run_id, "benchmark.json")
            payload["status"] = "ok"
            payload["source"] = "fixture"
            return payload

        cuda_source = detect_cuda_target(
            deps.repo_root,
            training_command=deps.training_command,
        )
        if cuda_source is not None:
            deps.policy.require_existing(cuda_source)
            ext = ".exe" if sys.platform == "win32" else ""
            out_bin = Path(deps.artifacts.path_for(f"{run_id}/bin/current{ext}"))
            compiled = compile_cuda_source(
                cuda_source,
                out_bin,
                cwd=deps.repo_root,
                timeout_s=deps.settings.verifier_timeout_s,
            )
            if not compiled.get("ok"):
                return {
                    "status": "failed",
                    "run_id": run_id,
                    "exit_code": compiled.get("returncode", -1),
                    "metrics": None,
                    "cuda_source": cuda_source,
                    "stdout_tail": compiled.get("stdout", "")[-2000:],
                    "stderr_tail": compiled.get("stderr", "")[-2000:],
                    "reason": compiled.get("reason", "nvcc compilation failed"),
                    "source": "nvcc",
                }
            ran = run_cuda_binary(
                Path(compiled["binary_path"]),
                cwd=deps.repo_root,
                timeout_s=deps.settings.verifier_timeout_s,
            )
            cuda_metrics = ran.get("metrics")
            cuda_artifact_path = (
                deps.artifacts.write_json(run_id, "metrics.json", cuda_metrics)
                if isinstance(cuda_metrics, dict)
                else None
            )
            if isinstance(cuda_metrics, dict):
                latest_path = deps.repo_root / "runs" / "latest" / "metrics.json"
                latest_path.parent.mkdir(parents=True, exist_ok=True)
                latest_path.write_text(json.dumps(cuda_metrics, indent=2), encoding="utf-8")
            return {
                "status": ran.get("status", "failed"),
                "run_id": run_id,
                "exit_code": ran.get("exit_code", -1),
                "elapsed_s": ran.get("elapsed_s", 0.0),
                "metrics": cuda_metrics,
                "artifact_path": cuda_artifact_path,
                "cuda_source": cuda_source,
                "binary_path": compiled["binary_path"],
                "stdout_tail": ran.get("stdout", "")[-2000:],
                "stderr_tail": ran.get("stderr", "")[-2000:],
                "reason": ran.get("reason"),
                "source": "cuda-binary",
            }

        if not deps.training_command:
            return {"status": "unavailable", "reason": "no training command was supplied for this run"}

        from app.tools.policy import PathPolicy

        PathPolicy.validate_command(deps.training_command)
        tokens = PathPolicy.command_argv(deps.training_command)
        # The allowlist constrains the shape; the path policy constrains the
        # target. Without this, ``python ../../elsewhere/script.py`` would pass
        # the regex and run code outside the repository under investigation.
        deps.policy.require_existing(tokens[1])
        # Use the interpreter running WarpTrace, not whatever ``python`` resolves
        # to on PATH. The allowlist has already constrained the script and args.
        argv = [sys.executable, *tokens[1:]]
        env = os.environ.copy()
        env["WARTRACE_MAX_STEPS"] = str(max(1, min(max_steps, 50)))

        started = time.monotonic()
        try:
            completed = subprocess.run(
                argv,
                cwd=str(deps.repo_root),
                capture_output=True,
                text=True,
                timeout=deps.settings.verifier_timeout_s,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "run_id": run_id, "reason": "benchmark exceeded the time budget"}

        elapsed = round(time.monotonic() - started, 2)
        metrics_path = deps.repo_root / "runs" / "latest" / "metrics.json"
        metrics: dict[str, Any] | None = None
        artifact_path: str | None = None
        if metrics_path.is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            artifact_path = deps.artifacts.write_json(run_id, "metrics.json", metrics)

        return {
            "status": "ok" if completed.returncode == 0 else "failed",
            "run_id": run_id,
            "exit_code": completed.returncode,
            "elapsed_s": elapsed,
            "metrics": metrics,
            "artifact_path": artifact_path,
            "stdout_tail": completed.stdout[-2000:],
            "stderr_tail": completed.stderr[-2000:],
            "source": "subprocess",
        }

    _ALLOWED_OVERRIDES = {
        "batch_size": (int,),
        "num_workers": (int,),
        "learning_rate": (int, float),
        "hidden_dim": (int,),
        "pin_memory": (bool,),
        "precision": (str,),
    }

    def benchmark_config_override(
        run_id: str,
        overrides: dict[str, Any],
        max_steps: int = 20,
    ) -> dict[str, Any]:
        """Run a counterfactual configuration without modifying the repository.

        This is the discriminating experiment the debate can request: change one
        or two knobs in a temporary config under ``artifacts/``, run the same
        script, and compare. The repository is never written to.
        """
        if not isinstance(overrides, dict) or not overrides:
            return {"status": "invalid", "reason": "overrides must be a non-empty object"}

        for key, value in overrides.items():
            allowed = _ALLOWED_OVERRIDES.get(key)
            if allowed is None:
                return {"status": "invalid", "reason": f"override key not permitted: {key}"}
            if isinstance(value, bool) and bool not in allowed:
                return {"status": "invalid", "reason": f"override {key} must be numeric"}
            if not isinstance(value, allowed):
                return {"status": "invalid", "reason": f"override {key} has invalid type"}
            if isinstance(value, str) and ("\n" in value or len(value) > 32):
                return {"status": "invalid", "reason": f"override {key} is not a safe scalar"}

        slug = "_".join(f"{key}_{value}" for key, value in sorted(overrides.items()))

        if deps.tools_mode is LayerMode.FIXTURE:
            payload = _load_fixture(deps, run_id, f"experiment_{slug}.json")
            payload["status"] = "ok"
            payload["source"] = "fixture"
            payload["overrides"] = overrides
            return payload

        import yaml

        config_path = deps.repo_root / "configs" / "train.yaml"
        if not config_path.is_file():
            return {"status": "unavailable", "reason": "configs/train.yaml is missing"}
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        config.update(overrides)

        override_ref = deps.artifacts.write_text(
            run_id, f"override_{slug}.yaml", yaml.safe_dump(config, sort_keys=True)
        )
        out_ref = f"{run_id}/experiment_{slug}.json"
        out_path = deps.artifacts.path_for(out_ref)

        argv = [
            sys.executable,
            "train.py",
            "--config",
            deps.artifacts.path_for(override_ref),
            "--max-steps",
            str(max(1, min(max_steps, 50))),
            "--out",
            out_path,
        ]

        started = time.monotonic()
        try:
            completed = subprocess.run(
                argv,
                cwd=str(deps.repo_root),
                capture_output=True,
                text=True,
                timeout=deps.settings.verifier_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "run_id": run_id, "overrides": overrides}

        elapsed = round(time.monotonic() - started, 2)
        metrics: dict[str, Any] | None = None
        if Path(out_path).is_file():
            metrics = json.loads(Path(out_path).read_text(encoding="utf-8"))

        return {
            "status": "ok" if completed.returncode == 0 else "failed",
            "run_id": run_id,
            "overrides": overrides,
            "exit_code": completed.returncode,
            "elapsed_s": elapsed,
            "metrics": metrics,
            "artifact_path": out_ref,
            "config_path": override_ref,
            "command": argv,
            "stdout_tail": completed.stdout[-1000:],
            "stderr_tail": completed.stderr[-1000:],
            "source": "subprocess",
        }

    def run_nsight_profiling(run_id: str, phase: str = "current") -> dict[str, Any]:
        """Run Nsight Systems (nsys) and Nsight Compute (ncu) on the repository command."""
        target_argv: list[str] | None = None
        if deps.tools_mode is LayerMode.LIVE:
            cuda_source = detect_cuda_target(
                deps.repo_root,
                training_command=deps.training_command,
            )
            if cuda_source is not None:
                ext = ".exe" if sys.platform == "win32" else ""
                bin_path = Path(deps.artifacts.path_for(f"{run_id}/bin/{phase}{ext}"))
                if not bin_path.is_file():
                    compiled = compile_cuda_source(
                        cuda_source,
                        bin_path,
                        cwd=deps.repo_root,
                        timeout_s=deps.settings.verifier_timeout_s,
                    )
                    if compiled.get("ok") and compiled.get("binary_path"):
                        bin_path = Path(compiled["binary_path"])
                if bin_path.is_file():
                    target_argv = [str(bin_path)]

        pair = profile_nsight_pair(
            run_id=run_id,
            phase=phase,
            cwd=deps.repo_root,
            command=deps.training_command,
            policy=deps.policy,
            artifacts=deps.artifacts,
            settings=deps.settings,
            mode=deps.tools_mode,
            target_argv=target_argv,
        )
        ok = pair["nsys"].get("status") == "ok" or pair["ncu"].get("status") == "ok"
        return {
            "status": "ok" if ok else "unavailable",
            "run_id": run_id,
            "phase": phase,
            "nsys": pair["nsys"],
            "ncu": pair["ncu"],
            "reason": (
                None
                if ok
                else f"nsys: {pair['nsys'].get('reason')}; ncu: {pair['ncu'].get('reason')}"
            ),
            "source": deps.tools_mode.value,
        }

    def query_profile_history(limit: int = 5) -> dict[str, Any]:
        """Read recent profiling runs (metrics, nsys, ncu) from the SQL profile database."""
        db = ProfileDatabase(deps.settings.profile_db)
        rows = db.latest_profiles(repo_root=deps.repo_root, limit=max(1, min(limit, 20)))
        if not rows:
            rows = db.latest_profiles(limit=max(1, min(limit, 20)))
        return {
            "status": "ok" if rows else "unavailable",
            "count": len(rows),
            "profiles": rows,
            "reason": None if rows else "no prior profiling runs are stored in the SQL database",
            "source": "sqlite",
        }

    registry.add(
        name="collect_gpu_telemetry",
        description="Collect current GPU utilisation, memory and temperature.",
        fn=collect_gpu_telemetry,
        permission_level=1,
        agents=(GPU_AGENT,),
    )
    registry.add(
        name="capture_profiler_trace",
        description="Sample GPU utilisation over a short window and report idle periods.",
        fn=capture_profiler_trace,
        permission_level=1,
        agents=(GPU_AGENT,),
    )
    registry.add(
        name="run_nsight_profiling",
        description="Profile the configured workload with Nsight Systems (nsys) and Nsight Compute (ncu).",
        fn=run_nsight_profiling,
        permission_level=1,
        agents=(GPU_AGENT,),
    )
    registry.add(
        name="query_profile_history",
        description="Query prior nsys, ncu, and benchmark records from the SQL profile database.",
        fn=query_profile_history,
        permission_level=1,
        agents=(GPU_AGENT,),
    )
    registry.add(
        name="run_training_benchmark",
        description="Run the configured training command for a bounded number of steps and collect metrics.",
        fn=run_training_benchmark,
        permission_level=1,
        agents=(GPU_AGENT,),
    )
    registry.add(
        name="benchmark_config_override",
        description=(
            "Run a counterfactual training configuration (one or two config overrides) "
            "without modifying the repository, and collect metrics."
        ),
        fn=benchmark_config_override,
        permission_level=1,
        agents=(GPU_AGENT,),
    )


__all__ = ["register_gpu_tools", "GPU_AGENT", "_nvidia_smi"]
