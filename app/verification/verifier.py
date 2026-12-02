"""Deterministic verification.

Four gates, no model. A patch is accepted only when the existing script still
runs, outputs stay within tolerance, quality does not regress, and throughput
improves beyond the noise band.

Provenance is per gate. A gate that consumed recorded data is stamped ``fixture``
and can never contribute to a ``PASS``. A hard failure is still a ``REJECT`` in
either mode: a broken build is a fact, not an artefact of the recording.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from app.config.providers import LayerMode
from app.graph.context import RunContext
from app.models.schemas import GateResult, Verdict, VerificationResult


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _baseline(ctx: RunContext) -> dict[str, Any] | None:
    return _load_json(ctx.repo_root / "runs" / "baseline" / "metrics.json")


def _finite(values: Any) -> bool:
    if not isinstance(values, list):
        return True
    return all(isinstance(v, int | float) and math.isfinite(float(v)) for v in values)


def _run_training(
    ctx: RunContext, worktree: Path, name: str, max_steps: int
) -> tuple[dict[str, Any] | None, str]:
    out_ref = f"{ctx.run_id}/{name}"
    out_path = Path(ctx.artifacts.path_for(out_ref))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    argv = [
        sys.executable,
        "train.py",
        "--config",
        "configs/train.yaml",
        "--max-steps",
        str(max(1, max_steps)),
        "--out",
        str(out_path),
    ]
    started = time.monotonic()
    try:
        completed = subprocess.run(
            argv,
            cwd=str(worktree),
            capture_output=True,
            text=True,
            timeout=ctx.settings.verifier_timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, "training run exceeded the verifier time budget"

    elapsed = round(time.monotonic() - started, 2)
    if completed.returncode != 0:
        return None, f"training exited {completed.returncode}: {completed.stderr.strip()[:600]}"

    metrics = _load_json(out_path)
    if metrics is None:
        return None, f"training produced no metrics at {out_ref}"
    metrics["_elapsed_s"] = elapsed
    return metrics, ""


def _patched_metrics(
    ctx: RunContext, worktree: Path
) -> tuple[dict[str, Any] | None, LayerMode, str, str | None]:
    """Return (metrics, provenance, detail, artifact_path)."""
    if ctx.modes.tools is LayerMode.FIXTURE:
        path = ctx.settings.fixture_root / "runs" / ctx.run_id / "verify.json"
        payload = _load_json(path)
        if payload is None:
            return None, LayerMode.FIXTURE, f"missing verification fixture: {path}", None
        return payload, LayerMode.FIXTURE, "verification metrics replayed from fixture", str(path)

    metrics, error = _run_training(ctx, worktree, "verify_metrics.json", ctx.settings.max_benchmark_steps)
    if metrics is None:
        return None, LayerMode.LIVE, error, None
    return (
        metrics,
        LayerMode.LIVE,
        "verification metrics measured from the patched worktree",
        f"{ctx.run_id}/verify_metrics.json",
    )


def build_gate(ctx: RunContext, worktree: Path) -> GateResult:
    config_path = worktree / "configs" / "train.yaml"
    if not config_path.is_file():
        return GateResult(
            gate="build",
            passed=False,
            detail="configs/train.yaml is missing from the patched worktree",
            source_mode="live",
        )

    try:
        yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return GateResult(
            gate="build",
            passed=False,
            detail=f"config does not parse: {exc}",
            source_mode="live",
        )

    completed = subprocess.run(
        [sys.executable, "-m", "py_compile", "train.py"],
        cwd=str(worktree),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return GateResult(
        gate="build",
        passed=completed.returncode == 0,
        detail=(
            "script compiles and config parses"
            if completed.returncode == 0
            else completed.stderr.strip()[:600]
        ),
        source_mode="live",
        metrics={"exit_code": completed.returncode},
    )


def correctness_gate(
    ctx: RunContext, worktree: Path, baseline: dict[str, Any] | None
) -> tuple[GateResult, dict[str, Any] | None]:
    patched, mode, detail, artifact = _patched_metrics(ctx, worktree)
    if patched is None:
        return (
            GateResult(
                gate="correctness",
                passed=False,
                detail=detail,
                source_mode=mode.value,
                artifact_path=artifact,
            ),
            None,
        )

    if baseline is None:
        return (
            GateResult(
                gate="correctness",
                passed=False,
                detail="baseline metrics are missing; correctness cannot be established",
                source_mode=mode.value,
                artifact_path=artifact,
            ),
            patched,
        )

    patched_loss = (patched.get("loss") or [None])[-1]
    baseline_loss = (baseline.get("loss") or [None])[-1]
    tolerance = ctx.settings.correctness_tolerance

    finite = _finite(patched.get("loss")) and _finite(patched.get("grad_norm"))
    within = (
        isinstance(patched_loss, int | float)
        and isinstance(baseline_loss, int | float)
        and abs(float(patched_loss) - float(baseline_loss)) <= tolerance
    )

    return (
        GateResult(
            gate="correctness",
            passed=bool(finite and within),
            detail=(
                f"final loss {patched_loss} vs baseline {baseline_loss} "
                f"(tolerance {tolerance}); finite={finite}"
            ),
            source_mode=mode.value,
            artifact_path=artifact,
            metrics={"patched_loss": patched_loss, "baseline_loss": baseline_loss, "finite": finite},
        ),
        patched,
    )


def quality_gate(
    ctx: RunContext, patched: dict[str, Any] | None, baseline: dict[str, Any] | None, mode: LayerMode
) -> GateResult:
    if patched is None or baseline is None:
        return GateResult(
            gate="quality",
            passed=False,
            detail="validation metrics are unavailable",
            source_mode=mode.value,
        )

    patched_acc = patched.get("val_accuracy")
    baseline_acc = baseline.get("val_accuracy")
    patched_loss = patched.get("val_loss")
    baseline_loss = baseline.get("val_loss")
    tolerance = ctx.settings.quality_regression_tolerance

    accuracy_ok = (
        isinstance(patched_acc, int | float)
        and isinstance(baseline_acc, int | float)
        and float(patched_acc) >= float(baseline_acc) - tolerance
    )
    loss_ok = (
        isinstance(patched_loss, int | float)
        and isinstance(baseline_loss, int | float)
        and float(patched_loss) <= float(baseline_loss) + tolerance
    )

    return GateResult(
        gate="quality",
        passed=bool(accuracy_ok and loss_ok),
        detail=(
            f"val accuracy {patched_acc} vs {baseline_acc}; "
            f"val loss {patched_loss} vs {baseline_loss} (tolerance {tolerance})"
        ),
        source_mode=mode.value,
        metrics={
            "patched_val_accuracy": patched_acc,
            "baseline_val_accuracy": baseline_acc,
            "patched_val_loss": patched_loss,
            "baseline_val_loss": baseline_loss,
        },
    )


def _positive_float(value: Any) -> float | None:
    """Return a strictly positive number, or None.

    ``bool`` is an ``int`` in Python; a JSON ``true`` must not become a
    throughput measurement.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if number > 0 else None


def performance_gate(
    ctx: RunContext,
    patched: dict[str, Any] | None,
    baseline: dict[str, Any] | None,
    current: dict[str, Any] | None,
    mode: LayerMode,
) -> GateResult:
    if patched is None or baseline is None or current is None:
        return GateResult(
            gate="performance",
            passed=False,
            detail="throughput measurements are unavailable",
            source_mode=mode.value,
        )

    patched_sps = _positive_float(patched.get("samples_per_second"))
    baseline_sps = _positive_float(baseline.get("samples_per_second"))
    current_sps = _positive_float(current.get("samples_per_second"))

    if patched_sps is None or baseline_sps is None or current_sps is None:
        return GateResult(
            gate="performance",
            passed=False,
            detail="samples_per_second is missing or non-positive",
            source_mode=mode.value,
        )

    improvement = patched_sps / current_sps - 1.0
    noise_band = max(ctx.settings.performance_min_improvement, 0.02)
    not_regressed = patched_sps >= baseline_sps * (1.0 - 0.02)
    improved = improvement >= noise_band

    noisy = not_regressed and 0.0 < improvement < noise_band

    return GateResult(
        gate="performance",
        passed=bool(not_regressed and improved),
        detail=(
            f"patched {patched_sps:.2f} samples/s vs current {current_sps:.2f} "
            f"(+{improvement * 100:.1f}%) and baseline {baseline_sps:.2f}; "
            f"noise band {noise_band * 100:.1f}%"
        ),
        source_mode=mode.value,
        metrics={
            "patched_samples_per_second": patched_sps,
            "current_samples_per_second": current_sps,
            "baseline_samples_per_second": baseline_sps,
            "improvement_pct": round(improvement * 100, 2),
            "noise_band_pct": round(noise_band * 100, 2),
            "noisy": noisy,
        },
    )


def decide(gates: list[GateResult]) -> tuple[Verdict, bool]:
    """Return (verdict, blocked_by_fixture).

    Hard failures win over provenance: a patch that breaks the build is rejected
    even when the performance data is recorded. Fixture evidence can never
    produce PASS, and a noisy result is inconclusive rather than a win.
    """
    hard_failures = [
        gate for gate in gates if gate.mandatory and not gate.passed and not gate.metrics.get("noisy")
    ]
    if hard_failures:
        return "REJECT", False

    fixture_block = any(gate.mandatory and gate.source_mode == "fixture" for gate in gates)
    noisy_block = any(gate.mandatory and not gate.passed and gate.metrics.get("noisy") for gate in gates)
    if fixture_block or noisy_block:
        return "INCONCLUSIVE", fixture_block
    return "PASS", False


_CATEGORY_BY_GATE = {
    "build": "BUILD_FAILURE",
    "correctness": "CORRECTNESS_FAILURE",
    "quality": "QUALITY_REGRESSION",
    "performance": "PERFORMANCE_REGRESSION",
}


def classify_failure(
    gates: list[GateResult], verdict: Verdict, blocked: bool
) -> tuple[str | None, list[str]]:
    """Map a failed gate to a repairable failure category.

    The category is what the retry router acts on. It is derived from the gate that
    actually failed, not from prose in the verification reason, so a retry can
    target the right repair instruction.
    """
    failed = [gate.gate for gate in gates if gate.mandatory and not gate.passed]
    if verdict == "PASS":
        return None, failed
    if verdict == "INCONCLUSIVE":
        return "FIXTURE_BLOCKED" if blocked else "INCONCLUSIVE", failed
    for gate in failed:
        category = _CATEGORY_BY_GATE.get(gate)
        if category:
            return category, failed
    return "UNKNOWN", failed


def _evidence_refs(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    refs = state.get("evidence_refs")
    return [item for item in refs if isinstance(item, dict)] if isinstance(refs, list) else []


def run_verification(
    ctx: RunContext,
    worktree: Path,
    state: Mapping[str, Any],
) -> VerificationResult:
    baseline = _baseline(ctx)
    current = (state.get("reproduction_result") or {}).get("metrics")

    build = build_gate(ctx, worktree)
    correctness, patched = correctness_gate(ctx, worktree, baseline)
    mode = LayerMode(correctness.source_mode)
    quality = quality_gate(ctx, patched, baseline, mode)
    performance = performance_gate(ctx, patched, baseline, current, mode)

    gates = [build, correctness, quality, performance]
    verdict, blocked = decide(gates)
    category, failed_gates = classify_failure(gates, verdict, blocked)
    failure_evidence_ids = [
        str(item.get("evidence_id"))
        for item in _evidence_refs(state)
        if str(item.get("key", "")).startswith("verify.")
        and not bool(item.get("trusted", True))
        and item.get("evidence_id")
    ]

    reason = {
        "PASS": "all mandatory gates passed with live evidence",
        "REJECT": "at least one mandatory gate failed",
        "INCONCLUSIVE": (
            "mandatory gates consumed recorded evidence"
            if blocked
            else "the performance difference is within the noise band"
        ),
    }[verdict]

    return VerificationResult(
        status=verdict,
        gates=gates,
        reason=reason,
        blocked_by_fixture=blocked,
        failure_category=category,
        failed_gates=failed_gates,
        failure_evidence_ids=failure_evidence_ids,
    )


__all__ = [
    "run_verification",
    "build_gate",
    "correctness_gate",
    "quality_gate",
    "performance_gate",
    "decide",
]
