"""N07 — reproduce the incident.

The reproduction is a measurement, not a claim: it runs the configured training
command (bounded) and compares the result with the recorded baseline. In fixture
mode the measurement is replayed and stamped accordingly.
"""

from __future__ import annotations

import json
from typing import Any

from langgraph.runtime import Runtime

from app.graph.context import RunContext
from app.graph.state import WarpTraceState
from app.nodes.common import add_evidence, call_tool, evidence_snapshot, record_tool_result


def _load_baseline(ctx: RunContext) -> dict[str, Any] | None:
    path = ctx.repo_root / "runs" / "baseline" / "metrics.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def reproduce_incident(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    branches = (state.get("routing_decision") or {}).get("branches", [])
    if not branches:
        return {}

    result = call_tool(
        ctx,
        "run_training_benchmark",
        run_id=ctx.run_id,
        max_steps=ctx.settings.max_benchmark_steps,
    )
    result.pop("_event", None)
    record_tool_result(ctx, "run_training_benchmark", result)

    baseline = _load_baseline(ctx)
    comparison: dict[str, Any] = {}
    if baseline is not None:
        add_evidence(
            ctx,
            key="repro.baseline",
            kind="verification",
            source="baseline-metrics",
            summary=(
                f"baseline: {baseline.get('samples_per_second')} samples/s, "
                f"step {baseline.get('median_step_time_ms')} ms, "
                f"loader {baseline.get('dataloader_wait_ms')} ms"
            ),
            weight_class="measurement",
            detail=baseline,
            source_mode=ctx.modes.tools,
        )

    current = result.get("metrics") if isinstance(result.get("metrics"), dict) else None
    if current and baseline:
        current_sps = current.get("samples_per_second")
        baseline_sps = baseline.get("samples_per_second")
        if isinstance(current_sps, int | float) and isinstance(baseline_sps, int | float) and baseline_sps:
            ratio = round(float(current_sps) / float(baseline_sps), 4)
            comparison = {
                "current_samples_per_second": current_sps,
                "baseline_samples_per_second": baseline_sps,
                "throughput_ratio": ratio,
                "throughput_delta_pct": round((ratio - 1.0) * 100, 2),
                "regression_detected": ratio < 0.95,
                "current_loader_wait_ms": current.get("dataloader_wait_ms"),
                "baseline_loader_wait_ms": baseline.get("dataloader_wait_ms"),
            }

    reproduction = {
        "status": result.get("status", "unknown"),
        "run_id": ctx.run_id,
        "metrics": current,
        "comparison": comparison,
        "source_mode": ctx.modes.tools.value,
        "reason": result.get("reason"),
    }

    ctx.emit(
        "reproduce_incident",
        (
            f"throughput {comparison.get('throughput_delta_pct')}% vs baseline"
            if comparison
            else f"reproduction {reproduction['status']}"
        ),
        comparison=comparison,
    )

    return {
        "reproduction_result": reproduction,
        **evidence_snapshot(ctx),
    }


__all__ = ["reproduce_incident"]
