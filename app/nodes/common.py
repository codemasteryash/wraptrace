"""Shared node helpers.

Nodes are thin. They validate, call a port, record evidence, and return a state
slice. Anything that would make a node non-deterministic is pushed into a port or
a tool where it can be recorded and tested.
"""

from __future__ import annotations

import json
from typing import Any

from app.config.providers import LayerMode
from app.evidence.ledger import EvidenceLedger
from app.graph.context import RunContext


def add_evidence(
    ctx: RunContext,
    *,
    key: str,
    kind: str,
    source: str,
    summary: str,
    weight_class: str,
    detail: dict[str, Any] | None = None,
    artifact_path: str | None = None,
    git_sha: str | None = None,
    trusted: bool = True,
    source_mode: Any | None = None,
) -> dict[str, Any]:
    item = ctx.ledger.add(
        key=key,
        kind=kind,
        source=source,
        summary=summary,
        weight_class=weight_class,
        detail=detail,
        artifact_path=artifact_path,
        git_sha=git_sha,
        trusted=trusted,
        source_mode=source_mode,
    )
    ctx.emit("evidence", f"{item['evidence_id']} {summary}", key=key, weight=item["weight"])
    return item


def evidence_snapshot(ctx: RunContext) -> dict[str, Any]:
    return {"evidence_refs": ctx.ledger.all()}


def call_tool(ctx: RunContext, name: str, **kwargs: Any) -> dict[str, Any]:
    """Invoke a registry tool and record the event, success or failure."""
    try:
        payload = ctx.tools.invoke(name, **kwargs)
    except Exception as exc:  # noqa: BLE001 - tool failure is data, not a crash
        event = {
            "tool": name,
            "args": kwargs,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }
        ctx.emit("tool", f"{name} failed: {type(exc).__name__}", tool=name)
        return {"status": "error", "tool": name, "reason": str(exc), "_event": event}

    event = {
        "tool": name,
        "args": kwargs,
        "status": payload.get("status", "ok") if isinstance(payload, dict) else "ok",
    }
    ctx.emit("tool", f"{name} -> {event['status']}", tool=name)
    return {**payload, "_event": event}


def tool_evidence_key(tool_name: str, payload: dict[str, Any]) -> tuple[str, str, str]:
    """Map a tool result to (evidence key, kind, weight class).

    The mapping is explicit. A new tool without an entry here produces no
    evidence, which is visible in the catalogue rather than silently trusted.
    """
    if tool_name == "collect_gpu_telemetry":
        return "gpu.telemetry", "gpu", "measurement"
    if tool_name == "capture_profiler_trace":
        return "gpu.profile", "gpu", "measurement"
    if tool_name == "run_nsight_profiling":
        return "gpu.nsight", "gpu", "measurement"
    if tool_name == "query_profile_history":
        return "profile.history", "history", "extraction"
    if tool_name == "run_training_benchmark":
        return "repro.benchmark", "verification", "measurement"
    if tool_name == "benchmark_config_override":
        overrides = payload.get("overrides") or {}
        slug = "_".join(f"{k}_{v}" for k, v in sorted(overrides.items()))
        return f"experiment.{slug}", "verification", "measurement"
    if tool_name == "inspect_training_metrics":
        return "training.metrics", "training", "measurement"
    if tool_name == "detect_nan_inf":
        return "training.nan_scan", "training", "measurement"
    if tool_name == "inspect_validation_quality":
        return "training.validation", "training", "measurement"
    if tool_name == "inspect_git_history":
        return "code.git_history", "source", "repository"
    if tool_name == "get_git_diff":
        return "code.diff", "source", "repository"
    if tool_name == "inspect_existing_script":
        path = str(payload.get("path", ""))
        if path.endswith("configs/train.yaml"):
            return "code.config", "source", "repository"
        stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0] or "file"
        return f"code.file.{stem}", "source", "repository"
    return f"tool.{tool_name}", "tool", "extraction"


def summarise_tool_payload(tool_name: str, payload: dict[str, Any]) -> str:
    status = payload.get("status", "unknown")
    if status != "ok":
        return f"{tool_name} unavailable ({payload.get('reason', status)})"
    if tool_name == "collect_gpu_telemetry":
        return (
            f"GPU {payload.get('gpu', 'unknown')} at "
            f"{payload.get('gpu_utilization_percent')}% utilisation, "
            f"{payload.get('gpu_memory_used_mb')}/{payload.get('gpu_memory_total_mb')} MB"
        )
    if tool_name == "capture_profiler_trace":
        summary = payload.get("summary", {})
        return (
            f"profiler: mean {summary.get('mean_utilization_percent')}% utilisation, "
            f"idle fraction {summary.get('idle_fraction')}"
        )
    if tool_name == "run_nsight_profiling":
        nsys_status = (payload.get("nsys") or {}).get("status", "unavailable")
        ncu_status = (payload.get("ncu") or {}).get("status", "unavailable")
        return f"nsight ({payload.get('phase', 'current')}): nsys={nsys_status}, ncu={ncu_status}"
    if tool_name == "query_profile_history":
        return f"profile DB history: {payload.get('count', 0)} prior run(s)"
    if tool_name == "run_training_benchmark":
        metrics = payload.get("metrics") or {}
        timings = metrics.get("cuda_timings_ms")
        if isinstance(timings, dict) and timings:
            timing_str = ", ".join(f"{k}={v} ms" for k, v in timings.items())
            return (
                f"CUDA benchmark: {metrics.get('samples_per_second')} samples/s, "
                f"step {metrics.get('median_step_time_ms')} ms, "
                f"correct={metrics.get('cuda_correct')}; {timing_str}"
            )
        return (
            f"benchmark: {metrics.get('samples_per_second')} samples/s, "
            f"step {metrics.get('median_step_time_ms')} ms, "
            f"loader {metrics.get('dataloader_wait_ms')} ms"
        )
    if tool_name == "benchmark_config_override":
        metrics = payload.get("metrics") or {}
        return (
            f"counterfactual {payload.get('overrides')}: "
            f"{metrics.get('samples_per_second')} samples/s, "
            f"loader {metrics.get('dataloader_wait_ms')} ms"
        )
    if tool_name == "inspect_training_metrics":
        summary = payload.get("summary", {})
        return (
            f"metrics: {summary.get('samples_per_second')} samples/s, "
            f"loss {summary.get('loss_start')}->{summary.get('loss_end')}, "
            f"val acc {summary.get('val_accuracy')}"
        )
    if tool_name == "detect_nan_inf":
        return f"NaN/Inf scan: {'found' if payload.get('nan_or_inf') else 'none'}"
    if tool_name == "inspect_validation_quality":
        return f"validation: loss {payload.get('val_loss')}, accuracy {payload.get('val_accuracy')}"
    if tool_name == "inspect_git_history":
        return f"git history: {len(payload.get('commits', []))} commits, head {payload.get('head')}"
    if tool_name == "get_git_diff":
        return f"diff: {len(payload.get('files_changed', []))} files changed"
    if tool_name == "inspect_existing_script":
        return f"source: {payload.get('path')} ({payload.get('lines')} lines)"
    return f"{tool_name} ok"


def tool_source_mode(ctx: RunContext, tool_name: str) -> Any:
    """Provenance follows where the data actually came from.

    GPU/profiler/benchmark measurements follow the tool layer's mode. Git and
    source inspection read the real local repository in every mode, so their
    evidence is live even when the measurement layer is recorded.
    """
    source_tools = {
        "inspect_git_history",
        "get_git_diff",
        "inspect_existing_script",
        "resolve_repo_path",
    }
    return LayerMode.LIVE if tool_name in source_tools else ctx.modes.tools


def record_tool_result(
    ctx: RunContext,
    tool_name: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    key, kind, weight_class = tool_evidence_key(tool_name, payload)
    status = payload.get("status", "unknown")
    ok = status == "ok"
    return add_evidence(
        ctx,
        key=key,
        kind=kind,
        source=tool_name,
        summary=summarise_tool_payload(tool_name, payload),
        weight_class=weight_class if ok else "assertion",
        detail=payload,
        trusted=ok,
        source_mode=tool_source_mode(ctx, tool_name),
    )


def parse_tool_message(content: Any) -> dict[str, Any]:
    if isinstance(content, dict):
        return content
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return {"status": "error", "reason": "tool output was not JSON"}
        return (
            parsed
            if isinstance(parsed, dict)
            else {"status": "error", "reason": "tool output was not an object"}
        )
    return {"status": "error", "reason": f"unsupported tool output type {type(content)!r}"}


def ledger_for_replay(run_id: str, ctx: RunContext, existing: list[dict[str, Any]]) -> EvidenceLedger:
    """Rebuild a ledger after a checkpoint resume."""
    return EvidenceLedger(run_id, ctx.modes.sie, existing)
