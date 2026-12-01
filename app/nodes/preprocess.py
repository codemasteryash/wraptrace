"""N02 — preprocess and redact.

Redaction runs locally and unconditionally before any text reaches a model. The
sanitised body is written to artifacts; state holds only a reference and a
summary, so a checkpoint never contains a log body.
"""

from __future__ import annotations

from typing import Any

from langgraph.runtime import Runtime

from app.graph.context import RunContext
from app.graph.state import WarpTraceState
from app.nodes.common import add_evidence, evidence_snapshot

_MAX_LOG_CHARS = 40_000


def preprocess_logs(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    incident_text = state.get("incident_text", "")

    incident_outcome = ctx.sie.redact(incident_text)
    sanitized_incident = incident_outcome["text"]

    sanitized_log_ref: str | None = None
    log_summary: dict[str, Any] = {"provided": False}
    log_text = ""

    log_path = state.get("log_path")
    if log_path:
        try:
            resolved = ctx.policy.require_existing(log_path)
            raw = resolved.read_text(encoding="utf-8", errors="replace")[:_MAX_LOG_CHARS]
        except Exception as exc:  # noqa: BLE001
            log_summary = {"provided": True, "error": str(exc)}
        else:
            outcome = ctx.sie.redact(raw)
            log_text = outcome["text"]
            sanitized_log_ref = ctx.artifacts.write_text(ctx.run_id, "sanitized.log", log_text)
            log_summary = {
                "provided": True,
                "path": ctx.policy.relative(resolved),
                "lines": raw.count("\n") + 1,
                "redactions": outcome["items_redacted"],
                "artifact_path": sanitized_log_ref,
            }
            add_evidence(
                ctx,
                key="input.log",
                kind="extraction",
                source="training-log",
                summary=(
                    f"sanitized log {log_summary['path']}: {log_summary['lines']} lines, "
                    f"{log_summary['redactions']} redactions"
                ),
                weight_class="extraction",
                artifact_path=sanitized_log_ref,
                detail={"lines": log_summary["lines"], "redactions": log_summary["redactions"]},
            )

    summary = {
        "incident_redactions": incident_outcome["items_redacted"],
        "incident_spans": incident_outcome["redacted_spans"],
        "log": log_summary,
    }

    ctx.emit(
        "preprocess_logs",
        f"redacted {summary['incident_redactions']} span(s) in the incident text",
        log_provided=log_summary["provided"],
    )

    return {
        "incident_text_sanitized": sanitized_incident,
        "sanitized_log_ref": sanitized_log_ref,
        "redaction_summary": summary,
        "current_node": "preprocess_logs",
        **evidence_snapshot(ctx),
    }


__all__ = ["preprocess_logs"]
