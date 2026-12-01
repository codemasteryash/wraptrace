"""N06 — historical retrieval.

Retrieved fixes are evidence, not instructions. They are weighted at 1 and can
never become the agreed root cause without current-run measurements.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langgraph.runtime import Runtime

from app.graph.context import RunContext
from app.graph.state import WarpTraceState
from app.nodes.common import add_evidence, evidence_snapshot


def _history_path(ctx: RunContext) -> Path:
    return ctx.settings.fixture_root / "history" / "incidents.json"


def _query_text(state: WarpTraceState) -> str:
    fields = state.get("extracted_fields") or {}
    parts = [state.get("incident_text_sanitized") or state.get("incident_text") or ""]
    for key in ("symptoms", "components", "config_keys", "metrics"):
        values = fields.get(key) or []
        if isinstance(values, list):
            parts.extend(str(value) for value in values)
    return "\n".join(part for part in parts if part)


def retrieve_history(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    branches = (state.get("routing_decision") or {}).get("branches", [])
    if "HISTORICAL_SEARCH" not in branches:
        return {"historical_matches": []}

    path = _history_path(ctx)
    if not path.is_file():
        return {
            "historical_matches": [],
            "errors": [{"node": "retrieve_history", "error": f"history corpus missing: {path}"}],
        }

    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        return {"historical_matches": []}

    query = _query_text(state)
    query_vector = ctx.sie.encode(ctx.settings.sie_model_embedding, [{"id": "query", "text": query}])[0]

    candidates = []
    for record in records:
        text = f"{record.get('title', '')}\n{record.get('summary', '')}\n{record.get('root_cause', '')}"
        vector = ctx.sie.encode(
            ctx.settings.sie_model_embedding, [{"id": str(record.get("incident_id")), "text": text}]
        )[0]
        similarity = sum(a * b for a, b in zip(query_vector, vector, strict=True))
        candidates.append({**record, "similarity": round(similarity, 4)})

    candidates.sort(key=lambda item: item["similarity"], reverse=True)
    top = candidates[:3]

    reranked = ctx.sie.score(
        ctx.settings.sie_model_reranker,
        {"id": "query", "text": query},
        [
            {
                "id": str(item.get("incident_id")),
                "text": f"{item.get('title', '')} {item.get('root_cause', '')}",
            }
            for item in top
        ],
    )
    by_id = {entry["item_id"]: entry["score"] for entry in reranked}
    for item in top:
        item["rerank_score"] = round(float(by_id.get(str(item.get("incident_id")), 0.0)), 4)

    add_evidence(
        ctx,
        key="history.match",
        kind="history",
        source="incident-corpus",
        summary=(
            "historical matches: "
            + ", ".join(f"{item.get('incident_id')} ({item['similarity']:.2f})" for item in top)
        ),
        weight_class="extraction",
        detail={"matches": top},
        source_mode=ctx.sie.mode,
    )

    ctx.emit(
        "retrieve_history",
        f"{len(top)} historical incident(s) retrieved",
        matches=[item.get("incident_id") for item in top],
    )
    return {
        "historical_matches": top,
        **evidence_snapshot(ctx),
    }


__all__ = ["retrieve_history"]
