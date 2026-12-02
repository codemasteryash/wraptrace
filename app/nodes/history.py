"""N06 — historical retrieval.

Retrieved fixes are evidence, not instructions. They are weighted at 1 and can
never become the agreed root cause without current-run measurements.

The persistent index adds two signals to the original semantic lookup:

* structural overlap between the current log templates and a historical run;
* metric comparison once current measurements are available.

Semantic retrieval and reranking remain SIE calls. Structural and metric scoring
are deterministic, so the ranking is reproducible even in fixture mode.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langgraph.runtime import Runtime

from app.graph.context import RunContext
from app.graph.state import WarpTraceState
from app.logs.index import HistoricalIndex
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


def _empty() -> dict[str, Any]:
    return {
        "historical_matches": [],
        "historical_run_matches": [],
        "historical_log_groups": [],
        "historical_metric_comparison": {},
        "historical_verified_fixes": [],
        "historical_retrieval_scores": {},
    }


def _legacy_matches(ctx: RunContext, query: str, limit: int = 3) -> list[dict[str, Any]]:
    path = _history_path(ctx)
    if not path.is_file():
        return []
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        return []

    query_vector = ctx.sie.encode(ctx.settings.sie_model_embedding, [{"id": "query", "text": query}])[0]
    candidates = []
    for record in records:
        text = f"{record.get('title', '')}\n{record.get('summary', '')}\n{record.get('root_cause', '')}"
        vector = ctx.sie.encode(
            ctx.settings.sie_model_embedding,
            [{"id": str(record.get("incident_id")), "text": text}],
        )[0]
        similarity = sum(a * b for a, b in zip(query_vector, vector, strict=True))
        candidates.append({**record, "similarity": round(similarity, 4)})
    candidates.sort(key=lambda item: item["similarity"], reverse=True)
    return candidates[:limit]


def retrieve_history(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    branches = (state.get("routing_decision") or {}).get("branches", [])
    if "HISTORICAL_SEARCH" not in branches:
        return _empty()

    query = _query_text(state)
    limit = max(1, ctx.settings.historical_retrieval_limit)
    index_path = ctx.settings.history_index_db

    matches: list[dict[str, Any]] = []
    scores: dict[str, Any] = {}
    errors: list[dict[str, Any]] = []
    try:
        index = HistoricalIndex(
            index_path,
            ctx.settings.fixture_root / "history" / "incidents.json",
            ctx.settings.historical_logs_root,
        )
        index.ensure_seeded(
            embed=lambda items: ctx.sie.encode(ctx.settings.sie_model_embedding, items),
            embedding_model=ctx.settings.sie_model_embedding,
            max_files=ctx.settings.log_max_files,
            max_file_bytes=ctx.settings.log_max_file_bytes,
            max_total_bytes=ctx.settings.log_max_total_bytes,
            burst_max_lines=ctx.settings.log_burst_max_lines,
            burst_max_gap_s=ctx.settings.log_burst_max_gap_s,
            max_bursts=ctx.settings.log_max_bursts,
            max_groups=ctx.settings.log_group_max_groups,
        )
        query_vector = ctx.sie.encode(
            ctx.settings.sie_model_embedding,
            [{"id": "query", "text": query}],
        )[0]
        matches = index.retrieve(
            query_text=query,
            query_vector=query_vector,
            current_metrics={},
            current_templates=[],
            limit=limit,
            score=lambda q, items: ctx.sie.score(ctx.settings.sie_model_reranker, q, items),
        )
        scores = {
            "method": "semantic+structural+metric+rerank",
            "embedding_model": ctx.settings.sie_model_embedding,
            "reranker_model": ctx.settings.sie_model_reranker,
            "weights": {"semantic": 0.5, "structural": 0.3, "metric": 0.2},
            "candidates": [
                {
                    "incident_id": item["incident_id"],
                    "score": item.get("score"),
                    "similarity": item.get("similarity"),
                    "rerank_score": item.get("rerank_score"),
                    "components": item.get("rank_components"),
                }
                for item in matches
            ],
        }
    except Exception as exc:  # noqa: BLE001 - fall back to the recorded corpus
        errors.append({"node": "retrieve_history", "error": f"historical index failed: {exc}"})
        try:
            matches = _legacy_matches(ctx, query, limit)
            scores = {"method": "legacy-semantic", "candidates": matches}
        except Exception as legacy_exc:  # noqa: BLE001
            errors.append(
                {"node": "retrieve_history", "error": f"legacy retrieval failed: {legacy_exc}"}
            )

    if not matches:
        return {
            **_empty(),
            "errors": errors,
            "current_node": "retrieve_history",
        }

    for item in matches:
        item.setdefault("fix_verified", False)
        item.setdefault("metric_comparison", {})

    verified = [
        {
            "incident_id": item["incident_id"],
            "title": item.get("title"),
            "fix": item.get("fix"),
            "fix_verified": bool(item.get("fix_verified")),
            "score": item.get("score"),
            "metric_comparison": item.get("metric_comparison"),
        }
        for item in matches
        if item.get("fix_verified") and item.get("fix")
    ]

    add_evidence(
        ctx,
        key="history.match",
        kind="history",
        source="historical-incident-index",
        summary=(
            "historical matches: "
            + ", ".join(
                f"{item.get('incident_id')} ({float(item.get('score') or 0):.2f})"
                for item in matches
            )
        ),
        weight_class="extraction",
        detail={
            "matches": matches,
            "retrieval_scores": scores,
            "verified_fixes": verified,
            "errors": errors,
        },
        source_mode=ctx.sie.mode,
    )

    ctx.emit(
        "retrieve_history",
        f"{len(matches)} historical incident(s) retrieved",
        matches=[item.get("incident_id") for item in matches],
        verified_fixes=len(verified),
    )
    return {
        "historical_matches": matches,
        "historical_run_matches": matches,
        "historical_log_groups": [
            {
                "incident_id": item["incident_id"],
                "log_group_matches": item.get("log_group_matches", []),
                "structural_overlap": item.get("structural_overlap", {}),
            }
            for item in matches
        ],
        "historical_metric_comparison": {
            item["incident_id"]: item.get("metric_comparison", {}) for item in matches
        },
        "historical_verified_fixes": verified,
        "historical_retrieval_scores": scores,
        "errors": errors,
        "current_node": "retrieve_history",
        **evidence_snapshot(ctx),
    }


__all__ = ["retrieve_history"]
