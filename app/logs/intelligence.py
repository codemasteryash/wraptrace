"""Cross-branch historical enrichment.

The retrieval branch runs in parallel with the log, GPU, training and source
branches. Only after the join does the pipeline know both the retrieved incidents
and the current measurements. This module is the deterministic join: it compares
metrics, measures structural template overlap, and re-ranks the historical set
before the specialists see it.
"""

from __future__ import annotations

from typing import Any

from app.graph.context import RunContext
from app.logs.grouping import structural_overlap
from app.logs.index import HistoricalIndex, compare_metrics
from app.nodes.common import add_evidence


def _current_metrics(state: dict[str, Any]) -> dict[str, Any]:
    reproduction = state.get("reproduction_result") or {}
    metrics = reproduction.get("metrics") or {}
    current: dict[str, Any] = {}

    samples = metrics.get("samples_per_second")
    if isinstance(samples, int | float):
        current["samples_per_second"] = float(samples)

    peak = metrics.get("peak_vram_mb")
    if isinstance(peak, int | float):
        current["peak_vram_mb"] = float(peak)

    loss = metrics.get("loss")
    if isinstance(loss, list) and loss and isinstance(loss[-1], int | float):
        current["final_loss"] = float(loss[-1])

    accuracy = metrics.get("val_accuracy")
    if isinstance(accuracy, int | float):
        current["val_accuracy"] = float(accuracy)

    return current


def _rerank_normalized(value: Any) -> float:
    if not isinstance(value, int | float):
        return 0.0
    return max(0.0, min(1.0, (float(value) + 1.0) / 2.0))


def enrich_historical_intelligence(
    state: dict[str, Any],
    ctx: RunContext,
) -> dict[str, Any]:
    matches = list(state.get("historical_matches") or [])
    if not matches:
        return {}

    current_metrics = _current_metrics(state)
    current_templates = [
        str(group.get("template_hash"))
        for group in state.get("log_groups") or []
        if group.get("template_hash")
    ]

    try:
        index = HistoricalIndex(
            ctx.settings.history_index_db,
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
    except Exception as exc:  # noqa: BLE001 - enrichment is not a gate
        ctx.emit("debate_entry", f"historical enrichment skipped: {type(exc).__name__}")
        return {"errors": [{"node": "debate_entry", "error": f"historical enrichment: {exc}"}]}

    enriched: list[dict[str, Any]] = []
    structural_sets: list[dict[str, Any]] = []
    comparisons: dict[str, Any] = {}

    for match in matches:
        incident_id = str(match.get("incident_id", ""))
        groups = index.incident_groups(incident_id)
        overlap = structural_overlap(
            current_templates,
            [group["template_hash"] for group in groups],
        )
        comparison = compare_metrics(current_metrics, match.get("metrics") or {})
        semantic = float(match.get("similarity") or 0.0)
        rerank = _rerank_normalized(match.get("rerank_score"))
        metric_similarity = float(match.get("metric_similarity") or 0.0)
        score = 0.4 * semantic + 0.2 * rerank + 0.25 * overlap["containment"] + 0.15 * metric_similarity

        shared = set(current_templates) & {group["template_hash"] for group in groups}
        updated = {
            **match,
            "structural_overlap": overlap,
            "metric_comparison": comparison,
            "score": round(score, 4),
            "rank_components": {
                "semantic": round(semantic, 4),
                "rerank": round(rerank, 4),
                "structural": overlap["containment"],
                "metric": metric_similarity,
            },
            "log_group_matches": [group for group in groups if group["template_hash"] in shared][:5],
        }
        enriched.append(updated)
        structural_sets.append(
            {
                "incident_id": incident_id,
                "structural_overlap": overlap,
                "shared_templates": updated["log_group_matches"],
            }
        )
        comparisons[incident_id] = comparison

    enriched.sort(key=lambda item: (-float(item["score"]), str(item["incident_id"])))
    verified = [
        {
            "incident_id": item["incident_id"],
            "title": item.get("title"),
            "fix": item.get("fix"),
            "fix_verified": bool(item.get("fix_verified")),
            "score": item.get("score"),
            "metric_comparison": item.get("metric_comparison"),
        }
        for item in enriched
        if item.get("fix_verified") and item.get("fix")
    ]

    summary = (
        f"{len(current_templates)} current template(s) compared with {len(enriched)} historical run(s); "
        f"best structural containment "
        f"{structural_sets[0]['structural_overlap']['containment'] if structural_sets else 0:.2f}"
    )
    add_evidence(
        ctx,
        key="history.structural",
        kind="history",
        source="historical-log-index",
        summary=summary,
        weight_class="extraction",
        detail={
            "current_template_hashes": current_templates,
            "matches": structural_sets,
            "metric_comparison": comparisons,
            "verified_fixes": verified,
        },
        source_mode=ctx.sie.mode,
    )
    ctx.emit(
        "debate_entry",
        summary,
        matches=[item["incident_id"] for item in enriched],
        verified_fixes=len(verified),
    )

    return {
        "historical_matches": enriched,
        "historical_run_matches": enriched,
        "historical_log_groups": structural_sets,
        "historical_metric_comparison": comparisons,
        "historical_verified_fixes": verified,
        "historical_retrieval_scores": {
            "method": "semantic+rerank+structural+metric",
            "weights": {"semantic": 0.4, "rerank": 0.2, "structural": 0.25, "metric": 0.15},
            "current_metrics": current_metrics,
            "candidates": [
                {
                    "incident_id": item["incident_id"],
                    "score": item.get("score"),
                    "components": item.get("rank_components"),
                }
                for item in enriched
            ],
        },
    }


__all__ = ["enrich_historical_intelligence"]
