"""N11x — deterministic log intelligence.

This node is a parallel diagnostic branch, not a new pipeline. It fetches the
current run's log files, segments them into bursts, collapses repeated templates,
extracts per-group facts with SIE (or a documented local fallback), and compares
the templates against the persistent historical corpus.

The state contract is intentionally summary-only: log bodies are written to
artifacts, and every evidence entry carries a reference rather than a payload.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from langgraph.runtime import Runtime

from app.graph.context import RunContext
from app.graph.state import WarpTraceState
from app.logs.extract import extract_group_facts
from app.logs.fetch import (
    fetch_log_directory,
    fetch_single_file,
    local_redactor,
    resolve_log_dir,
)
from app.logs.grouping import group_lines, structural_overlap
from app.logs.index import HistoricalIndex
from app.logs.segment import segment_bursts
from app.nodes.common import add_evidence, evidence_snapshot


def _roots(ctx: RunContext) -> list[Path]:
    return [
        ctx.repo_root.resolve(),
        ctx.settings.fixture_root.resolve(),
        ctx.settings.artifact_root.resolve(),
    ]


def _candidate_bases(ctx: RunContext) -> list[Path]:
    bases = [
        ctx.repo_root.resolve(),
        ctx.settings.fixture_root.resolve(),
        ctx.settings.fixture_root.parent.resolve(),
    ]
    ordered: list[Path] = []
    for base in bases:
        if base not in ordered:
            ordered.append(base)
    return ordered


def _source_mode(ctx: RunContext, path: Path) -> str:
    resolved = path.resolve()
    if resolved.is_relative_to(ctx.settings.fixture_root.resolve()):
        return "fixture"
    return "live"


def _artifact_name(path: str) -> str:
    digest = hashlib.sha256(path.encode("utf-8")).hexdigest()[:8]
    basename = path.replace("\\", "/").rsplit("/", 1)[-1] or "log.txt"
    return f"logs/{digest}-{basename}"


def _historical_index(ctx: RunContext) -> HistoricalIndex:
    return HistoricalIndex(
        ctx.settings.history_index_db,
        ctx.settings.fixture_root / "history" / "incidents.json",
        ctx.settings.historical_logs_root,
    )


def _seed_history(ctx: RunContext, index: HistoricalIndex) -> bool:
    return index.ensure_seeded(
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


def _empty_result(message: str = "no log directory supplied") -> dict[str, Any]:
    return {
        "current_run_log_files": [],
        "historical_run_log_files": [],
        "log_bursts": [],
        "burst_metadata": {"burst_count": 0, "line_count": 0, "provided": False},
        "log_groups": [],
        "group_statistics": {"group_count": 0, "line_count": 0, "provided": False},
        "novel_log_groups": [],
        "recurring_log_groups": [],
        "group_template_hashes": [],
        "log_group_extractions": [],
        "historical_log_groups": [],
        "log_artifacts": {},
    }


def analyze_logs(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    routing = state.get("routing_decision") or {}
    if routing.get("human_review"):
        return {}

    log_dir = state.get("log_dir")
    log_path = state.get("log_path")
    if not log_dir and not log_path:
        ctx.emit("analyze_logs", "no log directory supplied; log branch is a no-op")
        return {**_empty_result(), "evidence_refs": ctx.ledger.all()}

    roots = _roots(ctx)
    bases = _candidate_bases(ctx)
    errors: list[dict[str, Any]] = []
    fetched = None
    selected_path: Path | None = None
    try:
        if log_dir:
            selected_path = resolve_log_dir(log_dir, roots=roots, candidate_bases=bases)
            fetched = fetch_log_directory(
                selected_path,
                roots=roots,
                source="current",
                run_id=ctx.run_id,
                redact=local_redactor,
                max_files=ctx.settings.log_max_files,
                max_file_bytes=ctx.settings.log_max_file_bytes,
                max_total_bytes=ctx.settings.log_max_total_bytes,
            )
        else:
            selected_path = ctx.policy.require_existing(str(log_path))
            fetched = fetch_single_file(
                selected_path,
                roots=roots,
                source="current",
                run_id=ctx.run_id,
                redact=local_redactor,
                max_bytes=ctx.settings.log_max_file_bytes,
            )
    except Exception as exc:  # noqa: BLE001 - a missing log is a recorded finding
        errors.append({"node": "analyze_logs", "error": f"{type(exc).__name__}: {exc}"})
        ctx.emit("analyze_logs", f"log fetch failed: {type(exc).__name__}: {exc}")
        result = _empty_result(str(exc))
        result["log_fetch_errors"] = errors
        return {**result, "evidence_refs": ctx.ledger.all()}

    assert fetched is not None

    artifacts: dict[str, Any] = {"files": {}}
    for record in fetched.files:
        content = fetched.contents.get(record.path, "")
        try:
            ref = ctx.artifacts.write_text(ctx.run_id, _artifact_name(record.path), content)
            record.artifact_path = ref
            artifacts["files"][record.path] = ref
        except Exception as exc:  # noqa: BLE001
            errors.append({"node": "analyze_logs", "error": f"artifact write failed: {exc}"})
    for error in fetched.errors:
        errors.append({"node": "analyze_logs", "error": f"{error.path}: {error.error}"})

    bursts, burst_metadata = segment_bursts(
        fetched.lines,
        max_lines=ctx.settings.log_burst_max_lines,
        max_gap_s=ctx.settings.log_burst_max_gap_s,
        max_bursts=ctx.settings.log_max_bursts,
    )
    groups, group_stats = group_lines(
        fetched.lines,
        bursts=bursts,
        max_groups=ctx.settings.log_group_max_groups,
    )

    historical_groups: list[dict[str, Any]] = []
    historical_runs: list[dict[str, Any]] = []
    template_map: dict[str, list[str]] = {}
    index_available = False
    index: HistoricalIndex | None = None
    try:
        index = _historical_index(ctx)
        _seed_history(ctx, index)
        template_map = index.template_index()
        historical_runs = index.run_log_summary()
        index_available = True
    except Exception as exc:  # noqa: BLE001 - historical comparison is an enhancement
        errors.append({"node": "analyze_logs", "error": f"historical index unavailable: {exc}"})
        ctx.emit("analyze_logs", f"historical index unavailable: {type(exc).__name__}")

    if index_available:
        for group in groups:
            matches = template_map.get(group.template_hash, [])
            group.recurring = bool(matches)
            group.novel = not matches
            group.historical_matches = matches[:5]

        candidates = sorted(
            {incident for matches in template_map.values() for incident in matches},
        )
        current_hashes = [group.template_hash for group in groups]
        if index is not None and current_hashes:
            for incident_id in candidates:
                incident_groups = index.incident_groups(incident_id)
                overlap = structural_overlap(
                    current_hashes,
                    [group["template_hash"] for group in incident_groups],
                )
                if overlap["shared"] <= 0:
                    continue
                shared = set(current_hashes) & {group["template_hash"] for group in incident_groups}
                historical_groups.append(
                    {
                        "incident_id": incident_id,
                        "structural_overlap": overlap,
                        "shared_templates": [
                            group
                            for group in incident_groups
                            if group["template_hash"] in shared
                        ][:8],
                        "historical_group_count": len(incident_groups),
                    }
                )
            historical_groups.sort(
                key=lambda item: (
                    -float(item["structural_overlap"]["containment"]),
                    str(item["incident_id"]),
                )
            )

        novel = [group for group in groups if group.novel]
        recurring = [group for group in groups if group.recurring]
    else:
        novel = []
        recurring = []

    try:
        extractions = extract_group_facts(
            ctx,
            groups,
            limit=ctx.settings.log_group_extraction_limit,
        )
    except Exception as exc:  # noqa: BLE001 - extraction is enrichment, not a gate
        errors.append({"node": "analyze_logs", "error": f"group extraction failed: {exc}"})
        ctx.emit("analyze_logs", f"group extraction failed: {type(exc).__name__}: {exc}")
        extractions = []
    extraction_by_id = {item.group_id: item for item in extractions}
    for group in groups:
        found = extraction_by_id.get(group.group_id)
        if found is not None:
            group.extraction = found.model_dump()

    group_stats.update(
        {
            "provided": True,
            "novel_group_count": len(novel),
            "recurring_group_count": len(recurring),
            "novel_lines": sum(group.count for group in novel),
            "recurring_lines": sum(group.count for group in recurring),
            "historical_index_available": index_available,
            "historical_incidents_with_matching_templates": len(historical_groups),
        }
    )

    analysis = {
        "run_id": ctx.run_id,
        "log_root": str(selected_path) if selected_path else None,
        "source_mode": _source_mode(ctx, selected_path) if selected_path else "live",
        "files": [record.model_dump() for record in fetched.files],
        "fetch_errors": [error.model_dump() for error in fetched.errors],
        "bursts": [burst.model_dump() for burst in bursts],
        "burst_metadata": burst_metadata,
        "groups": [group.model_dump() for group in groups],
        "group_statistics": group_stats,
        "extractions": [item.model_dump() for item in extractions],
        "historical_matches": historical_groups,
        "historical_runs": historical_runs,
    }
    analysis_ref = ctx.artifacts.write_json(ctx.run_id, "log_analysis.json", analysis)
    artifacts["analysis"] = analysis_ref
    artifacts["analysis_path"] = analysis_ref

    mode = _source_mode(ctx, selected_path) if selected_path else "live"
    add_evidence(
        ctx,
        key="log.files",
        kind="log",
        source="log-fetcher",
        summary=(
            f"{len(fetched.files)} log file(s), "
            f"{sum(record.line_count for record in fetched.files)} line(s), "
            f"{fetched.total_bytes} byte(s)"
        ),
        weight_class="extraction",
        detail={
            "files": [record.model_dump() for record in fetched.files],
            "errors": [error.model_dump() for error in fetched.errors],
            "truncated": fetched.truncated,
        },
        artifact_path=analysis_ref,
        source_mode=mode,
    )
    add_evidence(
        ctx,
        key="log.bursts",
        kind="log",
        source="log-segmenter",
        summary=(
            f"{burst_metadata['burst_count']} burst(s) across "
            f"{len(burst_metadata.get('files', []))} file(s)"
        ),
        weight_class="extraction",
        detail=burst_metadata,
        artifact_path=analysis_ref,
        source_mode=mode,
    )
    add_evidence(
        ctx,
        key="log.groups",
        kind="log",
        source="log-grouper",
        summary=(
            f"{group_stats['group_count']} template group(s) from "
            f"{group_stats['line_count']} line(s); top: "
            f"{group_stats['top_groups'][0]['template'][:120] if group_stats.get('top_groups') else 'none'}"
        ),
        weight_class="extraction",
        detail={
            "statistics": group_stats,
            "groups": [group.model_dump() for group in groups[:20]],
        },
        artifact_path=analysis_ref,
        source_mode=mode,
    )
    if index_available:
        add_evidence(
            ctx,
            key="log.history",
            kind="history",
            source="historical-log-index",
            summary=(
                f"{len(novel)} novel and {len(recurring)} recurring template group(s); "
                f"{len(historical_groups)} historical incident(s) share templates"
            ),
            weight_class="extraction",
            detail={
                "novel": [group.model_dump() for group in novel[:10]],
                "recurring": [group.model_dump() for group in recurring[:10]],
                "historical_matches": historical_groups[:10],
            },
            artifact_path=analysis_ref,
            source_mode=mode,
        )
    if extractions:
        add_evidence(
            ctx,
            key="log.extraction",
            kind="log",
            source="sie-group-extractor",
            summary=(
                f"{len(extractions)} group extraction(s); modes "
                + ", ".join(sorted({item.source_mode for item in extractions}))
            ),
            weight_class="extraction",
            detail={"extractions": [item.model_dump() for item in extractions]},
            artifact_path=analysis_ref,
            source_mode=mode,
        )

    ctx.metric("log_files", len(fetched.files))
    ctx.metric("log_lines", sum(record.line_count for record in fetched.files))
    ctx.metric("log_bursts", len(bursts))
    ctx.metric("log_groups", len(groups))
    ctx.metric("log_novel_groups", len(novel))
    ctx.emit(
        "analyze_logs",
        (
            f"{len(fetched.files)} file(s), {len(bursts)} burst(s), {len(groups)} group(s), "
            f"{len(novel)} novel"
        ),
        files=len(fetched.files),
        bursts=len(bursts),
        groups=len(groups),
        novel=len(novel),
    )

    return {
        "current_run_log_files": [record.model_dump() for record in fetched.files],
        "historical_run_log_files": historical_runs,
        "log_bursts": [burst.model_dump() for burst in bursts],
        "burst_metadata": burst_metadata,
        "log_fetch_errors": errors,
        "log_groups": [group.model_dump() for group in groups],
        "group_statistics": group_stats,
        "novel_log_groups": [group.model_dump() for group in novel],
        "recurring_log_groups": [group.model_dump() for group in recurring],
        "group_template_hashes": [group.template_hash for group in groups],
        "log_group_extractions": [item.model_dump() for item in extractions],
        "historical_log_groups": historical_groups,
        "log_artifacts": artifacts,
        **evidence_snapshot(ctx),
    }


__all__ = ["analyze_logs"]
