"""Deterministic grouping of log lines into templates.

Grouping is a Python operation, not a model call. A model that sees one item per
repeated line would spend its context and budget on the fact that an error
repeated 40,000 times, which is exactly the fact the count already conveys.
"""

from __future__ import annotations

from typing import Any

from app.logs.models import LogBurst, LogGroup, LogLine
from app.logs.normalize import group_id_for, normalize_message, template_hash

_MAX_SAMPLES = 3
_MAX_LINE_NUMBERS = 50


def _burst_map(bursts: list[LogBurst] | None) -> dict[tuple[str, int], str]:
    mapping: dict[tuple[str, int], str] = {}
    for burst in bursts or []:
        for line_no in range(burst.start_line, burst.end_line + 1):
            mapping[(burst.file, line_no)] = burst.burst_id
    return mapping


def group_lines(
    lines: list[LogLine],
    *,
    bursts: list[LogBurst] | None = None,
    max_groups: int = 500,
) -> tuple[list[LogGroup], dict[str, Any]]:
    """Collapse lines into stable templates and return bounded group metadata."""
    burst_ids = _burst_map(bursts)
    merged: dict[tuple[str, str], dict[str, Any]] = {}

    for line in lines:
        normalized = normalize_message(line.message)
        level = line.level.upper()
        digest = template_hash(line.message, level)
        key = (level, digest)
        entry = merged.get(key)
        if entry is None:
            entry = {
                "group_id": group_id_for(digest),
                "template_hash": digest,
                "template": normalized,
                "level": level,
                "count": 0,
                "files": set(),
                "line_numbers": [],
                "burst_ids": set(),
                "first_ts": None,
                "last_ts": None,
                "sample": [],
            }
            merged[key] = entry

        entry["count"] += 1
        entry["files"].add(line.file)
        if len(entry["line_numbers"]) < _MAX_LINE_NUMBERS:
            entry["line_numbers"].append(line.line_no)
        burst_id = burst_ids.get((line.file, line.line_no))
        if burst_id:
            entry["burst_ids"].add(burst_id)
        if line.ts:
            if entry["first_ts"] is None:
                entry["first_ts"] = line.ts
            entry["last_ts"] = line.ts
        if len(entry["sample"]) < _MAX_SAMPLES and line.raw not in entry["sample"]:
            entry["sample"].append(line.raw[:500])

    ordered = sorted(
        merged.values(),
        key=lambda item: (-int(item["count"]), str(item["template_hash"])),
    )
    truncated = len(ordered) > max_groups
    ordered = ordered[:max_groups]

    groups = [
        LogGroup(
            group_id=str(item["group_id"]),
            template_hash=str(item["template_hash"]),
            template=str(item["template"]),
            level=str(item["level"]),
            count=int(item["count"]),
            files=sorted(item["files"]),
            line_numbers=list(item["line_numbers"]),
            burst_ids=sorted(item["burst_ids"]),
            first_ts=item["first_ts"],
            last_ts=item["last_ts"],
            sample=list(item["sample"]),
        )
        for item in ordered
    ]

    total_lines = sum(group.count for group in groups)
    stats = {
        "line_count": total_lines,
        "group_count": len(groups),
        "unique_templates": len({group.template_hash for group in groups}),
        "max_groups": max_groups,
        "truncated": truncated,
        "files": sorted({file for group in groups for file in group.files}),
        "levels": _level_counts(groups),
        "coverage_ratio": round(total_lines / len(lines), 4) if lines else 0.0,
        "top_groups": [
            {"group_id": group.group_id, "count": group.count, "template": group.template[:160]}
            for group in groups[:5]
        ],
    }
    return groups, stats


def _level_counts(groups: list[LogGroup]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for group in groups:
        counts[group.level] = counts.get(group.level, 0) + group.count
    return counts


def structural_overlap(current: list[str] | set[str], historical: list[str] | set[str]) -> dict[str, float]:
    left = set(current)
    right = set(historical)
    if not left or not right:
        return {"jaccard": 0.0, "containment": 0.0, "shared": 0.0}
    shared = len(left & right)
    return {
        "jaccard": round(shared / len(left | right), 4),
        "containment": round(shared / len(left), 4),
        "shared": float(shared),
    }


__all__ = ["group_lines", "structural_overlap"]
