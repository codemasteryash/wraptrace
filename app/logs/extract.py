"""Per-group SIE extraction with an explicit local fallback.

The SIE extractor is the primary path. Fixture mode only replays exact recorded
requests, so a new group-extraction request necessarily misses; rather than
silently inventing a model response, the fallback is a documented deterministic
classifier and the result is stamped ``local``. Live runs report ``live`` only
when SIE actually answered.
"""

from __future__ import annotations

import re
from typing import Any

from app.graph.context import RunContext
from app.logs.models import GroupExtraction, LogGroup
from app.sie_requests import group_extraction_request

_METRIC = re.compile(r"\b([A-Za-z_][\w.]*)\s*[=:]\s*<NUM>")
_VALUE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?:\s*(ms|s|us|%|MB|GB|KB|MiB|GiB))?")

_FAILURE_MODES: list[tuple[tuple[str, ...], str]] = [
    (("out of memory", "oom", "cuda out of memory"), "gpu_memory_exhaustion"),
    (("nan", "inf", "non-finite", "not finite"), "numerical_instability"),
    (("timeout", "timed out", "deadline exceeded"), "timeout"),
    (("dataloader", "data loader"), "dataloader_starvation"),
    (("worker", "num_workers"), "dataloader_starvation"),
    (("nccl", "allreduce", "all-reduce"), "distributed_communication"),
    (("connection refused", "unreachable", "connection reset"), "network_error"),
    (("permission denied", "access denied"), "permission_error"),
    (("segmentation fault", "core dumped"), "process_crash"),
    (("cuda error", "device-side assert"), "cuda_error"),
]

_COMPONENTS: list[tuple[tuple[str, ...], str]] = [
    (("dataloader", "data loader", "num_workers", "worker"), "dataloader"),
    (("nccl", "distributed", "rank"), "distributed"),
    (("cuda", "gpu", "device", "memory"), "gpu"),
    (("optimizer", "gradient", "loss"), "optimizer"),
    (("checkpoint", "storage", "disk", "filesystem"), "storage"),
    (("config", "configuration", "yaml"), "configuration"),
]


def _append_unique(target: dict[str, list[str]], key: str, value: str) -> None:
    value = value.strip()
    if not value:
        return
    bucket = target.setdefault(key, [])
    if value not in bucket:
        bucket.append(value)


def _local_facts(group: LogGroup) -> dict[str, Any]:
    template = group.template.lower()

    failure = "log_event"
    for needles, label in _FAILURE_MODES:
        if any(needle in template for needle in needles):
            failure = label
            break
    if failure == "log_event" and group.level in {"ERROR", "FATAL"}:
        failure = "error"

    component = "unknown"
    for needles, label in _COMPONENTS:
        if any(needle in template for needle in needles):
            component = label
            break

    metrics = [match.group(1) for match in _METRIC.finditer(group.template)]
    values = [f"{match.group(1)}{match.group(2) or ''}" for match in _VALUE.finditer(group.template)]

    return {
        "failure_mode": failure,
        "component": component,
        "severity": group.level,
        "symptom": [group.template[:240]],
        "metric": metrics[:5],
        "value": values[:5],
    }


def _sie_facts(response: dict[str, Any]) -> dict[str, Any]:
    facts: dict[str, list[str]] = {}
    for entity in response.get("entities") or []:
        if isinstance(entity, dict):
            label = str(entity.get("label") or "").strip().lower()
            text = str(entity.get("text") or "").strip()
        elif isinstance(entity, list | tuple) and len(entity) >= 2:
            label = str(entity[0]).strip().lower()
            text = str(entity[1]).strip()
        else:
            continue
        _append_unique(facts, label or "fact", text)

    data = response.get("data")
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, list):
                for item in value:
                    _append_unique(facts, str(key), str(item))
            elif value is not None:
                _append_unique(facts, str(key), str(value))
    return facts


def _augment(facts: dict[str, Any], group: LogGroup) -> dict[str, Any]:
    fallback = _local_facts(group)
    for key, values in fallback.items():
        existing = facts.setdefault(key, [])
        if not isinstance(existing, list):
            existing = [str(existing)]
            facts[key] = existing
        if isinstance(values, list):
            for value in values:
                if value not in existing:
                    existing.append(value)
        elif values not in existing:
            existing.append(str(values))
    facts.setdefault("severity", [group.level])
    return facts


def extract_group_facts(
    ctx: RunContext,
    groups: list[LogGroup],
    *,
    limit: int | None = None,
) -> list[GroupExtraction]:
    """Extract facts for the most frequent groups, with a hard bound on calls."""
    selected = groups[: max(1, limit or ctx.settings.log_group_extraction_limit)]
    if not selected:
        return []

    request = group_extraction_request(
        ctx.settings,
        [group.model_dump() for group in selected],
    )
    responses: list[dict[str, Any]] | None = None
    error: str | None = None
    try:
        payload = ctx.sie.extract(
            request["model"],
            request["items"],
            labels=request["labels"],
            instruction=request["instruction"],
        )
        if not isinstance(payload, list) or len(payload) != len(selected):
            raise ValueError(f"SIE returned {len(payload or [])} responses for {len(selected)} groups")
        responses = payload
        source_mode = ctx.sie.mode.value
    except Exception as exc:  # noqa: BLE001 - a miss is data; the local path must run
        error = f"{type(exc).__name__}: {exc}"
        source_mode = "local"

    results: list[GroupExtraction] = []
    for index, group in enumerate(selected):
        response = responses[index] if responses is not None else {}
        facts: dict[str, Any] = {}
        extraction_error = error
        if response:
            response_error = response.get("error")
            if response_error:
                extraction_error = str(response_error)
            facts = _sie_facts(response)

        results.append(
            GroupExtraction(
                group_id=group.group_id,
                template_hash=group.template_hash,
                source_mode=source_mode,
                model=request["model"],
                facts=_augment(facts, group),
                error=extraction_error,
            )
        )
    return results


__all__ = ["extract_group_facts"]
