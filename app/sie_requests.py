"""SIE request builders.

Runtime nodes and the fixture recorder both call these functions. That is the
only way to guarantee a recording keyed to the same request the pipeline will
later make: if the request shape changes, the key changes and the recording
misses loudly.
"""

from __future__ import annotations

from typing import Any

from app.config.settings import Settings

INCIDENT_LABELS = [
    "THROUGHPUT_REGRESSION",
    "GPU_MEMORY_OOM",
    "TRAINING_INSTABILITY",
    "CONFIGURATION_ERROR",
    "UNKNOWN",
]

ENTITY_LABELS = [
    "symptom",
    "metric",
    "component",
    "config_key",
    "observed_value",
    "expected_value",
    "timeframe",
]

CLASSIFICATION_INSTRUCTION = (
    "Classify the engineering incident into exactly one label. Prefer a specific "
    "runtime category over CONFIGURATION_ERROR unless the incident is explicitly "
    "about an invalid setting that prevents startup."
)

EXTRACTION_INSTRUCTION = (
    "Extract the engineering facts stated in the incident: the symptom, the "
    "affected component, metric names, configuration keys that changed, observed "
    "and expected values, and the time window. Do not infer facts that are absent."
)

GROUP_LABELS = ["component", "failure_mode", "symptom", "metric", "value"]

GROUP_EXTRACTION_INSTRUCTION = (
    "Extract the engineering facts carried by this repeated log template: the "
    "affected component, the failure mode, the symptom, and any metric or value "
    "named in the samples. Do not invent facts that are absent."
)


def classification_request(settings: Settings, run_id: str, text: str) -> dict[str, Any]:
    return {
        "model": settings.sie_model_classifier,
        "items": [{"id": run_id, "text": text}],
        "labels": INCIDENT_LABELS,
        "instruction": CLASSIFICATION_INSTRUCTION,
    }


def extraction_request(settings: Settings, run_id: str, text: str) -> dict[str, Any]:
    return {
        "model": settings.sie_model_extractor,
        "items": [{"id": run_id, "text": text}],
        "labels": ENTITY_LABELS,
        "instruction": EXTRACTION_INSTRUCTION,
    }


def group_extraction_request(settings: Settings, groups: list[dict[str, Any]]) -> dict[str, Any]:
    """One SIE extraction request for a bounded set of log groups."""
    items = []
    for group in groups:
        samples = "\n".join(str(line) for line in group.get("sample", [])[:2])
        text = f"LEVEL {group.get('level', 'INFO')}\nTEMPLATE {group.get('template', '')}"
        if samples:
            text = f"{text}\nSAMPLES\n{samples}"
        items.append({"id": str(group.get("group_id", "")), "text": text})
    return {
        "model": settings.sie_model_extractor,
        "items": items,
        "labels": GROUP_LABELS,
        "instruction": GROUP_EXTRACTION_INSTRUCTION,
    }


__all__ = [
    "INCIDENT_LABELS",
    "ENTITY_LABELS",
    "GROUP_LABELS",
    "GROUP_EXTRACTION_INSTRUCTION",
    "classification_request",
    "extraction_request",
    "group_extraction_request",
]
