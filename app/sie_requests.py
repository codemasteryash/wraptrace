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


__all__ = [
    "INCIDENT_LABELS",
    "ENTITY_LABELS",
    "classification_request",
    "extraction_request",
]
