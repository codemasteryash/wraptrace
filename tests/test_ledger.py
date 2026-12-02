"""Evidence ledger contracts.

The ledger is the only place a claim can acquire support. These tests pin the
two properties the debate relies on: names resolve to real observations, and an
observation cannot be counted twice.
"""

from __future__ import annotations

from app.config.providers import LayerMode
from app.evidence.ledger import EvidenceLedger


def _ledger() -> EvidenceLedger:
    return EvidenceLedger("WT-001", LayerMode.FIXTURE)


def test_weight_classes_are_fixed() -> None:
    ledger = _ledger()
    measurement = ledger.add(
        source="benchmark", kind="verification", summary="measured", weight_class="measurement"
    )
    repository = ledger.add(source="git", kind="source", summary="read", weight_class="repository")
    extraction = ledger.add(source="sie", kind="specialist", summary="extracted", weight_class="extraction")
    assertion = ledger.add(source="model", kind="debate", summary="claimed", weight_class="assertion")

    assert [item["weight"] for item in (measurement, repository, extraction, assertion)] == [3, 2, 1, 0]


def test_named_observations_are_idempotent() -> None:
    ledger = _ledger()
    first = ledger.add(
        key="gpu.telemetry",
        source="nvidia-smi",
        kind="gpu",
        summary="34% utilised",
        weight_class="measurement",
    )
    second = ledger.add(
        key="gpu.telemetry",
        source="nvidia-smi",
        kind="gpu",
        summary="a different reading",
        weight_class="measurement",
    )

    assert first["evidence_id"] == second["evidence_id"] == "GPU-OBS-001"
    assert len(ledger.all()) == 1
    assert ledger.by_key("gpu.telemetry")["summary"] == "34% utilised"


def test_resolve_maps_names_and_drops_invented_ones() -> None:
    ledger = _ledger()
    gpu = ledger.add(
        key="gpu.profile",
        source="profiler",
        kind="gpu",
        summary="idle 60%",
        weight_class="measurement",
    )
    code = ledger.add(
        key="code.diff",
        source="git",
        kind="source",
        summary="one file changed",
        weight_class="repository",
    )

    resolved = ledger.resolve(["gpu.profile", "code.diff", "gpu.invented", "GPU-OBS-001"])

    assert resolved == [gpu["evidence_id"], code["evidence_id"]]


def test_resolve_accepts_rendered_catalogue_lines_without_double_counting() -> None:
    ledger = _ledger()
    gpu = ledger.add(
        key="gpu.profile",
        source="profiler",
        kind="gpu",
        summary="idle 60%",
        weight_class="measurement",
    )
    code = ledger.add(
        key="code.diff",
        source="git",
        kind="source",
        summary="one file changed",
        weight_class="repository",
    )

    resolved = ledger.resolve(
        [
            "- gpu.profile | weight 3 | live | idle 60%",
            "gpu.profile",
            "code.diff | weight 2 | live | one file changed",
            "gpu.invented | weight 3 | live | never observed",
        ]
    )

    assert resolved == [gpu["evidence_id"], code["evidence_id"]]


def test_support_score_counts_only_observed_evidence() -> None:
    ledger = _ledger()
    gpu = ledger.add(
        key="gpu.profile",
        source="profiler",
        kind="gpu",
        summary="idle 60%",
        weight_class="measurement",
    )
    code = ledger.add(
        key="code.diff",
        source="git",
        kind="source",
        summary="one file changed",
        weight_class="repository",
    )

    assert ledger.support_score([gpu["evidence_id"], code["evidence_id"]]) == 5
    assert ledger.support_score(["GPU-OBS-999", ""]) == 0
    assert ledger.weight_of("GPU-OBS-999") == 0


def test_source_mode_is_stamped_per_item() -> None:
    ledger = _ledger()
    recorded = ledger.add(
        source="benchmark",
        kind="verification",
        summary="recorded",
        weight_class="measurement",
        source_mode=LayerMode.FIXTURE,
    )
    measured = ledger.add(
        source="benchmark",
        kind="verification",
        summary="measured",
        weight_class="measurement",
        source_mode="live",
    )

    assert recorded["source_mode"] == "fixture"
    assert measured["source_mode"] == "live"


def test_counters_continue_from_existing_evidence() -> None:
    existing = [
        {
            "evidence_id": "GPU-OBS-007",
            "key": "gpu.telemetry",
            "run_id": "WT-001",
            "source": "fixture",
            "source_mode": "fixture",
            "kind": "gpu",
            "summary": "existing",
            "weight": 3,
        }
    ]
    ledger = EvidenceLedger("WT-001", LayerMode.FIXTURE, existing)
    added = ledger.add(
        source="profiler",
        kind="gpu",
        summary="new",
        weight_class="measurement",
    )

    assert added["evidence_id"] == "GPU-OBS-008"


def test_assertions_are_not_citable() -> None:
    ledger = _ledger()
    item = ledger.add(
        source="model",
        kind="debate",
        summary="unsupported claim",
        weight_class="assertion",
    )
    assert item["weight"] == 0
    assert ledger.support_score([item["evidence_id"]]) == 0
