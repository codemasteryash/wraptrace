"""Reducer contracts.

Parallel branches write into the same keys. A reducer that appends instead of
merging turns one logical opinion into three, which would quietly change the
debate arithmetic.
"""

from __future__ import annotations

from app.graph.state import append, merge_by_id, merge_opinions


def test_append_preserves_order_and_tolerates_missing_side() -> None:
    assert append(None, ["a"]) == ["a"]
    assert append(["a"], None) == ["a"]
    assert append(["a"], ["b", "c"]) == ["a", "b", "c"]


def test_merge_by_id_deduplicates_evidence_ids() -> None:
    left = [{"evidence_id": "GPU-OBS-001", "summary": "first"}]
    right = [
        {"evidence_id": "GPU-OBS-001", "summary": "refreshed"},
        {"evidence_id": "GPU-OBS-002", "summary": "second"},
    ]

    merged = merge_by_id(left, right)

    assert len(merged) == 2
    assert {item["evidence_id"] for item in merged} == {"GPU-OBS-001", "GPU-OBS-002"}
    assert next(item for item in merged if item["evidence_id"] == "GPU-OBS-001")["summary"] == "refreshed"


def test_merge_by_id_supports_proposals_and_hypotheses() -> None:
    proposals = merge_by_id(
        [{"proposal_id": "P-1", "status": "PROPOSED"}],
        [{"proposal_id": "P-1", "status": "BUILT"}],
    )
    hypotheses = merge_by_id(
        [{"hypothesis_id": "H-1", "status": "PROPOSED"}],
        [{"hypothesis_id": "H-1", "status": "SUPPORTED"}],
    )

    assert proposals == [{"proposal_id": "P-1", "status": "BUILT"}]
    assert hypotheses == [{"hypothesis_id": "H-1", "status": "SUPPORTED"}]


def test_merge_opinions_keys_on_round_and_agent() -> None:
    left = [
        {"round_number": 1, "agent_id": "gpu_specialist", "hypotheses": ["old"]},
        {"round_number": 1, "agent_id": "ml_specialist", "hypotheses": ["ml"]},
    ]
    right = [
        {"round_number": 1, "agent_id": "gpu_specialist", "hypotheses": ["new"]},
        {"round_number": 2, "agent_id": "gpu_specialist", "hypotheses": ["round2"]},
    ]

    merged = merge_opinions(left, right)

    assert len(merged) == 3
    keyed = {(item["round_number"], item["agent_id"]): item for item in merged}
    assert keyed[(1, "gpu_specialist")]["hypotheses"] == ["new"]
    assert keyed[(1, "ml_specialist")]["hypotheses"] == ["ml"]
    assert keyed[(2, "gpu_specialist")]["hypotheses"] == ["round2"]


def test_merge_opinions_defaults_missing_round_to_zero() -> None:
    merged = merge_opinions(None, [{"agent_id": "gpu_specialist", "hypotheses": []}])
    assert merged[0]["agent_id"] == "gpu_specialist"
