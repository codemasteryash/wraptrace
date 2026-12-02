"""The two epistemic acts of round two are separate and separately checked.

A critique must target someone else's hypothesis; a response must answer a
critique addressed to the responder. Those are deterministic checks, not prompt
requests, and these tests exercise them directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.runtime import Runtime

from app.config.providers import LayerMode, ProviderModes
from app.evidence.artifacts import FileArtifactStore
from app.evidence.ledger import EvidenceLedger
from app.graph.context import BudgetTracker, RunContext
from app.nodes.debate.aggregate import aggregate_opinions
from app.nodes.debate.specialist import resolve_critique_drafts, validate_response_drafts
from app.nodes.debate.turns import CritiqueDraft, ResponseDraft


def _context(settings_factory, tmp_path: Path) -> RunContext:
    settings = settings_factory(repository_root=tmp_path / "repo")
    return RunContext(
        run_id="WT-DEBATE-001",
        settings=settings,
        modes=ProviderModes(sie=LayerMode.FIXTURE, llm=LayerMode.FIXTURE, tools=LayerMode.FIXTURE),
        sie=None,  # type: ignore[arg-type]
        llm=None,  # type: ignore[arg-type]
        tools=None,  # type: ignore[arg-type]
        policy=None,  # type: ignore[arg-type]
        artifacts=FileArtifactStore(tmp_path / "artifacts"),
        ledger=EvidenceLedger("WT-DEBATE-001", LayerMode.FIXTURE),
        budgets=BudgetTracker(),
        repo_root=tmp_path,
    )


def _opinions() -> list[dict[str, Any]]:
    return [
        {
            "agent_id": "gpu_specialist",
            "round_number": 1,
            "hypotheses": [{"hypothesis_id": "H-GPU-1"}],
        },
        {
            "agent_id": "ml_specialist",
            "round_number": 1,
            "hypotheses": [{"hypothesis_id": "H-ML-1"}],
        },
    ]


def test_a_grounded_critique_resolves_observation_names(settings_factory, tmp_path: Path) -> None:
    ctx = _context(settings_factory, tmp_path)
    ctx.ledger.add(
        source="profiler",
        kind="gpu",
        key="gpu.profile",
        summary="GPU idle 62%",
        weight_class="measurement",
    )
    ctx.ledger.add(
        source="git",
        kind="code",
        key="code.diff",
        summary="num_workers removed",
        weight_class="repository",
    )

    records, errors = resolve_critique_drafts(
        [
            CritiqueDraft(
                target_hypothesis_id="H-ML-1",
                stance="DISPUTES",
                reason="The profiler shows starvation, not a learning-rate problem.",
                observations=["gpu.profile", "invented.observation"],
            )
        ],
        role="gpu_specialist",
        round_number=2,
        opinions=_opinions(),
        ctx=ctx,
    )

    assert errors == []
    assert len(records) == 1
    record = records[0]
    assert record["target_agent_id"] == "ml_specialist"
    assert record["critique_id"] == "C-gpu_specialist-2-1"
    assert record["observations"] == ["gpu.profile", "invented.observation"]
    assert len(record["evidence_ids"]) == 1
    assert record["evidence_weight"] == 3
    assert record["grounded"] is True


def test_self_critique_and_unknown_targets_are_refused(settings_factory, tmp_path: Path) -> None:
    ctx = _context(settings_factory, tmp_path)

    records, errors = resolve_critique_drafts(
        [
            CritiqueDraft(
                target_hypothesis_id="H-GPU-1",
                stance="SUPPORTS",
                reason="I agree with myself.",
            ),
            CritiqueDraft(
                target_hypothesis_id="H-NOBODY-9",
                stance="DISPUTES",
                reason="Nobody proposed this.",
            ),
        ],
        role="gpu_specialist",
        round_number=2,
        opinions=_opinions(),
        ctx=ctx,
    )

    assert records == []
    assert len(errors) == 2
    assert "own hypothesis" in errors[0]["error"]
    assert "unknown hypothesis" in errors[1]["error"]


def test_a_response_must_answer_a_critique_addressed_to_the_agent(settings_factory, tmp_path: Path) -> None:
    ctx = _context(settings_factory, tmp_path)
    critiques = [
        {
            "critique_id": "C-ml_specialist-2-1",
            "target_agent_id": "gpu_specialist",
            "target_hypothesis_id": "H-GPU-1",
        },
        {
            "critique_id": "C-code_specialist-2-1",
            "target_agent_id": "ml_specialist",
            "target_hypothesis_id": "H-ML-1",
        },
    ]

    accepted, errors = validate_response_drafts(
        [
            ResponseDraft(
                critique_id="C-ml_specialist-2-1",
                response="PARTIAL",
                justification="The profiler narrows it to starvation.",
                observations=["gpu.profile"],
            ),
            ResponseDraft(
                critique_id="C-code_specialist-2-1",
                response="REJECT",
                justification="That critique was not addressed to me.",
            ),
            ResponseDraft(
                critique_id="C-invented-9-1",
                response="ACCEPT",
                justification="Not addressed to me either.",
            ),
        ],
        role="gpu_specialist",
        round_number=2,
        critiques=critiques,
        own_hypotheses=[{"hypothesis_id": "H-GPU-1"}],
        ctx=ctx,
    )

    assert len(accepted) == 1
    assert accepted[0].critique_id == "C-ml_specialist-2-1"
    assert accepted[0].target_hypothesis_id == "H-GPU-1"
    assert accepted[0].response == "PARTIAL"
    assert len(errors) == 2
    assert all("not addressed to this agent" in error["error"] for error in errors)


def test_an_accepted_critique_stops_being_dissent(settings_factory, tmp_path: Path) -> None:
    ctx = _context(settings_factory, tmp_path)
    state: dict[str, Any] = {
        "opinions": [
            {
                "agent_id": "gpu_specialist",
                "round_number": 2,
                "hypotheses": [
                    {
                        "hypothesis_id": "H-GPU-1",
                        "claim": "dataloader starvation",
                        "supporting_observations": [],
                        "contradicting_observations": [],
                    }
                ],
                "critique_of_others": [],
            },
            {
                "agent_id": "ml_specialist",
                "round_number": 2,
                "hypotheses": [
                    {
                        "hypothesis_id": "H-ML-1",
                        "claim": "training dynamics are healthy",
                        "supporting_observations": [],
                        "contradicting_observations": [],
                    }
                ],
                "critique_of_others": [],
            },
        ],
        "critiques": [
            {
                "critique_id": "C-ml_specialist-2-1",
                "agent_id": "ml_specialist",
                "target_agent_id": "gpu_specialist",
                "target_hypothesis_id": "H-GPU-1",
                "stance": "DISPUTES",
                "reason": "causality is unproven",
                "evidence_ids": [],
                "evidence_weight": 0,
            },
            {
                "critique_id": "C-code_specialist-2-1",
                "agent_id": "code_specialist",
                "target_agent_id": "gpu_specialist",
                "target_hypothesis_id": "H-GPU-1",
                "stance": "DISPUTES",
                "reason": "the profiler does not prove input starvation",
                "evidence_ids": [],
                "evidence_weight": 0,
            },
        ],
        "critique_responses": [
            {"critique_id": "C-ml_specialist-2-1", "response": "ACCEPT"},
            {"critique_id": "C-code_specialist-2-1", "response": "REJECT"},
        ],
    }

    result = aggregate_opinions(state, Runtime(context=ctx))  # type: ignore[arg-type]
    unresolved = {item["critique_id"] for item in result["dissent"] if item.get("critique_id")}

    assert "C-ml_specialist-2-1" not in unresolved
    assert "C-code_specialist-2-1" in unresolved

def test_near_miss_model_labels_are_normalised() -> None:
    from app.nodes.debate.turns import ConsensusTurn, CritiqueDraft, ResponseDraft

    draft = CritiqueDraft(target_hypothesis_id="H-1", stance="dispute", reason="x")
    assert draft.stance == "DISPUTES"

    response = ResponseDraft(critique_id="C-1", response="partially-accept", justification="x")
    assert response.response == "PARTIAL"

    turn = ConsensusTurn(status="qualified_consensus", next_action="propose-patch")
    assert turn.status == "QUALIFIED_CONSENSUS"
    assert turn.next_action == "PROPOSE_PATCH"


def test_turn_models_coerce_null_collections_and_safe_tool_catches_errors() -> None:
    from langchain_core.tools import StructuredTool

    from app.nodes.debate.specialist import _safe_tool
    from app.nodes.debate.turns import ConsensusTurn, SpecialistTurn
    from app.tools.policy import PolicyViolation

    turn = ConsensusTurn(
        status="CONSENSUS",
        next_action="PROPOSE_PATCH",
        experiment_overrides=None,  # type: ignore[arg-type]
        missing_evidence=None,  # type: ignore[arg-type]
    )
    assert turn.experiment_overrides == {}
    assert turn.missing_evidence == []

    st = SpecialistTurn(
        hypotheses=None,  # type: ignore[arg-type]
        requested_evidence=None,  # type: ignore[arg-type]
        proposed_next_actions=None,  # type: ignore[arg-type]
    )
    assert st.hypotheses == []
    assert st.requested_evidence == []
    assert st.proposed_next_actions == []

    def _boom(path: str) -> str:
        raise PolicyViolation(f"blocked: {path}")

    wrapped = _safe_tool(
        StructuredTool.from_function(func=_boom, name="read_repository_file", description="Read")
    )
    out = wrapped.invoke({"path": "C:/outside.cu"})
    assert out["status"] == "error"
    assert "PolicyViolation" in out["reason"]
