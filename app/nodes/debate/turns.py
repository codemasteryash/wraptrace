"""Typed shapes for model turns.

These are *transport* schemas, not graph state. They exist so a malformed turn is
rejected at the boundary instead of propagating a dict with missing keys.

Round two is deliberately split into two model calls per agent:

* ``CrossCritiqueTurn`` is the agent reviewing *other* agents' hypotheses;
* ``SpecialistResponseTurn`` is the agent answering critiques of *its own*
  hypotheses and revising them.

The split is not cosmetic. It makes the two epistemic acts separately visible,
separately testable and separately budgeted, and it prevents an agent from
burying a rejected criticism inside a rewritten hypothesis.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.models.choices import (
    RESPONSE_ALIASES,
    STANCE_ALIASES,
    normalized_choice,
)


def _none_to_list(value: object) -> object:
    return [] if value is None else value


def _none_to_dict(value: object) -> object:
    return {} if value is None else value


class HypothesisDraft(BaseModel):
    hypothesis_id: str
    claim: str
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_observations: list[str] = Field(default_factory=list)
    contradicting_observations: list[str] = Field(default_factory=list)
    proposed_experiments: list[str] = Field(default_factory=list)

    @field_validator(
        "supporting_observations",
        "contradicting_observations",
        "proposed_experiments",
        mode="before",
    )
    @classmethod
    def _coerce_lists(cls, value: object) -> object:
        return _none_to_list(value)


class SpecialistTurn(BaseModel):
    hypotheses: list[HypothesisDraft] = Field(default_factory=list)
    requested_evidence: list[str] = Field(default_factory=list)
    proposed_next_actions: list[str] = Field(default_factory=list)

    @field_validator("hypotheses", "requested_evidence", "proposed_next_actions", mode="before")
    @classmethod
    def _coerce_lists(cls, value: object) -> object:
        return _none_to_list(value)


class CritiqueDraft(BaseModel):
    target_hypothesis_id: str
    stance: Literal["SUPPORTS", "DISPUTES", "UNDECIDED"]
    reason: str
    observations: list[str] = Field(default_factory=list)

    @field_validator("stance", mode="before")
    @classmethod
    def _normalise_stance(cls, value: object) -> object:
        return normalized_choice(value, STANCE_ALIASES)

    @field_validator("observations", mode="before")
    @classmethod
    def _coerce_lists(cls, value: object) -> object:
        return _none_to_list(value)


class CrossCritiqueTurn(BaseModel):
    critique_of_others: list[CritiqueDraft] = Field(default_factory=list)
    requested_evidence: list[str] = Field(default_factory=list)
    proposed_next_actions: list[str] = Field(default_factory=list)

    @field_validator("critique_of_others", "requested_evidence", "proposed_next_actions", mode="before")
    @classmethod
    def _coerce_lists(cls, value: object) -> object:
        return _none_to_list(value)


class ResponseDraft(BaseModel):
    critique_id: str
    response: Literal["ACCEPT", "REJECT", "PARTIAL"]
    justification: str
    observations: list[str] = Field(default_factory=list)

    @field_validator("response", mode="before")
    @classmethod
    def _normalise_response(cls, value: object) -> object:
        return normalized_choice(value, RESPONSE_ALIASES)

    @field_validator("observations", mode="before")
    @classmethod
    def _coerce_lists(cls, value: object) -> object:
        return _none_to_list(value)


class SpecialistResponseTurn(BaseModel):
    responses: list[ResponseDraft] = Field(default_factory=list)
    revised_hypotheses: list[HypothesisDraft] = Field(default_factory=list)
    requested_evidence: list[str] = Field(default_factory=list)
    proposed_next_actions: list[str] = Field(default_factory=list)

    @field_validator(
        "responses",
        "revised_hypotheses",
        "requested_evidence",
        "proposed_next_actions",
        mode="before",
    )
    @classmethod
    def _coerce_lists(cls, value: object) -> object:
        return _none_to_list(value)


class ConsensusTurn(BaseModel):
    status: Literal["CONSENSUS", "QUALIFIED_CONSENSUS", "UNRESOLVED"]
    agreed_diagnosis: str | None = None
    root_cause_hypothesis_id: str | None = None
    supporting_observations: list[str] = Field(default_factory=list)
    dissent: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    next_action: Literal[
        "EXPERIMENT",
        "FORGE_TOOL",
        "RECOMMEND",
        "PROPOSE_PATCH",
        "HUMAN_REVIEW",
        "STOP",
    ] = "RECOMMEND"
    selected_experiment: str | None = None
    experiment_overrides: dict[str, object] = Field(default_factory=dict)
    rationale: str = ""
    requested_tool: dict[str, object] | None = None

    @field_validator("status", "next_action", mode="before")
    @classmethod
    def _normalise_labels(cls, value: object) -> object:
        return normalized_choice(value)

    @field_validator("supporting_observations", "dissent", "missing_evidence", mode="before")
    @classmethod
    def _coerce_lists(cls, value: object) -> object:
        return _none_to_list(value)

    @field_validator("experiment_overrides", mode="before")
    @classmethod
    def _coerce_dict(cls, value: object) -> object:
        return _none_to_dict(value)


class PatchTurn(BaseModel):
    diff: str
    changed_existing_files: list[str] = Field(default_factory=list)
    rationale: str = ""

    @field_validator("changed_existing_files", mode="before")
    @classmethod
    def _coerce_lists(cls, value: object) -> object:
        return _none_to_list(value)


__all__ = [
    "HypothesisDraft",
    "SpecialistTurn",
    "CritiqueDraft",
    "CrossCritiqueTurn",
    "ResponseDraft",
    "SpecialistResponseTurn",
    "ConsensusTurn",
    "PatchTurn",
]
