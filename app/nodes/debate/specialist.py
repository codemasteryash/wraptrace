"""The three specialist agents.

Round 1 is a real ReAct loop: the model chooses tools, the tools run, the model
sees the results and produces hypotheses. Round 2 is a critique turn over the
other agents' hypotheses. Both rounds share one output contract and one evidence
ledger.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import create_react_agent
from langgraph.runtime import Runtime

from app.graph.context import RunContext
from app.graph.state import WarpTraceState
from app.models.errors import BudgetExhausted
from app.models.schemas import AgentOpinion, Critique, Hypothesis
from app.nodes.common import parse_tool_message, record_tool_result
from app.nodes.debate.parsing import OutputParseError, parse_model
from app.nodes.debate.turns import CritiqueTurn, SpecialistTurn
from app.prompts import critique_system, specialist_system, specialist_user

ROLE_TO_AGENT = {
    "gpu_specialist": "gpu_specialist",
    "ml_specialist": "ml_specialist",
    "code_specialist": "code_specialist",
}

_MAX_REPAIR = 1


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts)
    return str(content)


def _record_tool_messages(ctx: RunContext, messages: list[Any]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        payload = parse_tool_message(message.content)
        name = message.name or "unknown_tool"
        record_tool_result(ctx, name, payload)
        events.append({"tool": name, "status": payload.get("status", "unknown")})
    return events


def _hypotheses_from_drafts(
    drafts: list[Any],
    *,
    agent_id: str,
    ctx: RunContext,
) -> list[Hypothesis]:
    hypotheses: list[Hypothesis] = []
    for draft in drafts:
        supporting_ids = ctx.ledger.resolve(draft.supporting_observations)
        contradicting_ids = ctx.ledger.resolve(draft.contradicting_observations)
        hypotheses.append(
            Hypothesis(
                hypothesis_id=draft.hypothesis_id,
                agent_id=agent_id,
                claim=draft.claim,
                confidence=draft.confidence,
                supporting_observations=draft.supporting_observations,
                contradicting_observations=draft.contradicting_observations,
                supporting_evidence_ids=supporting_ids,
                contradicting_evidence_ids=contradicting_ids,
                proposed_experiments=draft.proposed_experiments,
                status="PROPOSED",
            )
        )
    return hypotheses


def _critiques_from_drafts(drafts: list[Any], ctx: RunContext) -> list[Critique]:
    critiques: list[Critique] = []
    for draft in drafts:
        critiques.append(
            Critique(
                target_hypothesis_id=draft.target_hypothesis_id,
                stance=draft.stance,
                reason=draft.reason,
                evidence_ids=ctx.ledger.resolve(draft.observations),
            )
        )
    return critiques


def _repair(
    *,
    model: Any,
    original_messages: list[Any],
    bad_output: str,
    schema_name: str,
) -> str:
    repair_instruction = (
        f"Your previous output could not be parsed as {schema_name}. "
        "Return only the JSON object, with no prose and no code fences."
    )
    messages = [
        *original_messages,
        AIMessage(content=bad_output[:4000]),
        HumanMessage(content=repair_instruction),
    ]
    response = model.invoke(messages)
    return _text(response.content)


def run_specialist(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    role = state.get("active_role") or ""
    if role not in ROLE_TO_AGENT:
        return {
            "errors": [{"node": "specialist", "error": f"unknown role {role!r}"}],
        }

    round_number = int(state.get("debate_round") or 1)
    observations = ctx.ledger.all()

    try:
        ctx.budgets.consume("specialist_calls")
    except BudgetExhausted as exc:
        return {
            "errors": [{"node": "specialist", "agent": role, "error": str(exc)}],
        }

    previous = [
        opinion
        for opinion in state.get("opinions", [])
        if int(opinion.get("round_number", 0)) == round_number - 1 and opinion.get("agent_id") != role
    ]

    tool_events: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    if round_number <= 1:
        model = ctx.llm.for_role(role)
        tools = ctx.tools.for_agent(role)
        system = specialist_system(role)
        user = specialist_user(
            role=role,
            state=state,
            observations=observations,
            round_number=1,
        )
        agent = create_react_agent(
            model=model,
            tools=tools,
            prompt=SystemMessage(content=system),
        )
        try:
            result = agent.invoke(
                {"messages": [HumanMessage(content=user)]},
                config={
                    "recursion_limit": 2 * ctx.settings.max_investigation_tool_steps + 6,
                },
            )
        except Exception as exc:  # noqa: BLE001 - model/tool failure is recorded
            errors.append({"node": "specialist", "agent": role, "error": f"{type(exc).__name__}: {exc}"})
            return {
                "errors": errors,
            }

        messages = result.get("messages", [])
        tool_events.extend(_record_tool_messages(ctx, messages))
        final = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        if final is None:
            errors.append({"node": "specialist", "agent": role, "error": "no model message produced"})
            return {"errors": errors}

        raw = _text(final.content)
        try:
            turn = parse_model(raw, SpecialistTurn)
        except OutputParseError as first_error:
            try:
                raw = _repair(
                    model=model,
                    original_messages=[SystemMessage(content=system), HumanMessage(content=user)],
                    bad_output=raw,
                    schema_name="SpecialistTurn",
                )
                turn = parse_model(raw, SpecialistTurn)
            except Exception as exc:  # noqa: BLE001
                errors.append(
                    {
                        "node": "specialist",
                        "agent": role,
                        "error": f"{first_error}; repair failed: {exc}",
                    }
                )
                return {
                    "errors": errors,
                    "tool_events": tool_events,
                    "evidence_refs": ctx.ledger.all(),
                }

        opinion = AgentOpinion(
            agent_id=role,
            round_number=round_number,
            hypotheses=_hypotheses_from_drafts(turn.hypotheses, agent_id=role, ctx=ctx),
            requested_evidence=turn.requested_evidence,
            proposed_next_actions=turn.proposed_next_actions,
        )
    else:
        model = ctx.llm.for_role(f"{role}.round2")
        system = critique_system(role)
        user = specialist_user(
            role=role,
            state=state,
            observations=observations,
            round_number=round_number,
            other_opinions=previous,
        )
        try:
            response = model.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        except Exception as exc:  # noqa: BLE001
            errors.append({"node": "specialist", "agent": role, "error": f"{type(exc).__name__}: {exc}"})
            return {"errors": errors}

        raw = _text(response.content)
        try:
            critique = parse_model(raw, CritiqueTurn)
        except OutputParseError as first_error:
            try:
                raw = _repair(
                    model=model,
                    original_messages=[SystemMessage(content=system), HumanMessage(content=user)],
                    bad_output=raw,
                    schema_name="CritiqueTurn",
                )
                critique = parse_model(raw, CritiqueTurn)
            except Exception as exc:  # noqa: BLE001
                errors.append(
                    {
                        "node": "specialist",
                        "agent": role,
                        "error": f"{first_error}; repair failed: {exc}",
                    }
                )
                return {"errors": errors}

        opinion = AgentOpinion(
            agent_id=role,
            round_number=round_number,
            hypotheses=_hypotheses_from_drafts(critique.revised_hypotheses, agent_id=role, ctx=ctx),
            critique_of_others=_critiques_from_drafts(critique.critique_of_others, ctx),
            requested_evidence=critique.requested_evidence,
            proposed_next_actions=critique.proposed_next_actions,
        )

    ctx.emit(
        "specialist",
        f"{role} produced {len(opinion.hypotheses)} hypothesis(es) in round {round_number}",
        agent=role,
        round=round_number,
    )

    return {
        "opinions": [opinion.model_dump()],
        "tool_events": tool_events,
        "errors": errors,
        "evidence_refs": ctx.ledger.all(),
    }


__all__ = ["run_specialist", "ROLE_TO_AGENT"]
