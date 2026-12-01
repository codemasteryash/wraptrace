"""The investigation debate subgraph.

Shape:

    debate_entry ──Send×3──► gpu / ml / code specialists
                                   │
                            aggregate_opinions
                                   │
                    round < max ───┴──► increment_round ──Send×3──┐
                                   │                              │
                            consensus_round ◄─────────────────────┘
                                   │
                            decide_next
                             ├─ experiment ──► consensus_round
                             ├─ forge ───────► consensus_round
                             └─ exit ────────► END
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from app.graph.context import RunContext
from app.graph.state import WarpTraceState
from app.models.errors import BudgetExhausted
from app.nodes.debate.aggregate import aggregate_opinions
from app.nodes.debate.consensus import (
    after_aggregate,
    consensus_round,
    debate_entry,
    debate_exit,
    decide_next,
    fan_out,
    increment_round,
    run_experiment,
)
from app.nodes.debate.specialist import run_specialist


def after_increment(state: WarpTraceState, runtime: Runtime[RunContext]) -> Any:
    if state.get("debate_exit_reason"):
        return "consensus_round"
    return fan_out(state)


def forge_tool(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    """Placeholder until the Toolforge subgraph is wired.

    It refuses rather than pretending a tool was built. The consensus loop then
    continues with the refusal recorded, and the run exits honestly.
    """
    ctx = runtime.context
    try:
        ctx.budgets.consume("forged_tools")
    except BudgetExhausted as exc:
        return {
            "errors": [{"node": "forge_tool", "error": str(exc)}],
            "current_node": "forge_tool",
        }

    message = "tool forging is not enabled in this build; no tool was created"
    ctx.emit("forge_tool", message)
    return {
        "errors": [
            {
                "node": "forge_tool",
                "error": message,
            }
        ],
        "current_node": "forge_tool",
    }


def build_debate_graph():
    graph = StateGraph(WarpTraceState, context_schema=RunContext)

    graph.add_node("debate_entry", debate_entry)
    graph.add_node("gpu_specialist", run_specialist)
    graph.add_node("ml_specialist", run_specialist)
    graph.add_node("code_specialist", run_specialist)
    graph.add_node("aggregate_opinions", aggregate_opinions)
    graph.add_node("increment_round", increment_round)
    graph.add_node("consensus_round", consensus_round)
    graph.add_node("run_experiment", run_experiment)
    graph.add_node("forge_tool", forge_tool)
    graph.add_node("debate_exit", debate_exit)

    graph.add_edge(START, "debate_entry")
    graph.add_conditional_edges(
        "debate_entry",
        fan_out,
        ["gpu_specialist", "ml_specialist", "code_specialist"],
    )
    graph.add_edge(
        ["gpu_specialist", "ml_specialist", "code_specialist"],
        "aggregate_opinions",
    )
    graph.add_conditional_edges(
        "aggregate_opinions",
        after_aggregate,
        ["increment_round", "consensus_round"],
    )
    graph.add_conditional_edges(
        "increment_round",
        after_increment,
        ["gpu_specialist", "ml_specialist", "code_specialist", "consensus_round"],
    )
    graph.add_conditional_edges(
        "consensus_round",
        decide_next,
        {
            "run_experiment": "run_experiment",
            "forge_tool": "forge_tool",
            "debate_exit": "debate_exit",
        },
    )
    graph.add_edge("run_experiment", "consensus_round")
    graph.add_edge("forge_tool", "consensus_round")
    graph.add_edge("debate_exit", END)

    return graph.compile(name="warptrace-debate")


__all__ = ["build_debate_graph", "forge_tool"]
