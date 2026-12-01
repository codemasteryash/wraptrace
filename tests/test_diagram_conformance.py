"""The diagram is a claim about the code, so it is tested like one.

``scripts/draw_graph.py`` declares its nodes and edges explicitly and refuses to
render an undeclared edge or to finish with a declared edge undrawn. These tests
close the loop against the graphs LangGraph actually compiles.
"""

from __future__ import annotations

from pathlib import Path

from app.graph.builder import build_graph
from app.nodes.debate.graph import build_debate_graph
from scripts import draw_graph


def _nodes(graph) -> set[str]:
    return {node for node in graph.get_graph().nodes if node not in {"__start__", "__end__"}}


def _edges(graph) -> set[tuple[str, str]]:
    return {(edge.source, edge.target) for edge in graph.get_graph().edges}


def _normalise(pairs: set[tuple[str, str]], mapping: dict[str, str]) -> set[tuple[str, str]]:
    return {(mapping.get(src, src), mapping.get(dst, dst)) for src, dst in pairs}


def test_main_diagram_matches_compiled_graph() -> None:
    draw_graph.build_layout()

    assert draw_graph.MAIN_NODE_KEYS - {"start", "end"} == _nodes(build_graph())
    assert _normalise(draw_graph.MAIN_EDGES, {"start": "__start__", "end": "__end__"}) == _edges(
        build_graph()
    )


def test_debate_diagram_matches_compiled_graph() -> None:
    draw_graph.build_layout()

    assert draw_graph.DEBATE_NODE_KEYS - {"d_start", "d_end"} == _nodes(build_debate_graph())
    assert _normalise(draw_graph.DEBATE_EDGES, {"d_start": "__start__", "d_end": "__end__"}) == _edges(
        build_debate_graph()
    )


def test_render_draws_every_declared_edge(tmp_path: Path) -> None:
    out = draw_graph.render(tmp_path / "graph.png")

    assert out.is_file()
    assert out.stat().st_size > 100_000
    assert draw_graph._drawn == draw_graph.MAIN_EDGES | draw_graph.DEBATE_EDGES
