"""Fixture frontier-model implementation.

A real ``BaseChatModel`` that replays a recorded turn sequence. Because it
implements the actual LangChain interface, ``ToolNode``, ``bind_tools`` and
``tools_condition`` behave exactly as they do against a live provider — the graph
cannot tell the difference.

A recording is an ordered list of turns:

    {
      "role": "gpu_specialist",
      "turns": [
        {"content": "", "tool_calls": [{"name": "collect_gpu_telemetry",
                                        "args": {"run_id": "WT-001"}, "id": "c1"}]},
        {"content": "{\\"hypotheses\\": [...]}"}
      ]
    }

Running out of turns raises ``FixtureExhausted``. It never repeats the last turn,
because a silent repeat would make a stuck loop look like a successful run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from app.config.providers import LayerMode
from app.models.errors import FixtureExhausted, FixtureMiss


class FixtureChatModel(BaseChatModel):
    role: str = "unknown"
    turns: list[dict[str, Any]] = Field(default_factory=list)
    cursor: int = 0
    recorded_model: str = "fixture"

    @property
    def _llm_type(self) -> str:
        return "warptrace-fixture"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN201 - interface match
        """Tools are already encoded in the recording; binding is a no-op."""
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.cursor >= len(self.turns):
            raise FixtureExhausted(f"role '{self.role}' exhausted {len(self.turns)} recorded turns")

        turn = self.turns[self.cursor]
        self.cursor += 1

        content = turn.get("content", "")
        raw_calls = turn.get("tool_calls") or []
        tool_calls = [
            {
                "name": call["name"],
                "args": call.get("args", {}),
                "id": call.get("id", f"call_{self.cursor}_{index}"),
                "type": "tool_call",
            }
            for index, call in enumerate(raw_calls)
        ]

        message = AIMessage(
            content=content,
            tool_calls=tool_calls,
            response_metadata={"fixture": True, "role": self.role, "turn": self.cursor - 1},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


class FixtureLLMFactory:
    """One model instance per role for the lifetime of a run.

    Caching is not an optimisation. A role may be invoked more than once in a
    run (the consensus orchestrator is called before and after an experiment),
    and each call must consume the *next* recorded turn. A fresh model per call
    would replay turn one forever and turn a stalled debate into a green run.
    """

    mode = LayerMode.FIXTURE

    def __init__(self, fixture_root: Path):
        self._root = fixture_root
        self._models: dict[str, FixtureChatModel] = {}

    def for_role(self, role: str) -> BaseChatModel:
        cached = self._models.get(role)
        if cached is not None:
            return cached

        path = self._root / f"{role}.json"
        if not path.is_file():
            raise FixtureMiss("llm.for_role", role, [p.stem for p in sorted(self._root.glob("*.json"))])

        payload = json.loads(path.read_text(encoding="utf-8"))
        turns = payload.get("turns")
        if not isinstance(turns, list) or not turns:
            raise FixtureMiss("llm.for_role", f"{role}: no turns recorded")

        model = FixtureChatModel(
            role=role,
            turns=turns,
            recorded_model=str(payload.get("model", "fixture")),
        )
        self._models[role] = model
        return model


__all__ = ["FixtureChatModel", "FixtureLLMFactory"]
