"""Tool registry.

Tools are constructed per run, bound to that run's repository, artifacts and
policy. An agent is handed *only* the tools it is permitted to use, so tool
permission is enforced by construction rather than by prompting.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool

from app.config.providers import LayerMode, ProviderModes
from app.config.settings import Settings
from app.evidence.artifacts import FileArtifactStore
from app.tools.policy import PathPolicy


@dataclass
class ToolDeps:
    run_id: str
    repo_root: Path
    fixture_root: Path
    artifacts: FileArtifactStore
    policy: PathPolicy
    modes: ProviderModes
    settings: Settings
    training_command: str | None = None
    log_path: str | None = None

    @property
    def tools_mode(self) -> LayerMode:
        return self.modes.tools

    def fixture_run_file(self, run_id: str, name: str) -> Path:
        return self.fixture_root / "runs" / run_id / name


@dataclass
class ToolSpec:
    name: str
    tool: BaseTool
    permission_level: int
    agents: tuple[str, ...]
    description: str
    fn: Callable[..., dict[str, Any]] = field(repr=False, default=None)  # type: ignore[assignment]


class ToolRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def add(
        self,
        *,
        name: str,
        description: str,
        fn: Callable[..., dict[str, Any]],
        permission_level: int,
        agents: tuple[str, ...],
    ) -> None:
        if permission_level > 1:
            raise ValueError(f"tool {name}: permission level {permission_level} cannot be exposed to agents")
        tool = StructuredTool.from_function(func=fn, name=name, description=description)
        self._specs[name] = ToolSpec(
            name=name,
            tool=tool,
            permission_level=permission_level,
            agents=agents,
            description=description,
            fn=fn,
        )

    def names(self) -> list[str]:
        return sorted(self._specs)

    def get(self, name: str) -> ToolSpec:
        if name not in self._specs:
            raise KeyError(f"unknown tool: {name}")
        return self._specs[name]

    def for_agent(self, agent_id: str) -> list[BaseTool]:
        return [spec.tool for spec in self._specs.values() if agent_id in spec.agents]

    def allowed_names(self, agent_id: str) -> list[str]:
        return sorted(spec.name for spec in self._specs.values() if agent_id in spec.agents)

    def invoke(self, name: str, **kwargs: Any) -> dict[str, Any]:
        spec = self.get(name)
        return spec.fn(**kwargs)

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "permission_level": spec.permission_level,
                "agents": list(spec.agents),
            }
            for spec in self._specs.values()
        ]


def build_tool_registry(deps: ToolDeps) -> ToolRegistry:
    from app.tools.git_tools import register_git_tools
    from app.tools.gpu_tools import register_gpu_tools
    from app.tools.training_tools import register_training_tools

    registry = ToolRegistry()
    register_git_tools(registry, deps)
    register_gpu_tools(registry, deps)
    register_training_tools(registry, deps)
    return registry
