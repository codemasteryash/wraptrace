"""Run assembly.

Everything that decides *which* implementation a run gets lives here, and every
node above it sees only ports. That is what makes fixture and live runs the same
pipeline rather than two pipelines that happen to share names.

The runtime also owns the two things a graph must never own: credentials and
budgets. Both live in ``RunContext``, outside the checkpoint.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config.providers import ConfigError, LayerMode, ProviderModes, resolve_modes
from app.config.settings import Settings
from app.evidence.artifacts import FileArtifactStore
from app.evidence.ledger import EvidenceLedger
from app.graph.builder import build_graph
from app.graph.context import BudgetTracker, RunContext
from app.models.llm_fixture import FixtureLLMFactory
from app.models.llm_live import LiveLLMFactory
from app.models.sie_fixture import FixtureSIE
from app.models.sie_live import LiveSIE
from app.tools.policy import PathPolicy
from app.tools.registry import ToolDeps, build_tool_registry

_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


@dataclass
class RunRequest:
    run_id: str
    incident_text: str
    repo_root: Path
    existing_script_paths: list[str] = field(default_factory=list)
    base_sha: str | None = None
    target_sha: str | None = None
    training_command: str | None = None
    log_path: str | None = None

    @classmethod
    def from_incident(cls, payload: dict[str, Any], settings: Settings) -> RunRequest:
        run_id = str(payload.get("incident_id") or payload.get("run_id") or "").strip()
        if not _RUN_ID.match(run_id):
            raise ConfigError("incident_id must be 1-64 characters of letters, digits, '-' or '_'")

        text = str(payload.get("text") or payload.get("incident_text") or "").strip()
        if not text:
            raise ConfigError("incident text is required")

        repo_value = payload.get("repo_root") or settings.repository_root
        repo_root = Path(repo_value)
        if not repo_root.is_absolute():
            repo_root = (settings.fixture_root.parent / repo_root).resolve()

        scripts = payload.get("existing_script_paths") or []
        if not isinstance(scripts, list) or not all(isinstance(item, str) for item in scripts):
            raise ConfigError("existing_script_paths must be a list of repository-relative paths")

        return cls(
            run_id=run_id,
            incident_text=text,
            repo_root=repo_root,
            existing_script_paths=list(scripts),
            base_sha=payload.get("base_sha"),
            target_sha=payload.get("target_sha"),
            training_command=payload.get("training_command"),
            log_path=payload.get("log_path"),
        )


def initial_state(request: RunRequest) -> dict[str, Any]:
    return {
        "run_id": request.run_id,
        "incident_text": request.incident_text,
        "repo_root": str(request.repo_root),
        "existing_script_paths": request.existing_script_paths,
        "base_sha": request.base_sha,
        "target_sha": request.target_sha,
        "training_command": request.training_command,
        "log_path": request.log_path,
    }


def _build_sie(settings: Settings, modes: ProviderModes):
    if modes.sie is LayerMode.LIVE:
        return LiveSIE(settings)
    return FixtureSIE(settings.fixtures_sie)


def _build_llm(settings: Settings, modes: ProviderModes):
    if modes.llm is LayerMode.LIVE:
        return LiveLLMFactory(settings)
    return FixtureLLMFactory(settings.fixtures_llm)


def build_context(
    settings: Settings,
    request: RunRequest,
    *,
    modes: ProviderModes | None = None,
    existing_evidence: list[dict[str, Any]] | None = None,
) -> RunContext:
    settings.ensure_dirs()
    resolved = modes or resolve_modes(settings)

    artifacts = FileArtifactStore(settings.artifact_root)
    policy = PathPolicy(request.repo_root)
    sie = _build_sie(settings, resolved)
    llm = _build_llm(settings, resolved)

    deps = ToolDeps(
        run_id=request.run_id,
        repo_root=request.repo_root,
        fixture_root=settings.fixture_root,
        artifacts=artifacts,
        policy=policy,
        modes=resolved,
        settings=settings,
        training_command=request.training_command,
        log_path=request.log_path,
    )
    tools = build_tool_registry(deps)

    return RunContext(
        run_id=request.run_id,
        settings=settings,
        modes=resolved,
        sie=sie,
        llm=llm,
        tools=tools,
        policy=policy,
        artifacts=artifacts,
        ledger=EvidenceLedger(request.run_id, resolved.sie, existing_evidence or []),
        budgets=BudgetTracker(
            limits={
                "specialist_calls": settings.max_specialist_calls,
                "debate_rounds": settings.max_debate_rounds,
                "forged_tools": settings.max_forged_tools,
                "experiments": settings.max_experiments,
            }
        ),
        repo_root=request.repo_root,
    )


def run_config(run_id: str, *, recursion_limit: int = 100) -> dict[str, Any]:
    return {
        "configurable": {"thread_id": run_id},
        "recursion_limit": recursion_limit,
    }


def build_runtime(
    settings: Settings,
    request: RunRequest,
    *,
    checkpointer: Any = None,
    modes: ProviderModes | None = None,
    existing_evidence: list[dict[str, Any]] | None = None,
):
    context = build_context(
        settings,
        request,
        modes=modes,
        existing_evidence=existing_evidence,
    )
    graph = build_graph(checkpointer=checkpointer)
    return graph, context


__all__ = [
    "RunRequest",
    "build_context",
    "build_runtime",
    "initial_state",
    "run_config",
]
