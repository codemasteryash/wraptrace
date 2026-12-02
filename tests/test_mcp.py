"""The MCP layer is a real client and a real stdio server.

The server runs as a separate process. These tests start it, list its tools over
MCP, call them, and verify that the allowlist and path policy still apply.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.mcp.access import MCPToolError
from app.runtime import RunRequest, build_context
from tests.helpers import FIXTURES, make_fixture_repo


def _context(settings_factory, repo: Path, tmp_path: Path, **overrides):
    settings = settings_factory(
        repository_root=repo,
        artifact_root=tmp_path / "artifacts",
        fixture_root=FIXTURES,
        warptrace_tools="fixture",
        **overrides,
    )
    request = RunRequest(
        run_id="WT-MCP-001",
        incident_text="throughput dropped after a configuration commit",
        repo_root=repo,
        existing_script_paths=["train.py"],
        training_command="python train.py --config configs/train.yaml",
    )
    return build_context(settings, request)


def test_mcp_tools_are_discovered_over_stdio_and_callable(settings_factory, tmp_path: Path) -> None:
    repo, _, _ = make_fixture_repo(tmp_path / "repo")
    ctx = _context(settings_factory, repo, tmp_path, warptrace_mcp_server="app.mcp.server")

    assert ctx.mcp is not None
    assert ctx.tools.allowed_names("code_specialist") == [
        "get_git_diff",
        "inspect_existing_script",
        "inspect_git_history",
        "list_repository_files",
        "read_repository_file",
        "repository_summary",
    ]
    assert "read_repository_file" not in ctx.tools.allowed_names("gpu_specialist")

    payload = ctx.tools.invoke("read_repository_file", path="train.py")
    assert payload["status"] == "ok"
    assert payload["path"] == "train.py"
    assert "def main" in payload["content"]
    assert len(payload["sha256"]) == 64

    listing = ctx.tools.invoke("list_repository_files", pattern="**/*.py")
    assert listing["status"] == "ok"
    assert "train.py" in listing["files"]

    summary = ctx.tools.invoke("repository_summary")
    assert summary["status"] == "ok"
    assert summary["python_files"] >= 1
    assert summary["head"]

    # The same tool must be callable through the LangChain interface that the
    # code specialist receives, because that is how it is actually used.
    agent_tool = ctx.tools.get("repository_summary").tool
    assert agent_tool.invoke({})["status"] == "ok"

    assert ctx.budgets.remaining("mcp_calls") == 16


def test_mcp_allowlist_limits_what_is_registered(settings_factory, tmp_path: Path) -> None:
    repo, _, _ = make_fixture_repo(tmp_path / "repo")
    ctx = _context(
        settings_factory,
        repo,
        tmp_path,
        warptrace_mcp_server="app.mcp.server",
        warptrace_mcp_tools="repository_summary",
    )

    assert "repository_summary" in ctx.tools.names()
    assert "read_repository_file" not in ctx.tools.names()


def test_mcp_path_escape_is_refused_by_the_server(settings_factory, tmp_path: Path) -> None:
    repo, _, _ = make_fixture_repo(tmp_path / "repo")
    ctx = _context(settings_factory, repo, tmp_path, warptrace_mcp_server="app.mcp.server")

    with pytest.raises(MCPToolError) as excinfo:
        ctx.tools.invoke("read_repository_file", path="../outside.txt")

    assert "escapes the approved repository" in str(excinfo.value)


def test_a_missing_mcp_server_is_a_hard_error(settings_factory, tmp_path: Path) -> None:
    repo, _, _ = make_fixture_repo(tmp_path / "repo")

    with pytest.raises(MCPToolError):
        _context(
            settings_factory,
            repo,
            tmp_path,
            warptrace_mcp_server="app.mcp.does_not_exist",
        )
