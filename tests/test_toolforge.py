"""Toolforge is a real build-and-run pipeline, not a recorded promise.

Every test here executes the compiled subgraph against a real ``RunContext``. The
generated module is written to disk, compiled, and run in a separate Python
process by the sandbox stage. A rejected proposal is recorded as rejected
evidence; an accepted one is registered for the requesting agent and executed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.models.schemas import ToolProposal
from app.runtime import RunRequest, build_context
from app.toolforge.builder import compile_tool, scan_generated_source
from app.toolforge.graph import build_toolforge_graph
from app.toolforge.spec import ToolforgeValidationError, validate_toolforge_proposal
from tests.helpers import FIXTURES, make_fixture_repo


def _context(settings_factory, repo: Path, tmp_path: Path):
    settings = settings_factory(
        repository_root=repo,
        artifact_root=tmp_path / "artifacts",
        fixture_root=FIXTURES,
        warptrace_tools="fixture",
    )
    request = RunRequest(
        run_id="WT-TF-001",
        incident_text="throughput dropped after a configuration commit",
        repo_root=repo,
        existing_script_paths=["train.py"],
        training_command="python train.py --config configs/train.yaml",
    )
    return build_context(settings, request)


def _proposal(
    *,
    expression: dict[str, Any] | None = None,
    input_schema: dict[str, Any] | None = None,
    bindings: dict[str, str] | None = None,
    name: str = "speedup_ratio",
) -> ToolProposal:
    return ToolProposal(
        proposal_id="TP-1",
        requested_by="gpu_specialist",
        name=name,
        purpose="Compute the ratio between the current and baseline throughput measurements.",
        input_schema=input_schema
        or {
            "type": "object",
            "properties": {"current": {"type": "number"}, "baseline": {"type": "number"}},
            "required": ["current", "baseline"],
            "additionalProperties": False,
        },
        output_schema={
            "type": "object",
            "properties": {"value": {"type": "number"}},
            "required": ["value"],
            "additionalProperties": False,
        },
        risk_level="low",
        execution_type="pure",
        expression=expression
        or {
            "op": "div",
            "left": {"op": "input", "name": "current"},
            "right": {"op": "input", "name": "baseline"},
        },
        input_bindings=bindings
        or {
            "current": "reproduction_result.comparison.current_samples_per_second",
            "baseline": "reproduction_result.comparison.baseline_samples_per_second",
        },
    )


def _state(proposal: ToolProposal) -> dict[str, Any]:
    return {
        "consensus_plan": {"requested_tool": proposal.model_dump()},
        "reproduction_result": {
            "comparison": {
                "current_samples_per_second": 2574.82,
                "baseline_samples_per_second": 5532.21,
            }
        },
    }


def _run(settings_factory, tmp_path: Path, proposal: ToolProposal):
    repo, _, _ = make_fixture_repo(tmp_path / "repo")
    ctx = _context(settings_factory, repo, tmp_path)
    result = build_toolforge_graph().invoke(_state(proposal), context=ctx)
    return result, ctx


def test_a_valid_proposal_is_built_sandboxed_registered_and_executed(
    settings_factory, tmp_path: Path
) -> None:
    result, ctx = _run(settings_factory, tmp_path, _proposal())

    assert result["toolforge_result"]["status"] == "complete"
    assert result["toolforge_result"]["value"] == pytest.approx(2574.82 / 5532.21, rel=1e-9)
    assert result["forged_tools"] == ["speedup_ratio"]

    forge = result["toolforge"]
    assert forge["status"] == "complete"
    assert forge["validation"]["ok"] is True
    assert forge["validation"]["violations"] == []
    assert [run["case"] for run in forge["sandbox"]["runs"]] == ["synthetic", "actual"]
    assert forge["execution"]["value"] == pytest.approx(forge["sandbox"]["runs"][1]["value"], rel=1e-12)

    spec = ctx.tools.get("speedup_ratio")
    assert spec.origin == "toolforge"
    assert spec.agents == ("gpu_specialist",)
    assert spec.source_sha256 == forge["source_sha256"]
    assert Path(ctx.artifacts.path_for(forge["source_path"])).is_file()

    # The registered tool must work through the same LangChain tool interface
    # the specialist agent receives, not only through registry.invoke().
    agent_output = spec.tool.invoke({"current": 10.0, "baseline": 20.0})
    assert agent_output["status"] == "ok"
    assert agent_output["value"] == pytest.approx(0.5)

    evidence = ctx.ledger.by_key("toolforge.speedup_ratio.result")
    assert evidence is not None
    assert evidence["trusted"] is True
    assert evidence["weight"] == 1
    assert evidence["evidence_id"] == result["toolforge_result"]["evidence_id"]


def test_an_unsafe_binding_is_rejected_before_a_process_starts(settings_factory, tmp_path: Path) -> None:
    proposal = _proposal(
        bindings={
            "current": "os.environ.secret_token",
            "baseline": "reproduction_result.comparison.baseline_samples_per_second",
        }
    )
    result, ctx = _run(settings_factory, tmp_path, proposal)

    assert result["toolforge_result"]["status"] == "rejected"
    assert "forbidden root" in result["toolforge_result"]["reason"]
    assert "speedup_ratio" not in ctx.tools.names()
    assert result.get("forged_tools", []) == []

    evidence = ctx.ledger.by_key("toolforge.speedup_ratio.rejected")
    assert evidence is not None
    assert evidence["trusted"] is False
    assert evidence["weight"] == 0


def test_a_runtime_failure_is_caught_by_the_sandbox(settings_factory, tmp_path: Path) -> None:
    proposal = _proposal(
        name="zero_denominator",
        input_schema={
            "type": "object",
            "properties": {"current": {"type": "number"}},
            "required": ["current"],
            "additionalProperties": False,
        },
        expression={
            "op": "div",
            "left": {"op": "input", "name": "current"},
            "right": {
                "op": "sub",
                "left": {"op": "input", "name": "current"},
                "right": {"op": "const", "value": 2574.82},
            },
        },
        bindings={"current": "reproduction_result.comparison.current_samples_per_second"},
    )
    result, ctx = _run(settings_factory, tmp_path, proposal)

    assert result["toolforge_result"]["status"] == "rejected"
    assert "actual case failed" in result["toolforge_result"]["reason"]
    assert result["toolforge"]["sandbox"]["runs"][0]["ok"] is True
    assert result["toolforge"]["sandbox"]["runs"][-1]["ok"] is False
    assert "division by zero" in result["toolforge"]["sandbox"]["runs"][-1]["stderr"]
    assert "zero_denominator" not in ctx.tools.names()


def test_static_validation_rejects_an_undeclared_input() -> None:
    proposal = _proposal(
        expression={
            "op": "add",
            "left": {"op": "input", "name": "current"},
            "right": {"op": "input", "name": "invented"},
        }
    )

    with pytest.raises(ToolforgeValidationError) as excinfo:
        validate_toolforge_proposal(proposal, max_depth=8)

    assert "undeclared inputs" in str(excinfo.value)


def test_static_validation_rejects_high_risk_and_extra_properties() -> None:
    risky = _proposal().model_copy(deep=True)
    risky.risk_level = "high"
    with pytest.raises(ToolforgeValidationError) as excinfo:
        validate_toolforge_proposal(risky, max_depth=8)
    assert "low-risk" in str(excinfo.value)

    loose = _proposal().model_copy(deep=True)
    loose.input_schema = {
        "type": "object",
        "properties": {"current": {"type": "number"}, "baseline": {"type": "number"}},
        "required": ["current", "baseline"],
    }
    with pytest.raises(ToolforgeValidationError) as excinfo:
        validate_toolforge_proposal(loose, max_depth=8)
    assert "additionalProperties" in str(excinfo.value)


def test_generated_source_scanner_rejects_forbidden_constructs() -> None:
    proposals = _proposal()
    generated = compile_tool(proposals)

    assert scan_generated_source(generated.source) == []

    violations = scan_generated_source("import os\nos.system('echo pwned')\n")
    assert any("forbidden import" in item for item in violations)
    assert any("forbidden call" in item for item in violations)
