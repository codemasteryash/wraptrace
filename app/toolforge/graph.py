"""The Toolforge subgraph.

Pipeline:

    tool_proposal -> tool_builder -> tool_validator -> tool_sandbox
                  -> tool_register -> tool_execute -> tool_evidence

The pipeline is linear on purpose. A stage that cannot continue records a
rejection and later stages become no-ops; the rejection is still written to the
evidence ledger, so a failed forge is visible rather than silently skipped.

What is forged is a *pure numeric expression* over values that already exist in
the run. The model supplies the expression tree, schema and bindings. It never
supplies Python source, a command, a path, or a network target.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, ValidationError, create_model

from app.graph.context import RunContext
from app.graph.state import WarpTraceState
from app.models.errors import BudgetExhausted
from app.models.schemas import ToolProposal
from app.nodes.common import add_evidence, evidence_snapshot
from app.toolforge.builder import compile_tool, expression_digest, scan_generated_source
from app.toolforge.sandbox import actual_inputs, run_generated_tool, smoke_test
from app.toolforge.spec import validate_toolforge_proposal

_AGENTS = {"gpu_specialist", "ml_specialist", "code_specialist"}
_ACTIVE = {"proposed", "built", "validated", "sandboxed", "registered", "executed"}


def _forge(state: WarpTraceState) -> dict[str, Any]:
    return dict(state.get("toolforge") or {})


def _proposal(forge: dict[str, Any]) -> ToolProposal | None:
    raw = forge.get("proposal")
    if not raw:
        return None
    try:
        return ToolProposal.model_validate(raw)
    except ValidationError:
        return None


def _reject(forge: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        **forge,
        "status": "rejected",
        "reason": reason,
        "current_node": "toolforge",
    }


def _can_continue(forge: dict[str, Any], expected: str) -> bool:
    return forge.get("status") == expected


def tool_proposal(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    raw = (state.get("consensus_plan") or {}).get("requested_tool")

    try:
        ctx.budgets.consume("forged_tools")
    except BudgetExhausted as exc:
        forge = _reject({"proposal": raw or {}}, str(exc))
        ctx.emit("tool_proposal", f"Toolforge refused: {exc}", status="rejected")
        return {
            "toolforge": forge,
            "toolforge_result": {"status": "rejected", "reason": str(exc)},
            "errors": [{"node": "tool_proposal", "error": str(exc)}],
            "current_node": "tool_proposal",
        }

    if raw is None:
        reason = "FORGE_TOOL was selected without a tool proposal"
        forge = _reject({}, reason)
        ctx.emit("tool_proposal", reason, status="rejected")
        return {
            "toolforge": forge,
            "toolforge_result": {"status": "rejected", "reason": reason},
            "errors": [{"node": "tool_proposal", "error": reason}],
            "current_node": "tool_proposal",
        }

    try:
        proposal = ToolProposal.model_validate(raw)
    except ValidationError as exc:
        reason = f"tool proposal could not be validated: {exc}"
        forge = _reject({"proposal": raw}, reason)
        ctx.emit("tool_proposal", reason, status="rejected")
        return {
            "toolforge": forge,
            "toolforge_result": {"status": "rejected", "reason": reason},
            "errors": [{"node": "tool_proposal", "error": reason}],
            "current_node": "tool_proposal",
        }

    if proposal.requested_by not in _AGENTS:
        reason = f"agent {proposal.requested_by!r} may not request a tool"
        forge = _reject({"proposal": proposal.model_dump()}, reason)
        ctx.emit("tool_proposal", reason, status="rejected")
        return {
            "toolforge": forge,
            "toolforge_result": {"status": "rejected", "reason": reason},
            "errors": [{"node": "tool_proposal", "error": reason}],
            "current_node": "tool_proposal",
        }

    proposal.status = "PROPOSED"
    forge = {
        "status": "proposed",
        "proposal": proposal.model_dump(),
        "reason": None,
    }
    ctx.emit(
        "tool_proposal",
        f"{proposal.requested_by} proposed {proposal.name}",
        tool=proposal.name,
        status="proposed",
    )
    return {
        "toolforge": forge,
        "tool_proposals": [proposal.model_dump()],
        "current_node": "tool_proposal",
    }


def tool_builder(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    forge = _forge(state)
    if not _can_continue(forge, "proposed"):
        return {"current_node": "tool_builder"}

    proposal = _proposal(forge)
    if proposal is None:
        return {
            "toolforge": _reject(forge, "proposal disappeared before build"),
            "current_node": "tool_builder",
        }

    try:
        info = validate_toolforge_proposal(
            proposal,
            max_depth=ctx.settings.toolforge_max_expression_depth,
        )
        generated = compile_tool(proposal, expression_sha256=expression_digest(proposal))
    except Exception as exc:  # noqa: BLE001 - validation failure is a result
        reason = f"static validation failed: {exc}"
        ctx.emit("tool_builder", reason, tool=proposal.name, status="rejected")
        return {"toolforge": _reject(forge, reason), "current_node": "tool_builder"}

    violations = scan_generated_source(generated.source)
    if violations:
        reason = f"generated source rejected: {violations}"
        ctx.emit("tool_builder", reason, tool=proposal.name, status="rejected")
        return {"toolforge": _reject(forge, reason), "current_node": "tool_builder"}

    source_ref = ctx.artifacts.write_text(ctx.run_id, f"toolforge/{proposal.name}.py", generated.source)
    proposal.status = "BUILT"
    built = {
        **forge,
        "status": "built",
        "proposal": proposal.model_dump(),
        "source_path": source_ref,
        "source_sha256": generated.sha256,
        "expression_sha256": expression_digest(proposal),
        "expression": {
            "nodes": info.nodes,
            "depth": info.depth,
            "inputs": sorted(info.inputs),
        },
    }
    ctx.emit(
        "tool_builder",
        f"built {proposal.name} ({info.nodes} expression nodes)",
        tool=proposal.name,
        sha256=generated.sha256[:16],
        status="built",
    )
    return {
        "toolforge": built,
        "tool_proposals": [proposal.model_dump()],
        "current_node": "tool_builder",
    }


def tool_validator(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    forge = _forge(state)
    if not _can_continue(forge, "built"):
        return {"current_node": "tool_validator"}

    proposal = _proposal(forge)
    source_ref = str(forge.get("source_path") or "")
    if proposal is None or not source_ref:
        return {
            "toolforge": _reject(forge, "built tool is missing its proposal or source"),
            "current_node": "tool_validator",
        }

    try:
        info = validate_toolforge_proposal(
            proposal,
            max_depth=ctx.settings.toolforge_max_expression_depth,
        )
        source = Path(ctx.artifacts.path_for(source_ref)).read_text(encoding="utf-8")
        violations = scan_generated_source(source)
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if digest != forge.get("source_sha256"):
            violations.append("source digest changed after the build stage")
    except Exception as exc:  # noqa: BLE001
        return {
            "toolforge": _reject(forge, f"validation failed: {exc}"),
            "current_node": "tool_validator",
        }

    validation = {
        "ok": not violations,
        "violations": violations,
        "source_sha256": digest,
        "expression_nodes": info.nodes,
        "expression_depth": info.depth,
        "inputs": sorted(info.inputs),
    }
    validation_ref = ctx.artifacts.write_json(
        ctx.run_id, f"toolforge/{proposal.name}.validation.json", validation
    )
    if violations:
        ctx.emit("tool_validator", f"rejected {proposal.name}", tool=proposal.name, status="rejected")
        return {
            "toolforge": {**_reject(forge, "; ".join(violations)), "validation": validation},
            "current_node": "tool_validator",
        }

    proposal.status = "VALIDATED"
    ctx.emit("tool_validator", f"validated {proposal.name}", tool=proposal.name, status="validated")
    return {
        "toolforge": {
            **forge,
            "status": "validated",
            "proposal": proposal.model_dump(),
            "validation": validation,
            "validation_path": validation_ref,
        },
        "tool_proposals": [proposal.model_dump()],
        "current_node": "tool_validator",
    }


def tool_sandbox(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    forge = _forge(state)
    if not _can_continue(forge, "validated"):
        return {"current_node": "tool_sandbox"}

    proposal = _proposal(forge)
    source_ref = str(forge.get("source_path") or "")
    if proposal is None or not source_ref:
        return {
            "toolforge": _reject(forge, "validated tool is missing its proposal or source"),
            "current_node": "tool_sandbox",
        }

    source_path = Path(ctx.artifacts.path_for(source_ref))
    workdir = ctx.settings.artifact_root / "toolforge" / ctx.run_id / "sandbox"
    report = smoke_test(
        source_path,
        proposal,
        state=dict(state),
        timeout_s=ctx.settings.toolforge_timeout_s,
        workdir=workdir,
    )
    report_ref = ctx.artifacts.write_json(
        ctx.run_id,
        f"toolforge/{proposal.name}.sandbox.json",
        {"ok": report.ok, "error": report.error, "runs": report.runs},
    )
    if not report.ok:
        reason = f"sandbox validation failed: {report.error}"
        ctx.emit("tool_sandbox", reason, tool=proposal.name, status="rejected")
        return {
            "toolforge": {
                **_reject(forge, reason),
                "sandbox": {"ok": False, "error": report.error, "runs": report.runs},
                "sandbox_path": report_ref,
            },
            "current_node": "tool_sandbox",
        }

    proposal.status = "SANDBOXED"
    ctx.emit(
        "tool_sandbox",
        f"{proposal.name} passed {len(report.runs)} sandbox case(s)",
        tool=proposal.name,
        status="sandboxed",
        runs=len(report.runs),
    )
    return {
        "toolforge": {
            **forge,
            "status": "sandboxed",
            "proposal": proposal.model_dump(),
            "sandbox": {"ok": True, "error": None, "runs": report.runs},
            "sandbox_path": report_ref,
        },
        "tool_proposals": [proposal.model_dump()],
        "current_node": "tool_sandbox",
    }


def _args_model(proposal: ToolProposal) -> type[BaseModel]:
    fields: dict[str, Any] = {
        name: (float, ...) for name in sorted(proposal.input_schema.get("properties", {}))
    }
    return create_model(f"{proposal.name}_args", **fields)


def tool_register(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    forge = _forge(state)
    if not _can_continue(forge, "sandboxed"):
        return {"current_node": "tool_register"}

    proposal = _proposal(forge)
    source_ref = str(forge.get("source_path") or "")
    if proposal is None or not source_ref:
        return {
            "toolforge": _reject(forge, "sandboxed tool is missing its proposal or source"),
            "current_node": "tool_register",
        }

    source_path = Path(ctx.artifacts.path_for(source_ref))
    workdir = ctx.settings.artifact_root / "toolforge" / ctx.run_id / "execute"

    def generated_tool(**kwargs: Any) -> dict[str, Any]:
        try:
            ctx.budgets.consume("generated_tool_calls")
        except BudgetExhausted as exc:
            return {"status": "error", "reason": str(exc)}
        result = run_generated_tool(
            source_path,
            kwargs,
            timeout_s=ctx.settings.toolforge_timeout_s,
            workdir=workdir,
        )
        ctx.metric("toolforge_calls", tool=proposal.name)
        if not result.ok:
            return {"status": "error", "tool": proposal.name, "reason": result.error}
        return {"status": "ok", "tool": proposal.name, "value": result.value}

    try:
        ctx.tools.add_generated(
            name=proposal.name,
            description=proposal.purpose,
            fn=generated_tool,
            agents=(proposal.requested_by,),
            artifact_path=source_ref,
            source_sha256=str(forge.get("source_sha256")),
            args_schema=_args_model(proposal),
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "toolforge": _reject(forge, f"registration failed: {exc}"),
            "current_node": "tool_register",
        }

    proposal.status = "REGISTERED"
    ctx.emit(
        "tool_register",
        f"registered {proposal.name} for {proposal.requested_by}",
        tool=proposal.name,
        status="registered",
        agent=proposal.requested_by,
        source_sha256=str(forge.get("source_sha256"))[:16],
    )
    return {
        "toolforge": {
            **forge,
            "status": "registered",
            "proposal": proposal.model_dump(),
            "registered_for": proposal.requested_by,
        },
        "tool_proposals": [proposal.model_dump()],
        "forged_tools": [proposal.name],
        "current_node": "tool_register",
    }


def tool_execute(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    forge = _forge(state)
    if not _can_continue(forge, "registered"):
        return {"current_node": "tool_execute"}

    proposal = _proposal(forge)
    if proposal is None:
        return {
            "toolforge": _reject(forge, "registered tool is missing its proposal"),
            "current_node": "tool_execute",
        }

    values, missing = actual_inputs(proposal, dict(state))
    if missing:
        return {
            "toolforge": _reject(forge, f"unresolved input bindings: {missing}"),
            "current_node": "tool_execute",
        }

    result = ctx.tools.invoke(proposal.name, **values)
    if result.get("status") != "ok":
        return {
            "toolforge": _reject(forge, f"registered tool failed: {result.get('reason')}"),
            "current_node": "tool_execute",
        }

    expected = None
    for run in (forge.get("sandbox") or {}).get("runs", []):
        if run.get("case") == "actual":
            expected = run.get("value")
            break
    if expected is not None and abs(float(expected) - float(result["value"])) > 1e-9:
        return {
            "toolforge": _reject(
                forge,
                f"registered tool is not reproducible: sandbox={expected}, execution={result['value']}",
            ),
            "current_node": "tool_execute",
        }

    proposal.status = "REGISTERED"
    ctx.emit(
        "tool_execute",
        f"{proposal.name} -> {result['value']}",
        tool=proposal.name,
        status="executed",
        value=result["value"],
        inputs=values,
    )
    return {
        "toolforge": {
            **forge,
            "status": "executed",
            "proposal": proposal.model_dump(),
            "execution": {"inputs": values, "value": result["value"]},
        },
        "current_node": "tool_execute",
    }


def tool_evidence(state: WarpTraceState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    ctx = runtime.context
    forge = _forge(state)
    proposal = _proposal(forge)

    if forge.get("status") == "executed" and proposal is not None:
        execution = forge.get("execution") or {}
        evidence = add_evidence(
            ctx,
            key=f"toolforge.{proposal.name}.result",
            kind="toolforge",
            source="toolforge-sandbox",
            summary=(
                f"forged tool {proposal.name} -> {execution.get('value')} from {execution.get('inputs')}"
            ),
            weight_class="extraction",
            detail={
                "tool": proposal.name,
                "requested_by": proposal.requested_by,
                "expression": forge.get("expression"),
                "inputs": execution.get("inputs"),
                "value": execution.get("value"),
                "source_path": forge.get("source_path"),
                "source_sha256": forge.get("source_sha256"),
                "validation": forge.get("validation"),
                "sandbox": forge.get("sandbox"),
            },
            artifact_path=forge.get("source_path"),
            trusted=True,
            source_mode=ctx.modes.tools,
        )
        forge = {**forge, "status": "complete", "evidence_id": evidence["evidence_id"]}
        result = {
            "status": "complete",
            "tool": proposal.name,
            "value": execution.get("value"),
            "evidence_id": evidence["evidence_id"],
            "source_sha256": forge.get("source_sha256"),
        }
        ctx.emit(
            "tool_evidence",
            f"toolforge evidence recorded for {proposal.name}",
            tool=proposal.name,
            status="complete",
            evidence_id=evidence["evidence_id"],
        )
    else:
        reason = str(forge.get("reason") or "toolforge did not complete")
        name = proposal.name if proposal else "unnamed"
        evidence = add_evidence(
            ctx,
            key=f"toolforge.{name}.rejected",
            kind="toolforge",
            source="toolforge-static-gate",
            summary=f"toolforge rejected {name}: {reason}",
            weight_class="assertion",
            detail={"reason": reason, "toolforge": forge},
            trusted=False,
            source_mode=ctx.modes.tools,
        )
        forge = {**forge, "status": "rejected", "reason": reason, "evidence_id": evidence["evidence_id"]}
        result = {
            "status": "rejected",
            "tool": name,
            "reason": reason,
            "evidence_id": evidence["evidence_id"],
        }
        ctx.emit("tool_evidence", f"toolforge rejection recorded: {reason}", status="rejected")

    artifact = ctx.artifacts.write_json(ctx.run_id, "toolforge.json", forge)
    return {
        "toolforge": forge,
        "toolforge_result": {**result, "artifact_path": artifact},
        "current_node": "tool_evidence",
        **evidence_snapshot(ctx),
    }


def build_toolforge_graph():
    graph = StateGraph(WarpTraceState, context_schema=RunContext)
    graph.add_node("tool_proposal", tool_proposal)
    graph.add_node("tool_builder", tool_builder)
    graph.add_node("tool_validator", tool_validator)
    graph.add_node("tool_sandbox", tool_sandbox)
    graph.add_node("tool_register", tool_register)
    graph.add_node("tool_execute", tool_execute)
    graph.add_node("tool_evidence", tool_evidence)

    graph.add_edge(START, "tool_proposal")
    graph.add_edge("tool_proposal", "tool_builder")
    graph.add_edge("tool_builder", "tool_validator")
    graph.add_edge("tool_validator", "tool_sandbox")
    graph.add_edge("tool_sandbox", "tool_register")
    graph.add_edge("tool_register", "tool_execute")
    graph.add_edge("tool_execute", "tool_evidence")
    graph.add_edge("tool_evidence", END)
    return graph.compile(name="warptrace-toolforge")


__all__ = [
    "build_toolforge_graph",
    "tool_proposal",
    "tool_builder",
    "tool_validator",
    "tool_sandbox",
    "tool_register",
    "tool_execute",
    "tool_evidence",
]
