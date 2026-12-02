"""What Toolforge is allowed to build.

The model never writes Python. It proposes a small expression over numeric
inputs, plus a JSON Schema, plus a mapping from each input to a value that
already exists in the run. This module is the static gate:

* only the documented numeric operations are accepted;
* every input is declared, bound, and actually used;
* the output is exactly one finite number;
* the risk and execution class are restricted to ``low`` / ``pure``.

Anything else is rejected before a file is written or a process is started.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from app.models.schemas import ToolProposal

_NAME = re.compile(r"^[a-z][a-z0-9_]{2,40}$")
_BINDING = re.compile(r"^[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)+$")

_ALLOWED_ROOTS = frozenset(
    {
        "reproduction_result",
        "incident_metadata",
        "specialist_decision",
        "verification_result",
    }
)

_MAX_NODES = 32


class ToolforgeValidationError(ValueError):
    """The proposal is not a legal Toolforge tool."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


@dataclass(frozen=True)
class ExpressionInfo:
    inputs: frozenset[str]
    nodes: int
    depth: int


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(float(value))


def _validate_expression(node: Any, *, depth: int, max_depth: int, inputs: set[str]) -> tuple[int, int]:
    if depth > max_depth:
        raise ToolforgeValidationError([f"expression exceeds maximum depth {max_depth}"])
    if not isinstance(node, dict):
        raise ToolforgeValidationError(["expression node must be an object"])

    op = node.get("op")
    if op == "input":
        name = node.get("name")
        if not isinstance(name, str) or not name:
            raise ToolforgeValidationError(["input node requires a name"])
        inputs.add(name)
        return 1, depth
    if op == "const":
        if not _is_number(node.get("value")):
            raise ToolforgeValidationError(["const node requires a finite numeric value"])
        return 1, depth
    if op in {"add", "sub", "mul", "div"}:
        left_nodes, left_depth = _validate_expression(
            node.get("left"), depth=depth + 1, max_depth=max_depth, inputs=inputs
        )
        right_nodes, right_depth = _validate_expression(
            node.get("right"), depth=depth + 1, max_depth=max_depth, inputs=inputs
        )
        return 1 + left_nodes + right_nodes, max(left_depth, right_depth)

    raise ToolforgeValidationError([f"unsupported expression op: {op!r}"])


def inspect_expression(node: Any, *, max_depth: int) -> ExpressionInfo:
    inputs: set[str] = set()
    nodes, actual_depth = _validate_expression(node, depth=1, max_depth=max_depth, inputs=inputs)
    if nodes > _MAX_NODES:
        raise ToolforgeValidationError([f"expression has {nodes} nodes; maximum is {_MAX_NODES}"])
    return ExpressionInfo(inputs=frozenset(inputs), nodes=nodes, depth=actual_depth)


def _schema_properties(schema: Any) -> tuple[dict[str, Any], set[str], list[str]]:
    errors: list[str] = []
    if not isinstance(schema, dict) or schema.get("type") != "object":
        return {}, set(), ["input_schema must be a JSON object schema"]
    properties = schema.get("properties")
    required = schema.get("required")
    if not isinstance(properties, dict) or not properties:
        return {}, set(), ["input_schema.properties must be a non-empty object"]
    if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
        errors.append("input_schema.required must be a list of names")
        required = []
    if schema.get("additionalProperties") is not False:
        errors.append("input_schema.additionalProperties must be false")

    seen: set[str] = set()
    for name, spec in properties.items():
        if not isinstance(name, str) or not _BINDING.match(f"x.{name}"):
            errors.append(f"input name is not a simple identifier: {name!r}")
            continue
        seen.add(name)
        if not isinstance(spec, dict) or spec.get("type") not in {"number", "integer"}:
            errors.append(f"input {name!r} must be numeric")
    if set(required) != seen:
        errors.append("every declared input must be required")
    return properties, seen, errors


def validate_output_schema(schema: Any) -> list[str]:
    expected = {
        "type": "object",
        "properties": {"value": {"type": "number"}},
        "required": ["value"],
        "additionalProperties": False,
    }
    return [] if schema == expected else ["output_schema must be exactly {'value': number}"]


def validate_toolforge_proposal(proposal: ToolProposal, *, max_depth: int) -> ExpressionInfo:
    errors: list[str] = []

    if not _NAME.match(proposal.name):
        errors.append("name must match ^[a-z][a-z0-9_]{2,40}$")
    if proposal.risk_level != "low":
        errors.append("only low-risk tools may be forged")
    if proposal.execution_type != "pure":
        errors.append("only pure tools may be forged")
    if len(proposal.purpose.strip()) < 10:
        errors.append("purpose must describe the tool in at least 10 characters")
    if not proposal.proposal_id:
        errors.append("proposal_id is required")

    properties, input_names, schema_errors = _schema_properties(proposal.input_schema)
    errors.extend(schema_errors)
    errors.extend(validate_output_schema(proposal.output_schema))

    if not isinstance(proposal.input_bindings, dict):
        errors.append("input_bindings must be an object")
        bindings: dict[str, str] = {}
    else:
        bindings = proposal.input_bindings
    if set(bindings) != input_names:
        errors.append("input_bindings must bind every declared input exactly once")
    for name, path in bindings.items():
        if not isinstance(path, str) or not _BINDING.match(path):
            errors.append(f"binding for {name!r} is not a dotted selector")
            continue
        root = path.split(".", 1)[0]
        if root not in _ALLOWED_ROOTS:
            errors.append(f"binding for {name!r} uses a forbidden root {root!r}")

    try:
        info = inspect_expression(proposal.expression, max_depth=max_depth)
    except ToolforgeValidationError as exc:
        errors.extend(exc.errors)
        info = ExpressionInfo(inputs=frozenset(), nodes=0, depth=0)

    if info.inputs != input_names:
        missing = sorted(info.inputs - input_names)
        unused = sorted(input_names - info.inputs)
        if missing:
            errors.append(f"expression references undeclared inputs: {missing}")
        if unused:
            errors.append(f"declared inputs are not used by the expression: {unused}")

    if errors:
        raise ToolforgeValidationError(errors)
    return info


def resolve_binding(state: dict[str, Any], path: str) -> Any:
    """Resolve a dotted binding inside state. Lists and arbitrary attributes are not traversed."""
    current: Any = state
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def numeric_binding(state: dict[str, Any], path: str) -> float | None:
    value = resolve_binding(state, path)
    return float(value) if _is_number(value) else None


__all__ = [
    "ExpressionInfo",
    "ToolforgeValidationError",
    "inspect_expression",
    "numeric_binding",
    "resolve_binding",
    "validate_output_schema",
    "validate_toolforge_proposal",
]
