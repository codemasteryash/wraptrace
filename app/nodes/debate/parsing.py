"""Parsing helpers for model output.

Model text is untrusted input. These helpers extract a JSON object, validate it
against a schema, and raise a typed error when the model produced something else.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ValidationError

_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


class OutputParseError(ValueError):
    """The model's turn could not be parsed into the required schema."""


def content_text(content: Any) -> str:
    """Flatten a LangChain message body to text, including content blocks."""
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


def extract_json_object(text: str) -> dict[str, Any]:
    if not text or not text.strip():
        raise OutputParseError("empty model output")

    candidate = text.strip()
    fenced = _FENCE.search(candidate)
    if fenced:
        candidate = fenced.group(1).strip()

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise OutputParseError("no JSON object found in model output") from None
        try:
            payload = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as exc:
            raise OutputParseError(f"invalid JSON in model output: {exc}") from exc

    if not isinstance(payload, dict):
        raise OutputParseError("model output was not a JSON object")
    return payload


def parse_model[T: BaseModel](text: str, schema: type[T]) -> T:
    payload = extract_json_object(text)
    try:
        return schema.model_validate(payload)
    except ValidationError as exc:
        raise OutputParseError(f"model output did not match {schema.__name__}: {exc}") from exc


__all__ = ["OutputParseError", "extract_json_object", "parse_model"]
