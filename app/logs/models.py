"""Typed log-intelligence records.

The pipeline stores these as ``model_dump()`` dictionaries because the graph
checkpointer must be able to serialise everything it holds. The models exist so
the boundary is validated once, at construction, rather than re-checked in every
node and prompt.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore")


class LogFileRecord(_Base):
    path: str
    source: str = "current"
    run_id: str | None = None
    size_bytes: int = 0
    line_count: int = 0
    sha256: str = ""
    truncated: bool = False
    redactions: int = 0
    artifact_path: str | None = None
    error: str | None = None


class LogLine(_Base):
    file: str
    line_no: int
    ts: str | None = None
    level: str = "INFO"
    message: str = ""
    raw: str = ""


class LogBurst(_Base):
    burst_id: str
    file: str
    start_line: int
    end_line: int
    line_count: int
    start_ts: str | None = None
    end_ts: str | None = None
    duration_s: float | None = None
    level_counts: dict[str, int] = Field(default_factory=dict)
    template_hash: str = ""
    signature: str = ""
    sample: list[str] = Field(default_factory=list)


class LogGroup(_Base):
    group_id: str
    template_hash: str
    template: str
    level: str = "INFO"
    count: int = 0
    files: list[str] = Field(default_factory=list)
    line_numbers: list[int] = Field(default_factory=list)
    burst_ids: list[str] = Field(default_factory=list)
    first_ts: str | None = None
    last_ts: str | None = None
    sample: list[str] = Field(default_factory=list)
    novel: bool = False
    recurring: bool = False
    historical_matches: list[str] = Field(default_factory=list)
    extraction: dict[str, Any] | None = None


class GroupExtraction(_Base):
    group_id: str
    template_hash: str
    source_mode: str = "local"
    model: str = ""
    facts: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class FetchError(_Base):
    path: str
    error: str


class FetchResult(BaseModel):
    """In-memory fetch result.

    ``lines`` is deliberately not part of graph state: it is consumed by
    segmentation and then discarded. The serialisable records live in ``files``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    files: list[LogFileRecord] = Field(default_factory=list)
    lines: list[LogLine] = Field(default_factory=list)
    errors: list[FetchError] = Field(default_factory=list)
    total_bytes: int = 0
    truncated: bool = False
    # Sanitised bodies are kept in memory for artifact persistence and excluded
    # from serialisation so they never enter graph state or a checkpoint.
    contents: dict[str, str] = Field(default_factory=dict, exclude=True, repr=False)


__all__ = [
    "FetchError",
    "FetchResult",
    "GroupExtraction",
    "LogBurst",
    "LogFileRecord",
    "LogGroup",
    "LogLine",
]
