"""Deterministic log intelligence.

The modules in this package turn a run directory into evidence:

* ``fetch``     — enumerate, bound, redact and persist log files;
* ``segment``   — split files into time-based or line-count-based bursts;
* ``grouping``  — mask variable values and collapse repeated templates;
* ``extract``   — ask SIE for per-group facts (with an explicit local fallback);
* ``index``     — persist the historical incident and template corpus.

Nothing here calls a model to decide *which lines are similar*. That is a
deterministic operation, and spending SIE calls on thousands of repeated lines
would make the pipeline slower and less reproducible for no gain.
"""

from __future__ import annotations

from app.logs.extract import extract_group_facts
from app.logs.fetch import fetch_log_directory, fetch_single_file, resolve_log_dir
from app.logs.grouping import group_lines, structural_overlap
from app.logs.index import HistoricalIndex, compare_metrics
from app.logs.models import GroupExtraction, LogBurst, LogFileRecord, LogGroup, LogLine
from app.logs.normalize import normalize_message, template_hash
from app.logs.segment import parse_line, segment_bursts

__all__ = [
    "GroupExtraction",
    "HistoricalIndex",
    "LogBurst",
    "LogFileRecord",
    "LogGroup",
    "LogLine",
    "compare_metrics",
    "extract_group_facts",
    "fetch_log_directory",
    "fetch_single_file",
    "group_lines",
    "normalize_message",
    "parse_line",
    "resolve_log_dir",
    "segment_bursts",
    "structural_overlap",
    "template_hash",
]
