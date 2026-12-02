"""Bounded, redacted log fetching.

Fetching is deliberately boring: sorted file discovery, byte caps, UTF-8
replacement, local redaction, and a provenance record for every file. It never
follows a path outside the approved roots and it never reads more than the caps
allow, so a multi-gigabyte log directory is a bounded operation rather than an
out-of-memory incident of its own.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

from app.logs.models import FetchError, FetchResult, LogFileRecord
from app.logs.segment import parse_line

LOG_SUFFIXES = frozenset({".log", ".txt", ".out", ".err", ".jsonl"})
_IGNORED_PARTS = frozenset({".git", "__pycache__", "node_modules", ".venv", "venv"})


def _resolved_under(path: Path, roots: list[Path]) -> Path:
    resolved = path.resolve()
    for root in roots:
        if resolved == root or resolved.is_relative_to(root):
            return resolved
    raise ValueError(f"log path is outside the approved roots: {path}")


def resolve_log_dir(value: str | Path, *, roots: list[Path], candidate_bases: list[Path]) -> Path:
    """Resolve a log directory against known bases, then enforce the roots."""
    requested = Path(value)
    candidates = [requested] if requested.is_absolute() else [base / requested for base in candidate_bases]
    for candidate in candidates:
        if candidate.is_dir():
            return _resolved_under(candidate, roots)
    raise FileNotFoundError(f"log directory not found under an approved root: {value}")


def _display_path(path: Path, roots: list[Path]) -> str:
    for root in roots:
        if path.is_relative_to(root):
            return str(path.relative_to(root)).replace("\\", "/")
    return path.name


def _iter_files(directory: Path) -> list[Path]:
    files = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in LOG_SUFFIXES:
            continue
        if any(part in _IGNORED_PARTS for part in path.parts):
            continue
        files.append(path)
    return files


def fetch_log_directory(
    directory: Path,
    *,
    roots: list[Path],
    source: str = "current",
    run_id: str | None = None,
    redact: Callable[[str], tuple[str, int]],
    max_files: int = 24,
    max_file_bytes: int = 1_000_000,
    max_total_bytes: int = 4_000_000,
) -> FetchResult:
    """Read a directory of log files within the configured caps."""
    result = FetchResult()
    resolved = _resolved_under(directory, roots)
    files = _iter_files(resolved)
    if len(files) > max_files:
        result.truncated = True
        files = files[:max_files]

    for path in files:
        remaining = max_total_bytes - result.total_bytes
        if remaining <= 0:
            result.truncated = True
            break
        try:
            resolved_file = _resolved_under(path, roots)
            raw_bytes = resolved_file.read_bytes()[: min(max_file_bytes, remaining) + 1]
        except OSError as exc:
            result.errors.append(FetchError(path=_display_path(path, roots), error=str(exc)))
            continue

        truncated = len(raw_bytes) > min(max_file_bytes, remaining) or path.stat().st_size > len(raw_bytes)
        payload = raw_bytes[: min(max_file_bytes, remaining)]
        result.total_bytes += len(payload)
        raw_text = payload.decode("utf-8", errors="replace")
        sanitized, redactions = redact(raw_text)
        line_count = len(sanitized.splitlines())

        record = LogFileRecord(
            path=_display_path(resolved_file, roots),
            source=source,
            run_id=run_id,
            size_bytes=path.stat().st_size,
            line_count=line_count,
            sha256=hashlib.sha256(payload).hexdigest(),
            truncated=truncated,
            redactions=redactions,
        )
        result.files.append(record)
        result.contents[record.path] = sanitized

        for line_no, raw_line in enumerate(sanitized.splitlines(), start=1):
            result.lines.append(parse_line(raw_line, file=record.path, line_no=line_no))

    return result


def fetch_single_file(
    path: Path,
    *,
    roots: list[Path],
    source: str = "current",
    run_id: str | None = None,
    redact: Callable[[str], tuple[str, int]],
    max_bytes: int = 1_000_000,
) -> FetchResult:
    """Read exactly one log file, using the same record shape as a directory."""
    resolved = _resolved_under(path, roots)
    if not resolved.is_file():
        return FetchResult(
            errors=[FetchError(path=_display_path(resolved, roots), error="not a file")]
        )

    result = FetchResult()
    raw_bytes = resolved.read_bytes()[: max_bytes + 1]
    truncated = len(raw_bytes) > max_bytes
    payload = raw_bytes[:max_bytes]
    result.total_bytes = len(payload)
    result.truncated = truncated

    sanitized, redactions = redact(payload.decode("utf-8", errors="replace"))
    record = LogFileRecord(
        path=_display_path(resolved, roots),
        source=source,
        run_id=run_id,
        size_bytes=resolved.stat().st_size,
        line_count=len(sanitized.splitlines()),
        sha256=hashlib.sha256(payload).hexdigest(),
        truncated=truncated,
        redactions=redactions,
    )
    result.files.append(record)
    result.contents[record.path] = sanitized
    for line_no, raw_line in enumerate(sanitized.splitlines(), start=1):
        result.lines.append(parse_line(raw_line, file=record.path, line_no=line_no))
    return result


def local_redactor(text: str) -> tuple[str, int]:
    from app.tools.redaction import redact_text

    outcome = redact_text(text)
    return outcome.text, outcome.items_redacted


__all__ = [
    "LOG_SUFFIXES",
    "fetch_log_directory",
    "fetch_single_file",
    "local_redactor",
    "resolve_log_dir",
]
