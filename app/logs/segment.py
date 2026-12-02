"""Timestamp and line-count burst segmentation.

A burst is a contiguous run of lines from one file with no timestamp gap larger
than the configured threshold and no more than the configured line count. When
timestamps are absent the line cap is the only boundary, which still gives a
stable, bounded unit for grouping.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

from app.logs.models import LogBurst, LogLine
from app.logs.normalize import normalize_message, template_hash

_LEADING_ISO = re.compile(
    r"^\s*\[?(?P<ts>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?"
    r"(?:Z|[+-]\d{2}:?\d{2})?)\]?\s*"
)
_LEADING_EPOCH = re.compile(r"^\s*\[?(?P<ts>\d{10}(?:\.\d+)?)\]?\s*")
_LEADING_SYSLOG = re.compile(
    r"^\s*\[?(?P<ts>[A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\]?\s*"
)
_LEADING_TIME = re.compile(r"^\s*\[?(?P<ts>\d{2}:\d{2}:\d{2}(?:[.,]\d+)?)\]?\s*")
_LEVEL = re.compile(
    r"^\s*\[?(?P<level>TRACE|DEBUG|INFO|NOTICE|WARN|WARNING|ERROR|FATAL|CRITICAL)\]?\s*[:\-]?\s*",
    re.IGNORECASE,
)
_EPOCH_ONLY = re.compile(r"^\d{10}(?:\.\d+)?$")
_TIME_ONLY = re.compile(r"^\d{2}:\d{2}:\d{2}(?:[.,]\d+)?$")

_LEVELS = {
    "TRACE": "TRACE",
    "DEBUG": "DEBUG",
    "INFO": "INFO",
    "NOTICE": "NOTICE",
    "WARN": "WARN",
    "WARNING": "WARN",
    "ERROR": "ERROR",
    "FATAL": "FATAL",
    "CRITICAL": "FATAL",
}
_SENTINEL_DATE = datetime(1970, 1, 1, tzinfo=UTC)


def parse_timestamp(value: str) -> datetime | None:
    text = value.strip()
    if _EPOCH_ONLY.match(text):
        try:
            return datetime.fromtimestamp(float(text), tz=UTC)
        except (OverflowError, OSError, ValueError):
            return None
    if _TIME_ONLY.match(text):
        try:
            parsed = datetime.strptime(text.replace(",", ".").split(".")[0], "%H:%M:%S")
        except ValueError:
            return None
        return _SENTINEL_DATE + timedelta(
            hours=parsed.hour, minutes=parsed.minute, seconds=parsed.second
        )
    if re.match(r"^[A-Z][a-z]{2}\s", text):
        try:
            parsed = datetime.strptime(text, "%b %d %H:%M:%S")
        except ValueError:
            return None
        return _SENTINEL_DATE + timedelta(
            days=parsed.timetuple().tm_yday - 1,
            hours=parsed.hour,
            minutes=parsed.minute,
            seconds=parsed.second,
        )

    normalized = text.replace(",", ".")
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    return parsed.replace(tzinfo=parsed.tzinfo or UTC).astimezone(UTC)


def format_timestamp(value: datetime) -> str:
    if value.date() == _SENTINEL_DATE.date():
        return value.strftime("%H:%M:%S")
    return value.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_line(raw: str, *, file: str, line_no: int) -> LogLine:
    remaining = raw
    timestamp: str | None = None
    for pattern in (_LEADING_ISO, _LEADING_EPOCH, _LEADING_SYSLOG, _LEADING_TIME):
        match = pattern.match(remaining)
        if not match:
            continue
        parsed = parse_timestamp(match.group("ts"))
        if parsed is not None:
            timestamp = format_timestamp(parsed)
            remaining = remaining[match.end() :]
            break

    level = "INFO"
    level_match = _LEVEL.match(remaining)
    if level_match:
        level = _LEVELS.get(level_match.group("level").upper(), "INFO")
        remaining = remaining[level_match.end() :]

    return LogLine(
        file=file,
        line_no=line_no,
        ts=timestamp,
        level=level,
        message=remaining.strip()[:2000],
        raw=raw.strip()[:2000],
    )


def segment_bursts(
    lines: list[LogLine],
    *,
    max_lines: int = 200,
    max_gap_s: float = 5.0,
    max_bursts: int = 200,
) -> tuple[list[LogBurst], dict[str, Any]]:
    """Segment lines into bounded bursts, preserving input order per file."""
    bursts: list[LogBurst] = []
    truncated = False
    current: list[LogLine] = []

    def flush() -> None:
        nonlocal current
        if not current:
            return
        bursts.append(_build_burst(len(bursts) + 1, current))
        current = []

    for line in lines:
        if not current:
            current = [line]
            continue

        previous = current[-1]
        boundary = line.file != previous.file
        if not boundary and len(current) >= max(1, max_lines):
            boundary = True
        if not boundary and previous.ts and line.ts:
            before = parse_timestamp(previous.ts)
            after = parse_timestamp(line.ts)
            if before is not None and after is not None:
                if (after - before).total_seconds() > max_gap_s:
                    boundary = True

        if boundary:
            flush()
            if len(bursts) >= max_bursts:
                truncated = True
                current = []
                break
            current = [line]
        else:
            current.append(line)

    if current and len(bursts) < max_bursts:
        flush()
    elif current:
        truncated = True

    metadata = {
        "burst_count": len(bursts),
        "line_count": sum(burst.line_count for burst in bursts),
        "max_lines": max_lines,
        "max_gap_s": max_gap_s,
        "max_bursts": max_bursts,
        "truncated": truncated,
        "files": sorted({burst.file for burst in bursts}),
    }
    return bursts, metadata


def _build_burst(index: int, lines: list[LogLine]) -> LogBurst:
    level_counts: dict[str, int] = {}
    for line in lines:
        level_counts[line.level] = level_counts.get(line.level, 0) + 1

    start_ts = lines[0].ts
    end_ts = lines[-1].ts
    duration: float | None = None
    if start_ts and end_ts:
        before = parse_timestamp(start_ts)
        after = parse_timestamp(end_ts)
        if before is not None and after is not None:
            duration = round(max(0.0, (after - before).total_seconds()), 3)

    signature_source = next((line.message for line in lines if line.message.strip()), "")
    dominant_level = max(level_counts, key=lambda level: level_counts[level]) if level_counts else "INFO"

    return LogBurst(
        burst_id=f"B-{index:04d}",
        file=lines[0].file,
        start_line=lines[0].line_no,
        end_line=lines[-1].line_no,
        line_count=len(lines),
        start_ts=start_ts,
        end_ts=end_ts,
        duration_s=duration,
        level_counts=level_counts,
        template_hash=template_hash(signature_source, dominant_level),
        signature=normalize_message(signature_source),
        sample=[line.raw[:400] for line in lines[:3]],
    )


__all__ = [
    "format_timestamp",
    "parse_line",
    "parse_timestamp",
    "segment_bursts",
]
