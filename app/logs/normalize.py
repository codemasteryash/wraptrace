"""Deterministic log normalisation and stable template hashes.

Two lines belong to the same template when they differ only in values: numbers,
addresses, identifiers, timestamps, paths and quoted payloads. The masks below
are intentionally conservative. Masking too little produces thousands of
one-line groups; masking too much hides the token that makes an error actionable.
"""

from __future__ import annotations

import hashlib
import re

_ISO_TS = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_UUID = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_HEX = re.compile(r"\b0x[0-9a-fA-F]+\b")
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_IPV6 = re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){2,7}[0-9a-fA-F]{1,4}\b")
_URL = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"']+")
_PATH = re.compile(r"(?:(?:[A-Za-z]:)?[\\/](?:[\w.@+-]+[\\/])+[\w.@+-]*)")
_EMAIL = re.compile(r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_QUOTED = re.compile(r"\"[^\"]{2,}\"|'[^']{2,}'")
_NUMBER = re.compile(
    r"(?<![A-Za-z0-9_<>])\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
    r"(?:ms|us|ns|s|%|MB|GB|KB|MiB|GiB|B)?(?![A-Za-z0-9_])"
)
_WHITESPACE = re.compile(r"\s+")

_MASKS: list[tuple[re.Pattern[str], str]] = [
    (_ISO_TS, "<TS>"),
    (_UUID, "<UUID>"),
    (_HEX, "<HEX>"),
    (_IPV4, "<IP>"),
    (_IPV6, "<IP>"),
    (_URL, "<URL>"),
    (_PATH, "<PATH>"),
    (_EMAIL, "<EMAIL>"),
    (_QUOTED, "<STR>"),
    (_NUMBER, "<NUM>"),
]

MAX_TEMPLATE_CHARS = 500


def normalize_message(message: str) -> str:
    working = message.strip()
    for pattern, replacement in _MASKS:
        working = pattern.sub(replacement, working)
    working = _WHITESPACE.sub(" ", working).strip()
    return working[:MAX_TEMPLATE_CHARS]


def template_hash(message: str, level: str = "") -> str:
    canonical = f"{level.upper()}|{normalize_message(message)}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def group_id_for(template_hash_value: str) -> str:
    return f"LG-{template_hash_value[:10]}"


__all__ = [
    "MAX_TEMPLATE_CHARS",
    "group_id_for",
    "normalize_message",
    "template_hash",
]
