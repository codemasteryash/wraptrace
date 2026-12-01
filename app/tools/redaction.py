"""Deterministic local redaction.

Redaction is a safety function, not an inference task, so it always runs locally
and unconditionally. In live mode SIE's ``pii-redact`` model may run *after* this
pass as additional defence; it never replaces it, because a network call is not a
guarantee and a secret that leaks once cannot be un-leaked.

The original secret text is never echoed back — only the kind and the
replacement token.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Ordered: earlier patterns win on overlap because they are more specific.
_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (
        "private_key",
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
            re.S,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]{16,}=*", re.I), "Bearer [REDACTED_TOKEN]"),
    ("api_key", re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_API_KEY]"),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "[REDACTED_HF_TOKEN]"),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), "[REDACTED_GH_TOKEN]"),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    ("ipv4", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[REDACTED_IP]"),
    ("home_path", re.compile(r"(?:/home/|[A-Za-z]:\\Users\\)[^/\\\s\"']+"), "[REDACTED_HOME]"),
    ("hex_secret", re.compile(r"\b[0-9a-f]{40}\b"), "[REDACTED_HEX_SECRET]"),
]

# Things that look like secrets but must survive so the incident stays diagnosable.
KEEP_TOKENS = re.compile(r"\b(?:CUDA_VISIBLE_DEVICES|OMP_NUM_THREADS|NCCL_[A-Z_]+)\b")


@dataclass
class RedactionOutcome:
    text: str
    items_redacted: int = 0
    spans: list[dict[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "text": self.text,
            "items_redacted": self.items_redacted,
            "redacted_spans": self.spans,
        }


def redact_text(text: str) -> RedactionOutcome:
    """Apply every pattern, counting replacements. Never returns the secret."""
    outcome = RedactionOutcome(text=text)
    working = text

    for kind, pattern, replacement in _PATTERNS:
        working, count = pattern.subn(replacement, working)
        if count:
            outcome.items_redacted += count
            outcome.spans.extend({"kind": kind, "replacement": replacement} for _ in range(count))

    outcome.text = working
    return outcome


__all__ = ["RedactionOutcome", "redact_text", "KEEP_TOKENS"]
