"""Normalisation for model-supplied enum values.

Live models return near-miss labels: ``DISPUTE`` for ``DISPUTES``, ``ACCEPTED``
for ``ACCEPT``, lowercase status names. The contract stays strict — an unknown
label is still rejected by the ``Literal`` type — but a case or plural variant
of a declared label is the same decision, not a different one.
"""

from __future__ import annotations

import re
from typing import Any

_SEPARATORS = re.compile(r"[\s\-]+")

STANCE_ALIASES = {
    "SUPPORT": "SUPPORTS",
    "SUPPORTS": "SUPPORTS",
    "DISPUTE": "DISPUTES",
    "DISPUTES": "DISPUTES",
    "UNDECIDED": "UNDECIDED",
    "UNCERTAIN": "UNDECIDED",
    "NEUTRAL": "UNDECIDED",
}

RESPONSE_ALIASES = {
    "ACCEPT": "ACCEPT",
    "ACCEPTED": "ACCEPT",
    "AGREE": "ACCEPT",
    "REJECT": "REJECT",
    "REJECTED": "REJECT",
    "DISAGREE": "REJECT",
    "PARTIAL": "PARTIAL",
    "PARTIALLY_ACCEPT": "PARTIAL",
    "PARTIAL_ACCEPT": "PARTIAL",
}


def normalized_choice(value: Any, aliases: dict[str, str] | None = None) -> Any:
    """Upper-case a label, collapse separators, then apply explicit aliases."""
    if not isinstance(value, str):
        return value
    key = _SEPARATORS.sub("_", value.strip().upper())
    return (aliases or {}).get(key, key)


__all__ = [
    "RESPONSE_ALIASES",
    "STANCE_ALIASES",
    "normalized_choice",
]
