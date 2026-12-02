"""Append-only evidence ledger.

Every claim the pipeline makes must resolve to an entry here. The ledger is the
mechanism behind two rules that would otherwise be slogans:

* Consensus is evidence-weighted, not majority-voted.
* A final report cannot cite something that was never observed.

``weight`` encodes evidential strength:

    3  reproducible measurement (profiler trace, benchmark, test result)
    2  repository fact (source inspection, git diff, config)
    1  log-derived extraction
    0  an agent assertion with nothing behind it
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from app.config.providers import LayerMode
from app.models.schemas import EvidenceItem

WEIGHTS: dict[str, int] = {
    "measurement": 3,
    "repository": 2,
    "extraction": 1,
    "assertion": 0,
}

_PREFIXES: dict[str, str] = {
    "gpu": "GPU-OBS",
    "training": "TRAIN-OBS",
    "source": "CODE-OBS",
    "verification": "VERIFY",
    "specialist": "SIE-OBS",
    "history": "HIST-OBS",
    "log": "LOG-OBS",
    "tool": "TOOL-OBS",
    "debate": "DEBATE-OBS",
}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class EvidenceLedger:
    """Per-run ledger. Not shared between runs."""

    def __init__(self, run_id: str, source_mode: LayerMode, existing: Iterable[dict[str, Any]] = ()):
        self.run_id = run_id
        self.source_mode = source_mode
        self._lock = threading.RLock()
        self._items: dict[str, EvidenceItem] = {}
        self._counters: dict[str, int] = {}
        for raw in existing:
            item = EvidenceItem.model_validate(raw)
            self._items[item.evidence_id] = item
            prefix = item.evidence_id.rsplit("-", 1)[0]
            self._counters[prefix] = max(
                self._counters.get(prefix, 0), int(item.evidence_id.rsplit("-", 1)[1])
            )

    def _next_id(self, prefix: str) -> str:
        with self._lock:
            self._counters[prefix] = self._counters.get(prefix, 0) + 1
            return f"{prefix}-{self._counters[prefix]:03d}"

    def add(
        self,
        *,
        source: str,
        kind: str,
        summary: str,
        key: str = "",
        weight_class: str = "extraction",
        detail: dict[str, Any] | None = None,
        artifact_path: str | None = None,
        git_sha: str | None = None,
        trusted: bool = True,
        source_mode: LayerMode | str | None = None,
    ) -> dict[str, Any]:
        # A named observation is recorded once per run. Re-running a tool
        # refreshes nothing and appends nothing: the first measurement stands,
        # and the caller receives the same evidence ID.
        with self._lock:
            if key:
                for existing in self._items.values():
                    if existing.key == key:
                        return existing.model_dump()

            prefix = _PREFIXES.get(kind, "EV")
            if source_mode is None:
                resolved_mode = self.source_mode
            elif isinstance(source_mode, LayerMode):
                resolved_mode = source_mode
            else:
                resolved_mode = LayerMode(str(source_mode))

            item = EvidenceItem(
                evidence_id=self._next_id(prefix),
                key=key,
                run_id=self.run_id,
                source=source,
                source_mode=resolved_mode.value,
                kind=kind,
                summary=summary,
                artifact_path=artifact_path,
                git_sha=git_sha,
                observed_at=_now(),
                weight=WEIGHTS.get(weight_class, 1),
                trusted=trusted,
                detail=detail or {},
            )
            self._items[item.evidence_id] = item
            return item.model_dump()

    def by_key(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            for item in self._items.values():
                if item.key == key:
                    return item.model_dump()
            return None

    @staticmethod
    def _citation_name(raw: object) -> str:
        """Recover the observation name from a citation.

        Prompts render the catalogue as ``- name | weight N | mode | summary``.
        Models routinely copy the whole rendered line instead of the bare name.
        Only the name before the first pipe is significant; everything after it
        is display metadata and must never create a second lookup key.
        """
        return str(raw).split("|", 1)[0].strip().lstrip("-").strip()

    def resolve(self, keys: Iterable[str]) -> list[str]:
        """Map observation names to evidence IDs, dropping anything unobserved."""
        with self._lock:
            resolved: list[str] = []
            seen: set[str] = set()
            for key in keys:
                item = self.by_key(self._citation_name(key))
                if item is not None and item["evidence_id"] not in seen:
                    seen.add(item["evidence_id"])
                    resolved.append(item["evidence_id"])
            return resolved

    def get(self, evidence_id: str) -> dict[str, Any] | None:
        with self._lock:
            item = self._items.get(evidence_id)
            return item.model_dump() if item else None

    def all(self) -> list[dict[str, Any]]:
        with self._lock:
            return [item.model_dump() for item in self._items.values()]

    def weight_of(self, evidence_id: str) -> int:
        with self._lock:
            item = self._items.get(evidence_id)
            return item.weight if item else 0

    def support_score(self, evidence_ids: Iterable[str]) -> int:
        """Sum of weights for cited evidence. Uncited claims contribute nothing."""
        with self._lock:
            return sum(self.weight_of(eid) for eid in evidence_ids)

    def to_state(self) -> list[dict[str, Any]]:
        return self.all()
