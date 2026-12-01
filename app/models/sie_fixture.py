"""Fixture SIE implementation.

This is the implementation selected when a dummy credential is present. It exists
so the pipeline can be exercised end to end without spend or a GPU. It is *not* a
place to hide convenience behaviour:

* ``extract`` only returns a **recorded** response, keyed by the exact request.
  No match raises ``FixtureMiss``. It never invents entities or labels.
* ``encode`` and ``score`` use a documented deterministic feature-hashing
  vectoriser. That is a real (if simple) algorithm rather than a fabricated model
  output, and it gives reproducible ordering for retrieval tests.

Everything above this class is identical to live mode.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.config.providers import LayerMode
from app.models.errors import FixtureMiss
from app.tools.redaction import redact_text

_TOKEN = re.compile(r"[a-z0-9_]+")
_DEFAULT_DIM = 256


def request_key(
    model: str,
    items: Sequence[dict[str, Any]],
    *,
    labels: list[str] | None = None,
    output_schema: dict[str, Any] | None = None,
    instruction: str | None = None,
) -> str:
    """Stable key for a recorded extract request.

    The response depends on every one of these inputs, so every one of them is
    part of the key. A fixture recorded for one label set must not silently answer
    a request that asked for a different one.
    """
    payload = {
        "model": model,
        "items": list(items),
        "labels": labels,
        "output_schema": output_schema,
        "instruction": instruction,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def model_slug(model: str) -> str:
    return model.replace("/", "__")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def hashing_vector(text: str, dim: int = _DEFAULT_DIM) -> list[float]:
    """Signed feature hashing over word unigrams.

    Deterministic for a given (text, dim) pair, which is what retrieval tests
    need. Not a semantic model; documented as such.
    """
    vector = [0.0] * dim
    counts: dict[str, int] = {}
    for token in _tokens(text):
        counts[token] = counts.get(token, 0) + 1

    for token, count in counts.items():
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign * (1.0 + math.log(count))

    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return vector
    return [v / norm for v in vector]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=True))


class FixtureSIE:
    mode = LayerMode.FIXTURE

    def __init__(self, fixture_root: Path):
        self._root = fixture_root
        self._index: dict[str, dict[str, Path]] = {}

    # -- loading ----------------------------------------------------------
    def _index_for(self, model: str) -> dict[str, Path]:
        if model in self._index:
            return self._index[model]

        directory = self._root / model_slug(model)
        mapping: dict[str, Path] = {}
        if directory.is_dir():
            for path in sorted(directory.glob("*.json")):
                mapping[path.stem] = path

        self._index[model] = mapping
        return mapping

    def _load(self, model: str, key: str) -> dict[str, Any]:
        mapping = self._index_for(model)
        path = mapping.get(key)
        if path is None:
            raise FixtureMiss(
                "sie.extract",
                f"model={model} key={key}",
                sorted(mapping),
            )

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise FixtureMiss("sie.extract", f"{path.name}: invalid JSON ({exc})") from exc

        if not isinstance(payload, dict) or "response" not in payload:
            raise FixtureMiss("sie.extract", f"{path.name}: missing 'response' object")
        return payload

    # -- port -------------------------------------------------------------
    def extract(
        self,
        model: str,
        items: Sequence[dict[str, Any]],
        *,
        labels: list[str] | None = None,
        output_schema: dict[str, Any] | None = None,
        instruction: str | None = None,
    ) -> list[dict[str, Any]]:
        """Replay one recorded response per item.

        A batch is keyed as a whole, exactly as it was recorded. Splitting a batch
        after the fact would change the key and produce a miss, which is correct:
        the recording no longer matches the request.
        """
        key = request_key(
            model,
            items,
            labels=labels,
            output_schema=output_schema,
            instruction=instruction,
        )
        payload = self._load(model, key)

        recorded = payload["response"]
        if isinstance(recorded, list):
            responses = [dict(entry) for entry in recorded]
        else:
            responses = [dict(recorded)]

        if len(responses) != len(items):
            raise FixtureMiss(
                "sie.extract",
                f"model={model} key={key}: recorded {len(responses)} responses for {len(items)} items",
            )

        for response in responses:
            response.setdefault("model", model)
        return responses

    def encode(self, model: str, items: Sequence[dict[str, Any]]) -> list[list[float]]:
        return [hashing_vector(str(item.get("text", ""))) for item in items]

    def score(
        self,
        model: str,
        query: dict[str, Any],
        items: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        query_vector = hashing_vector(str(query.get("text", "")))
        scored: list[dict[str, Any]] = []
        for index, item in enumerate(items):
            item_id = str(item.get("id", f"item-{index}"))
            vector = hashing_vector(str(item.get("text", "")))
            scored.append({"item_id": item_id, "score": cosine(query_vector, vector), "rank": 0})

        scored.sort(key=lambda entry: entry["score"], reverse=True)
        for rank, entry in enumerate(scored):
            entry["rank"] = rank
        return scored

    def redact(self, text: str) -> dict[str, Any]:
        payload = redact_text(text).as_dict()
        payload["provider"] = "local-regex"
        return payload

    def health(self) -> dict[str, Any]:
        models = sorted(p.name for p in self._root.iterdir() if p.is_dir()) if self._root.is_dir() else []
        return {
            "ok": True,
            "mode": "fixture",
            "models": [m.replace("__", "/") for m in models],
        }

    def close(self) -> None:  # symmetry with LiveSIE
        return None


__all__ = [
    "FixtureSIE",
    "request_key",
    "model_slug",
    "hashing_vector",
    "cosine",
]
