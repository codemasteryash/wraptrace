"""Outbound ports.

Every boundary the pipeline talks to is expressed here as a protocol. Live and
fixture implementations satisfy the same protocol, which is what allows the rest
of the application to be identical in both modes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from langchain_core.language_models import BaseChatModel

from app.config.providers import LayerMode


@runtime_checkable
class SIEPort(Protocol):
    """SIE inference boundary."""

    mode: LayerMode

    def extract(
        self,
        model: str,
        items: Sequence[dict[str, Any]],
        *,
        labels: list[str] | None = None,
        output_schema: dict[str, Any] | None = None,
        instruction: str | None = None,
    ) -> list[dict[str, Any]]: ...

    def encode(self, model: str, items: Sequence[dict[str, Any]]) -> list[list[float]]: ...

    def score(
        self,
        model: str,
        query: dict[str, Any],
        items: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]: ...

    def redact(self, text: str) -> dict[str, Any]: ...

    def health(self) -> dict[str, Any]: ...


@runtime_checkable
class LLMFactory(Protocol):
    """Frontier-model boundary.

    A separate model instance per role keeps parallel specialists isolated: in
    fixture mode each role replays its own recording, and in live mode each role
    may carry its own configuration.
    """

    mode: LayerMode

    def for_role(self, role: str) -> BaseChatModel: ...


@runtime_checkable
class ArtifactStore(Protocol):
    """Opaque storage for large payloads referenced from graph state."""

    def write_text(self, run_id: str, name: str, content: str) -> str: ...

    def write_json(self, run_id: str, name: str, payload: Any) -> str: ...

    def read_text(self, relative_path: str) -> str: ...

    def exists(self, relative_path: str) -> bool: ...

    def path_for(self, relative_path: str) -> str: ...
