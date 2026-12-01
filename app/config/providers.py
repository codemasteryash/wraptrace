"""Provider-mode resolution — the single place where live/fixture is decided.

Design rule
-----------
The pipeline never branches on "are we faking this?". Instead, each outbound
boundary (SIE inference, frontier LLM, engineering tools) is a port with two
implementations behind an identical interface. This module decides which
implementation is constructed, once, at startup.

Consequences that are enforced by construction:

* No node, prompt, route or reducer contains a fixture branch.
* A missing credential is a hard error — it never silently degrades to fixtures.
* An ambiguous credential is *not* treated as a dummy. Only the documented
  dummy convention selects fixture mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from app.config.settings import Settings


class LayerMode(StrEnum):
    LIVE = "live"
    FIXTURE = "fixture"


class ConfigError(RuntimeError):
    """Raised when configuration cannot produce a valid provider set."""


# Exact values that unambiguously mean "this is a test credential".
_DUMMY_EXACT = frozenset({"dummy", "fake", "test", "offline", "changeme"})

# Prefixes reserved for test credentials. Real SIE keys look like ``sk-sie-<random>``;
# a key that literally starts with ``sk-sie-dummy-`` cannot be mistaken for one.
_DUMMY_PREFIXES = (
    "sk-sie-dummy-",
    "sk-sie-test-",
    "sk-dummy-",
    "sk-test-",
    "dummy-",
    "fake-",
)


def is_dummy_credential(value: str | None) -> bool:
    """Return True only for an explicitly reserved test credential.

    Empty/None is *not* dummy — it is missing, and missing is an error elsewhere.
    """
    if not value:
        return False
    normalised = value.strip().lower()
    if not normalised:
        return False
    return normalised in _DUMMY_EXACT or normalised.startswith(_DUMMY_PREFIXES)


@dataclass(frozen=True)
class ProviderModes:
    sie: LayerMode
    llm: LayerMode
    tools: LayerMode

    @property
    def run_mode(self) -> str:
        modes = {self.sie, self.llm, self.tools}
        if modes == {LayerMode.LIVE}:
            return "live"
        if modes == {LayerMode.FIXTURE}:
            return "fixture"
        return "mixed"

    @property
    def is_fully_live(self) -> bool:
        return self.run_mode == "live"

    def as_dict(self) -> dict[str, str]:
        return {
            "run_mode": self.run_mode,
            "sie": self.sie.value,
            "llm": self.llm.value,
            "tools": self.tools.value,
        }


def resolve_modes(settings: Settings) -> ProviderModes:
    """Decide which implementation each port gets.

    This is the only function in the codebase permitted to inspect credentials
    for test-ness.
    """
    sie = LayerMode.FIXTURE if is_dummy_credential(settings.sie_api_key) else LayerMode.LIVE
    llm = LayerMode.FIXTURE if is_dummy_credential(settings.frontier_api_key) else LayerMode.LIVE
    tools = LayerMode(settings.warptrace_tools)

    # Live mode demands a real credential. We refuse to guess.
    if sie is LayerMode.LIVE and not settings.sie_api_key.strip():
        raise ConfigError(
            "SIE_API_KEY is unset. Set a real key to run live, "
            "or use an explicit dummy such as 'sk-sie-dummy-local' for fixture mode."
        )
    if llm is LayerMode.LIVE and not settings.frontier_api_key.strip():
        raise ConfigError(
            "FRONTIER_API_KEY is unset. Set a real key to run live, "
            "or use an explicit dummy such as 'sk-dummy-local' for fixture mode."
        )
    if llm is LayerMode.LIVE and not settings.frontier_model.strip():
        raise ConfigError("FRONTIER_MODEL is unset. A live frontier provider requires an explicit model id.")

    return ProviderModes(sie=sie, llm=llm, tools=tools)
