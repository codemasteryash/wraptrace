"""Day-0 gate: the provider-mode contract.

These tests exist because every other guarantee in the system depends on this
one. If a dummy key can silently select live, or a missing key can silently
select fixtures, then no downstream claim is trustworthy.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.config.providers import (
    ConfigError,
    LayerMode,
    is_dummy_credential,
    resolve_modes,
)
from app.models.errors import FixtureExhausted, FixtureMiss
from app.models.llm_fixture import FixtureChatModel, FixtureLLMFactory
from app.models.sie_fixture import FixtureSIE, model_slug, request_key

# ---------------------------------------------------------------------------
# Key classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "dummy",
        "FAKE",
        " test ",
        "offline",
        "changeme",
        "sk-sie-dummy-local",
        "sk-sie-test-abc123",
        "sk-dummy-local",
        "sk-test-abc123",
        "dummy-1",
        "fake-2",
    ],
)
def test_dummy_credentials_are_recognised(value: str) -> None:
    assert is_dummy_credential(value) is True


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "   ",
        "sk-sie-AbCdEf0123456789",
        "sk-ant-api03-realkey",
        "sk-proj-realkey",
        # The stray, ambiguous variable from the original .env. It looks like a
        # truncated real key; treating it as a dummy would be the worst outcome.
        "TESTIN_IE_API_KEY",
        "sk-sie-",
    ],
)
def test_non_dummy_credentials_are_not_misclassified(value: str | None) -> None:
    assert is_dummy_credential(value) is False


# ---------------------------------------------------------------------------
# Mode resolution
# ---------------------------------------------------------------------------


def test_dummy_keys_select_fixture_everywhere(settings_factory) -> None:
    modes = resolve_modes(settings_factory())
    assert modes.sie is LayerMode.FIXTURE
    assert modes.llm is LayerMode.FIXTURE
    assert modes.tools is LayerMode.FIXTURE
    assert modes.run_mode == "fixture"
    assert modes.is_fully_live is False


def test_real_keys_select_live(settings_factory) -> None:
    modes = resolve_modes(
        settings_factory(
            sie_api_key="sk-sie-AbCdEf0123456789",
            frontier_api_key="sk-ant-api03-realkey",
            warptrace_tools="live",
        )
    )
    assert modes.sie is LayerMode.LIVE
    assert modes.llm is LayerMode.LIVE
    assert modes.tools is LayerMode.LIVE
    assert modes.run_mode == "live"
    assert modes.is_fully_live is True


def test_mixed_modes_are_reported_as_mixed(settings_factory) -> None:
    modes = resolve_modes(settings_factory(warptrace_tools="live"))
    assert modes.run_mode == "mixed"
    assert modes.as_dict() == {
        "run_mode": "mixed",
        "sie": "fixture",
        "llm": "fixture",
        "tools": "live",
    }


def test_missing_sie_key_is_a_hard_error(settings_factory) -> None:
    with pytest.raises(ConfigError, match="SIE_API_KEY is unset"):
        resolve_modes(settings_factory(sie_api_key=""))


def test_missing_frontier_key_is_a_hard_error(settings_factory) -> None:
    with pytest.raises(ConfigError, match="FRONTIER_API_KEY is unset"):
        resolve_modes(settings_factory(frontier_api_key=""))


def test_live_frontier_requires_an_explicit_model(settings_factory) -> None:
    with pytest.raises(ConfigError, match="FRONTIER_MODEL is unset"):
        resolve_modes(
            settings_factory(
                frontier_api_key="sk-ant-api03-realkey",
                frontier_model="",
            )
        )


def test_live_frontier_passes_an_explicit_output_cap(monkeypatch, settings_factory) -> None:
    """SIE's gateway truncates at 1024 tokens unless the request sets a cap."""
    pytest.importorskip("langchain_openai")
    captured: dict[str, object] = {}

    class StubChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("langchain_openai.ChatOpenAI", StubChatOpenAI)

    from app.models.llm_live import LiveLLMFactory

    factory = LiveLLMFactory(
        settings_factory(
            frontier_provider="openai",
            frontier_api_key="sk-proj-realkey",
            frontier_model="test-model",
            frontier_max_tokens=4096,
        )
    )
    model = factory.for_role("gpu_specialist")

    assert isinstance(model, StubChatOpenAI)
    assert captured["model"] == "test-model"
    assert captured["max_tokens"] == 4096


def test_missing_key_never_degrades_to_fixture(settings_factory) -> None:
    """The failure mode that would destroy trust: silence."""
    with pytest.raises(ConfigError):
        resolve_modes(settings_factory(sie_api_key=""))
    with pytest.raises(ConfigError):
        resolve_modes(settings_factory(frontier_api_key=""))


def test_ambiguous_key_is_treated_as_live_not_dummy(settings_factory) -> None:
    modes = resolve_modes(
        settings_factory(
            sie_api_key="sk-sie-abcdef0123456789abcdef",
            frontier_api_key="sk-ant-api03-realkey",
        )
    )
    assert modes.sie is LayerMode.LIVE


def test_tools_mode_is_explicit_not_inferred(settings_factory) -> None:
    modes = resolve_modes(settings_factory(warptrace_tools="live"))
    assert modes.tools is LayerMode.LIVE


# ---------------------------------------------------------------------------
# Fixture SIE
# ---------------------------------------------------------------------------


def _write_fixture(root: Path, model: str, items, response, **request_kwargs) -> str:
    key = request_key(model, items, **request_kwargs)
    directory = root / model_slug(model)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{key}.json").write_text(
        json.dumps(
            {
                "model": model,
                "request_key": key,
                "request": {"items": items, **request_kwargs},
                "response": response,
            }
        ),
        encoding="utf-8",
    )
    return key


def test_fixture_sie_replays_a_recorded_response(tmp_path: Path) -> None:
    root = tmp_path / "sie"
    items = [{"id": "incident-1", "text": "throughput dropped after config change"}]
    _write_fixture(
        root,
        "fastino/GLiNER2.5-Decide",
        items,
        {
            "id": "incident-1",
            "classifications": [{"label": "THROUGHPUT_REGRESSION", "score": 0.94}],
        },
        labels=["THROUGHPUT_REGRESSION", "GPU_MEMORY_OOM"],
    )

    sie = FixtureSIE(root)
    result = sie.extract(
        "fastino/GLiNER2.5-Decide",
        items,
        labels=["THROUGHPUT_REGRESSION", "GPU_MEMORY_OOM"],
    )

    assert result[0]["classifications"][0]["label"] == "THROUGHPUT_REGRESSION"
    assert result[0]["model"] == "fastino/GLiNER2.5-Decide"


def test_fixture_sie_miss_raises_instead_of_inventing(tmp_path: Path) -> None:
    root = tmp_path / "sie"
    items = [{"id": "incident-1", "text": "something unexpected"}]
    _write_fixture(root, "fastino/GLiNER2.5-Decide", items, {"id": "incident-1"})

    sie = FixtureSIE(root)
    with pytest.raises(FixtureMiss, match="no fixture matched"):
        sie.extract(
            "fastino/GLiNER2.5-Decide",
            [{"id": "incident-1", "text": "a different incident"}],
        )


def test_fixture_sie_does_not_reuse_a_recording_across_label_sets(tmp_path: Path) -> None:
    root = tmp_path / "sie"
    items = [{"id": "incident-1", "text": "throughput dropped"}]
    _write_fixture(root, "m", items, {"id": "incident-1"}, labels=["A"])

    sie = FixtureSIE(root)
    with pytest.raises(FixtureMiss):
        sie.extract("m", items, labels=["B"])


def test_fixture_sie_rejects_a_batch_size_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "sie"
    items = [{"id": "1", "text": "a"}, {"id": "2", "text": "b"}]
    _write_fixture(root, "m", items, [{"id": "1"}])

    sie = FixtureSIE(root)
    with pytest.raises(FixtureMiss, match="recorded 1 responses for 2 items"):
        sie.extract("m", items)


def test_fixture_sie_health_lists_models(tmp_path: Path) -> None:
    root = tmp_path / "sie"
    (root / "fastino__GLiNER2.5-Decide").mkdir(parents=True)
    health = FixtureSIE(root).health()
    assert health["ok"] is True
    assert health["mode"] == "fixture"
    assert health["models"] == ["fastino/GLiNER2.5-Decide"]


# ---------------------------------------------------------------------------
# Fixture LLM
# ---------------------------------------------------------------------------


def _write_role(root: Path, role: str, turns: list[dict]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{role}.json").write_text(
        json.dumps({"role": role, "model": "recorded-model", "turns": turns}),
        encoding="utf-8",
    )


def test_fixture_llm_replays_tool_calls(tmp_path: Path) -> None:
    root = tmp_path / "llm"
    _write_role(
        root,
        "gpu_specialist",
        [
            {
                "content": "",
                "tool_calls": [
                    {
                        "name": "collect_gpu_telemetry",
                        "args": {"run_id": "WT-001"},
                        "id": "c1",
                    }
                ],
            },
            {"content": '{"hypotheses": []}'},
        ],
    )

    model = FixtureLLMFactory(root).for_role("gpu_specialist")
    first = model.invoke("analyse")
    second = model.invoke("continue")

    assert first.tool_calls[0]["name"] == "collect_gpu_telemetry"
    assert first.tool_calls[0]["args"] == {"run_id": "WT-001"}
    assert second.content == '{"hypotheses": []}'
    assert second.tool_calls == []


def test_fixture_llm_exhaustion_raises(tmp_path: Path) -> None:
    root = tmp_path / "llm"
    _write_role(root, "gpu_specialist", [{"content": "only turn"}])

    model = FixtureLLMFactory(root).for_role("gpu_specialist")
    model.invoke("first")
    with pytest.raises(FixtureExhausted, match="exhausted 1 recorded turns"):
        model.invoke("second")


def test_fixture_llm_missing_role_raises(tmp_path: Path) -> None:
    root = tmp_path / "llm"
    root.mkdir()
    with pytest.raises(FixtureMiss, match="llm.for_role"):
        FixtureLLMFactory(root).for_role("nobody")


def test_fixture_llm_roles_are_isolated(tmp_path: Path) -> None:
    root = tmp_path / "llm"
    _write_role(root, "gpu_specialist", [{"content": "gpu"}])
    _write_role(root, "ml_specialist", [{"content": "ml"}])

    factory = FixtureLLMFactory(root)
    assert factory.for_role("gpu_specialist").invoke("x").content == "gpu"
    assert factory.for_role("ml_specialist").invoke("x").content == "ml"


def test_fixture_chat_model_is_a_real_langchain_model() -> None:
    """The graph must not be able to tell the difference at the type level."""
    from langchain_core.language_models import BaseChatModel

    model = FixtureChatModel(role="test", turns=[{"content": "ok"}])
    assert isinstance(model, BaseChatModel)
    assert model._llm_type == "warptrace-fixture"

def test_live_model_alias_resolves_short_extractor_name() -> None:
    from app.models.sie_live import resolve_model

    assert resolve_model("gliner2-large-v1") == "fastino/gliner2-large-v1"
    assert resolve_model("Qwen/Qwen3-Embedding-4B") == "Qwen/Qwen3-Embedding-4B"
