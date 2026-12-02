"""Run observability: manifest, metrics, event log.

These three artifacts answer different questions, and the tests keep them
separate. The manifest is the reproducibility record, the metrics are the cost
record, and the event log is the ordered history an operator can tail while the
run is still executing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langgraph.runtime import Runtime

from app.config.providers import LayerMode, ProviderModes
from app.evidence.artifacts import FileArtifactStore
from app.evidence.ledger import EvidenceLedger
from app.graph.context import BudgetTracker, RunContext
from app.nodes.report import final_report
from app.observability import EventLog, RunMetrics, build_manifest, config_fingerprint
from app.runtime import RunRequest


def _modes(mode: LayerMode = LayerMode.FIXTURE) -> ProviderModes:
    return ProviderModes(sie=mode, llm=mode, tools=mode)


def _request(tmp_path: Path) -> RunRequest:
    return RunRequest(
        run_id="WT-OBS-001",
        incident_text="throughput halved after a config change",
        repo_root=tmp_path / "repo",
        existing_script_paths=["train.py"],
        base_sha="a" * 40,
        target_sha="b" * 40,
        training_command="python train.py --config configs/train.yaml",
    )


def _context(settings_factory, tmp_path: Path) -> RunContext:
    settings = settings_factory(repository_root=tmp_path / "repo")
    return RunContext(
        run_id="WT-OBS-001",
        settings=settings,
        modes=_modes(),
        sie=None,  # type: ignore[arg-type]
        llm=None,  # type: ignore[arg-type]
        tools=None,  # type: ignore[arg-type]
        policy=None,  # type: ignore[arg-type]
        artifacts=FileArtifactStore(tmp_path / "artifacts"),
        ledger=EvidenceLedger("WT-OBS-001", LayerMode.FIXTURE),
        budgets=BudgetTracker(limits={"experiments": 2}),
        repo_root=tmp_path / "repo",
    )


def test_the_manifest_records_configuration_but_never_credentials(settings_factory, tmp_path: Path) -> None:
    settings = settings_factory(
        repository_root=tmp_path / "repo",
        sie_api_key="sk-sie-super-secret-value",
        frontier_api_key="sk-frontier-super-secret-value",
    )

    manifest = build_manifest(
        run_id="WT-OBS-001",
        settings=settings,
        modes=_modes(),
        request=_request(tmp_path),
        graph_nodes=["intake", "final_report"],
    )
    rendered = json.dumps(manifest)

    assert "sk-sie-super-secret-value" not in rendered
    assert "sk-frontier-super-secret-value" not in rendered
    assert "api_key" not in rendered

    assert manifest["run_id"] == "WT-OBS-001"
    assert manifest["graph_nodes"] == ["intake", "final_report"]
    assert manifest["modes"]["run_mode"] == "fixture"
    assert manifest["config"]["models"]["frontier"] == settings.frontier_model
    assert len(manifest["config_sha256"]) == 64
    assert manifest["config"]["incident"]["text_sha256"]


def test_config_fingerprint_changes_when_behaviour_changes(settings_factory, tmp_path: Path) -> None:
    base = settings_factory(repository_root=tmp_path / "repo")
    changed = settings_factory(repository_root=tmp_path / "repo", performance_repeats=5)

    assert (
        config_fingerprint(base)["verification"]["performance_repeats"]
        != config_fingerprint(changed)["verification"]["performance_repeats"]
    )


def test_metrics_keep_labels_in_the_key() -> None:
    metrics = RunMetrics()
    metrics.increment("llm_calls", role="gpu_specialist", turn="critique")
    metrics.increment("llm_calls", role="gpu_specialist", turn="response")
    metrics.increment("llm_calls", role="consensus", turn="consensus")
    metrics.observe("mcp_latency_ms", 12.34567, tool="repository_summary")

    snapshot = metrics.snapshot()
    assert snapshot["counters"] == {
        "llm_calls{role=consensus,turn=consensus}": 1,
        "llm_calls{role=gpu_specialist,turn=critique}": 1,
        "llm_calls{role=gpu_specialist,turn=response}": 1,
    }
    assert snapshot["values"] == {"mcp_latency_ms{tool=repository_summary}": 12.3457}
    assert snapshot["elapsed_s"] >= 0


def test_the_event_log_round_trips_jsonl(tmp_path: Path) -> None:
    log = EventLog(tmp_path / "events.jsonl")
    log.append({"ts": "2026-01-01T00:00:00+00:00", "run_id": "WT-OBS-001", "node": "intake", "message": "ok"})
    log.append(
        {"ts": "2026-01-01T00:00:01+00:00", "run_id": "WT-OBS-001", "node": "verify", "message": "pass"}
    )

    events = log.read()
    assert [event["node"] for event in events] == ["intake", "verify"]
    assert log.path.read_text(encoding="utf-8").count("\n") == 2


def test_the_final_report_writes_a_metrics_artifact(settings_factory, tmp_path: Path) -> None:
    ctx = _context(settings_factory, tmp_path)
    ctx.metric("llm_calls", role="consensus", turn="consensus")
    ctx.budgets.consume("experiments")

    result = final_report({}, Runtime(context=ctx))  # type: ignore[arg-type]
    report: dict[str, Any] = result["final_report"]

    assert report["metrics"]["metrics"]["counters"]["llm_calls{role=consensus,turn=consensus}"] == 1
    assert report["metrics"]["budgets"]["used"] == {"experiments": 1}
    assert Path(ctx.artifacts.path_for(report["metrics_artifact"])).is_file()

    artifact = json.loads(
        Path(ctx.artifacts.path_for(report["metrics_artifact"])).read_text(encoding="utf-8")
    )
    assert artifact["budgets"]["remaining"] == {"experiments": 1}
