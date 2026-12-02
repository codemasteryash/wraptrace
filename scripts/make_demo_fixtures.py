"""Author the demo fixtures deterministically.

These are *curated* recordings for the throughput-regression demo, not captures
from a live account. They exist so a fresh clone runs end to end with no spend.

Two properties keep them honest:

* SIE fixture keys are computed with the same ``request_key`` function the
  runtime uses. If the request shape changes, the fixture misses and the run
  fails instead of silently using stale data.
* Every recording is stamped ``source_mode=fixture`` when consumed, and the
  verifier refuses to return PASS on fixture evidence.

There is no live-capture script in this build: recordings are curated here and
the counterfactual metrics are measured with the real training script. Run this
script after changing the incident text or the request builders.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config.settings import Settings  # noqa: E402
from app.demo_repo import ensure_demo_history  # noqa: E402
from app.models.sie_fixture import model_slug, request_key  # noqa: E402
from app.sie_requests import classification_request, extraction_request  # noqa: E402

FIXTURES = ROOT / "fixtures"
RUN_ID = "WT-001"

# Resolve the SHAs from the fixture repository rather than hard-coding them.
# Re-initialising that repository must not silently invalidate the recording.
BASE_SHA, TARGET_SHA = ensure_demo_history(FIXTURES / "repo", FIXTURES / "repo_src")
DIFF_BASE = "baseline"
DIFF_TARGET = "HEAD"

INCIDENT_TEXT = (
    "Training throughput dropped from about 5,500 samples/sec to 2,575 samples/sec "
    "after the latest configuration commit. GPU utilisation is around 35% and "
    "dataloader wait time rose to roughly 176 ms per step. Loss is still decreasing "
    "and there are no NaNs. The only change in the commit was batch_size 64 -> 512 "
    "and num_workers 4 -> 0."
)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_metrics(name: str) -> dict:
    return json.loads((FIXTURES / "repo" / "runs" / name / "metrics.json").read_text(encoding="utf-8"))


def run_patched_metrics(overrides: dict, label: str) -> dict:
    """Measure the counterfactual with the real training script.

    A recording must describe the run it claims to replay. Reusing the baseline
    metrics for a patched configuration would make the fixture internally
    inconsistent, even though the verifier would still refuse to call it PASS.
    """
    import yaml

    config = yaml.safe_load((FIXTURES / "repo" / "configs" / "train.yaml").read_text(encoding="utf-8"))
    config.update(overrides)

    run_dir = FIXTURES / "runs" / RUN_ID
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / f"_{label}.yaml"
    out_path = run_dir / f"_{label}.json"
    config_path.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            "train.py",
            "--config",
            str(config_path),
            "--max-steps",
            "20",
            "--out",
            str(out_path),
        ],
        cwd=str(FIXTURES / "repo"),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(f"patched measurement failed: {completed.stderr[-1000:]}")

    metrics = json.loads(out_path.read_text(encoding="utf-8"))
    metrics.pop("wall_time_s", None)
    config_path.unlink(missing_ok=True)
    out_path.unlink(missing_ok=True)
    return metrics


def write_incident() -> None:
    write_json(
        FIXTURES / "incidents" / "throughput-regression.json",
        {
            "incident_id": RUN_ID,
            "title": "Training throughput halved after a configuration commit",
            "text": INCIDENT_TEXT,
            "repo_root": "fixtures/repo",
            "existing_script_paths": ["train.py", "configs/train.yaml"],
            "base_sha": BASE_SHA,
            "target_sha": TARGET_SHA,
            "training_command": "python train.py --config configs/train.yaml",
            "log_path": None,
        },
    )


def write_history() -> None:
    write_json(
        FIXTURES / "history" / "incidents.json",
        [
            {
                "incident_id": "HIST-001",
                "title": "Throughput collapse after dataloader workers were disabled",
                "summary": "A 2x throughput regression followed a config change that set num_workers to 0 while raising batch_size.",
                "root_cause": "The loader serialised batch preparation, starving the GPU.",
                "fix": "Restore num_workers to at least 4 and re-benchmark.",
                "tags": ["throughput", "dataloader", "num_workers"],
            },
            {
                "incident_id": "HIST-002",
                "title": "CUDA OOM after doubling batch size",
                "summary": "Peak memory rose above the device limit immediately after batch_size was doubled.",
                "root_cause": "Activation memory scaled with batch size without gradient accumulation.",
                "fix": "Halve the micro-batch and accumulate gradients.",
                "tags": ["oom", "memory", "batch_size"],
            },
            {
                "incident_id": "HIST-003",
                "title": "NaN loss after switching to fp16",
                "summary": "Loss became non-finite within 30 steps of enabling fp16 without loss scaling.",
                "root_cause": "Gradient underflow in fp16.",
                "fix": "Enable dynamic loss scaling or use bf16.",
                "tags": ["nan", "instability", "precision"],
            },
        ],
    )


def write_run_fixtures() -> None:
    baseline = load_metrics("baseline")
    current = load_metrics("latest")
    # The counterfactual is measured, not assumed. Restoring the workers on the
    # regression configuration is the run the experiment claims to replay, and
    # the verifier replays the same patched measurement.
    patched = run_patched_metrics({"num_workers": 4}, "experiment_num_workers_4")
    write_json(FIXTURES / "runs" / RUN_ID / "baseline_metrics.json", baseline)

    write_json(
        FIXTURES / "runs" / RUN_ID / "gpu.json",
        {
            "gpu": "NVIDIA A100-SXM4-80GB",
            "gpu_memory_used_mb": 41200,
            "gpu_memory_total_mb": 81920,
            "gpu_utilization_percent": 34,
            "temperature_c": 61,
            "power_draw_w": 210,
            "observed_at": "2026-12-02T10:00:00+00:00",
        },
    )

    samples = [
        {"t_ms": 0, "utilization_percent": 31, "memory_used_mb": 41000},
        {"t_ms": 200, "utilization_percent": 12, "memory_used_mb": 41100},
        {"t_ms": 400, "utilization_percent": 8, "memory_used_mb": 41120},
        {"t_ms": 600, "utilization_percent": 64, "memory_used_mb": 41200},
        {"t_ms": 800, "utilization_percent": 92, "memory_used_mb": 41210},
        {"t_ms": 1000, "utilization_percent": 18, "memory_used_mb": 41200},
        {"t_ms": 1200, "utilization_percent": 9, "memory_used_mb": 41180},
        {"t_ms": 1400, "utilization_percent": 7, "memory_used_mb": 41170},
        {"t_ms": 1600, "utilization_percent": 44, "memory_used_mb": 41200},
        {"t_ms": 1800, "utilization_percent": 11, "memory_used_mb": 41190},
    ]
    utils = [s["utilization_percent"] for s in samples]
    idle = [u for u in utils if u < 20]
    write_json(
        FIXTURES / "runs" / RUN_ID / "profile.json",
        {
            "run_id": RUN_ID,
            "samples": samples,
            "summary": {
                "samples": len(samples),
                "mean_utilization_percent": round(sum(utils) / len(utils), 2),
                "idle_fraction": round(len(idle) / len(utils), 3),
                "max_utilization_percent": max(utils),
            },
        },
    )

    write_json(
        FIXTURES / "runs" / RUN_ID / "benchmark.json",
        {
            "run_id": RUN_ID,
            "exit_code": 0,
            "elapsed_s": 0.04,
            "metrics": current,
            "artifact_path": f"{RUN_ID}/metrics.json",
        },
    )

    write_json(
        FIXTURES / "runs" / RUN_ID / "experiment_num_workers_4.json",
        {
            "run_id": RUN_ID,
            "overrides": {"num_workers": 4},
            "exit_code": 0,
            "elapsed_s": 0.04,
            "metrics": patched,
            "artifact_path": f"{RUN_ID}/experiment_num_workers_4.json",
        },
    )

    write_json(FIXTURES / "runs" / RUN_ID / "verify.json", patched)


def write_sie_fixtures() -> None:
    settings = Settings()
    classification = classification_request(settings, RUN_ID, INCIDENT_TEXT)
    classification_response = {
        "id": RUN_ID,
        "classifications": [
            {"label": "THROUGHPUT_REGRESSION", "score": 0.94},
            {"label": "CONFIGURATION_ERROR", "score": 0.58},
        ],
        "entities": [],
        "relations": [],
        "objects": [],
        "data": None,
        "error": None,
    }
    key = request_key(
        classification["model"],
        classification["items"],
        labels=classification["labels"],
        instruction=classification["instruction"],
    )
    write_json(
        FIXTURES / "sie" / model_slug(classification["model"]) / f"{key}.json",
        {
            "model": classification["model"],
            "request_key": key,
            "request": classification,
            "response": classification_response,
        },
    )

    extraction = extraction_request(settings, RUN_ID, INCIDENT_TEXT)
    extraction_response = {
        "id": RUN_ID,
        "entities": [
            {"text": "throughput dropped", "label": "symptom", "score": 0.96},
            {"text": "5,500 samples/sec", "label": "expected_value", "score": 0.93},
            {"text": "2,575 samples/sec", "label": "observed_value", "score": 0.95},
            {"text": "dataloader wait time", "label": "metric", "score": 0.88},
            {"text": "176 ms per step", "label": "observed_value", "score": 0.9},
            {"text": "batch_size 64 -> 512", "label": "config_key", "score": 0.92},
            {"text": "num_workers 4 -> 0", "label": "config_key", "score": 0.94},
            {"text": "dataloader", "label": "component", "score": 0.86},
            {"text": "latest configuration commit", "label": "timeframe", "score": 0.71},
        ],
        "classifications": [],
        "relations": [],
        "objects": [],
        "data": None,
        "error": None,
    }
    key = request_key(
        extraction["model"],
        extraction["items"],
        labels=extraction["labels"],
        instruction=extraction["instruction"],
    )
    write_json(
        FIXTURES / "sie" / model_slug(extraction["model"]) / f"{key}.json",
        {
            "model": extraction["model"],
            "request_key": key,
            "request": extraction,
            "response": extraction_response,
        },
    )


def _turn(payload: dict | list) -> dict:
    return {"content": json.dumps(payload)}


def write_llm_fixtures() -> None:
    gpu_round1 = {
        "hypotheses": [
            {
                "hypothesis_id": "H-GPU-1",
                "claim": (
                    "The GPU is starved by the input pipeline: with num_workers=0 and "
                    "batch_size=512, each step spends about 176 ms waiting on the loader "
                    "while the GPU sits near 34% utilisation."
                ),
                "confidence": 0.88,
                "supporting_observations": [
                    "gpu.telemetry",
                    "gpu.profile",
                    "repro.benchmark",
                ],
                "contradicting_observations": [],
                "proposed_experiments": [
                    "Re-run the same config with num_workers=4 and compare samples/sec."
                ],
            },
            {
                "hypothesis_id": "H-GPU-2",
                "claim": "The GPU itself is thermally or power limited.",
                "confidence": 0.12,
                "supporting_observations": ["gpu.telemetry"],
                "contradicting_observations": ["gpu.profile"],
                "proposed_experiments": [],
            },
        ],
        "requested_evidence": [],
        "proposed_next_actions": ["Run the counterfactual with num_workers=4"],
    }

    ml_round1 = {
        "hypotheses": [
            {
                "hypothesis_id": "H-ML-1",
                "claim": (
                    "Training dynamics are healthy: loss decreases, gradients are finite, "
                    "and validation accuracy is unchanged, so this is not numerical "
                    "instability."
                ),
                "confidence": 0.84,
                "supporting_observations": [
                    "training.metrics",
                    "training.nan_scan",
                    "training.validation",
                ],
                "contradicting_observations": [],
                "proposed_experiments": [],
            },
            {
                "hypothesis_id": "H-ML-2",
                "claim": "A lower learning rate explains the throughput drop.",
                "confidence": 0.08,
                "supporting_observations": [],
                "contradicting_observations": ["training.metrics"],
                "proposed_experiments": [],
            },
        ],
        "requested_evidence": [],
        "proposed_next_actions": [],
    }

    code_round1 = {
        "hypotheses": [
            {
                "hypothesis_id": "H-CODE-1",
                "claim": (
                    "The regression is a configuration change: num_workers fell from 4 to 0 "
                    "while batch_size rose from 64 to 512, removing prefetch parallelism "
                    "exactly when each batch became eight times larger."
                ),
                "confidence": 0.9,
                "supporting_observations": [
                    "code.diff",
                    "code.config",
                    "repro.benchmark",
                ],
                "contradicting_observations": [],
                "proposed_experiments": [
                    "Restore num_workers=4 without changing anything else and re-benchmark."
                ],
            },
            {
                "hypothesis_id": "H-CODE-2",
                "claim": "A source-code change in train.py caused the slowdown.",
                "confidence": 0.1,
                "supporting_observations": ["code.git_history"],
                "contradicting_observations": ["code.diff"],
                "proposed_experiments": [],
            },
        ],
        "requested_evidence": [],
        "proposed_next_actions": ["Inspect the config diff"],
    }

    gpu_critique = {
        "critique_of_others": [
            {
                "target_hypothesis_id": "H-ML-2",
                "stance": "DISPUTES",
                "reason": "The metrics show the learning rate was unchanged and loss is still decreasing.",
                "observations": ["code.config", "training.metrics"],
            },
            {
                "target_hypothesis_id": "H-CODE-1",
                "stance": "SUPPORTS",
                "reason": "The config diff removes the prefetch workers that keep the GPU fed.",
                "observations": ["code.diff", "gpu.profile"],
            },
        ],
        "requested_evidence": [],
        "proposed_next_actions": [],
    }

    ml_critique = {
        "critique_of_others": [
            {
                "target_hypothesis_id": "H-GPU-1",
                "stance": "UNDECIDED",
                "reason": "Low utilisation is consistent with starvation but does not prove causality on its own.",
                "observations": ["gpu.profile", "repro.benchmark"],
            },
            {
                "target_hypothesis_id": "H-CODE-1",
                "stance": "SUPPORTS",
                "reason": "The diff is the only configuration change and it removes prefetch workers.",
                "observations": ["code.diff"],
            },
        ],
        "requested_evidence": ["A counterfactual with num_workers restored."],
        "proposed_next_actions": [],
    }

    code_critique = {
        "critique_of_others": [
            {
                "target_hypothesis_id": "H-GPU-1",
                "stance": "SUPPORTS",
                "reason": "The profiler idle fraction and the removed workers describe the same stall.",
                "observations": ["gpu.profile", "code.diff"],
            },
            {
                "target_hypothesis_id": "H-ML-2",
                "stance": "DISPUTES",
                "reason": "learning_rate is unchanged in the diff.",
                "observations": ["code.diff"],
            },
        ],
        "requested_evidence": [],
        "proposed_next_actions": [],
    }

    gpu_response = {
        "responses": [
            {
                "critique_id": "C-ml_specialist-2-1",
                "response": "PARTIAL",
                "justification": "The profiler and the counterfactual are needed to establish causality, so the claim is narrowed to a testable starvation hypothesis.",
                "observations": ["gpu.profile", "repro.benchmark"],
            },
            {
                "critique_id": "C-code_specialist-2-1",
                "response": "ACCEPT",
                "justification": "The removed prefetch workers and the profiler idle fraction are the same mechanism.",
                "observations": ["code.diff", "gpu.profile"],
            },
        ],
        "revised_hypotheses": [
            {
                "hypothesis_id": "H-GPU-1",
                "claim": (
                    "The GPU is starved by the input pipeline: num_workers=0 serialises "
                    "batch preparation for 512-sample batches, leaving the GPU idle for "
                    "most of each step."
                ),
                "confidence": 0.9,
                "supporting_observations": [
                    "gpu.telemetry",
                    "gpu.profile",
                    "repro.benchmark",
                    "code.diff",
                ],
                "contradicting_observations": [],
                "proposed_experiments": ["Run the same config with num_workers=4 and compare samples/sec."],
            }
        ],
        "requested_evidence": [],
        "proposed_next_actions": ["Run the counterfactual"],
    }

    ml_response = {
        "responses": [
            {
                "critique_id": "C-gpu_specialist-2-1",
                "response": "REJECT",
                "justification": "training.metrics shows learning_rate is unchanged and the loss curve is still decreasing.",
                "observations": ["training.metrics", "code.config"],
            },
            {
                "critique_id": "C-code_specialist-2-2",
                "response": "REJECT",
                "justification": "The diff changes loader configuration, not the optimiser learning rate.",
                "observations": ["code.diff", "code.config"],
            },
        ],
        "revised_hypotheses": [
            {
                "hypothesis_id": "H-ML-1",
                "claim": (
                    "Training dynamics remain healthy; the regression is confined to "
                    "throughput and is not an instability."
                ),
                "confidence": 0.86,
                "supporting_observations": [
                    "training.metrics",
                    "training.nan_scan",
                    "training.validation",
                ],
                "contradicting_observations": ["code.config"],
                "proposed_experiments": [],
            }
        ],
        "requested_evidence": [],
        "proposed_next_actions": [],
    }

    code_response = {
        "responses": [
            {
                "critique_id": "C-gpu_specialist-2-2",
                "response": "ACCEPT",
                "justification": "The profiler and the diff corroborate the same configuration cause.",
                "observations": ["gpu.profile", "code.diff"],
            },
            {
                "critique_id": "C-ml_specialist-2-2",
                "response": "ACCEPT",
                "justification": "The diff is the only configuration change in the regression commit.",
                "observations": ["code.diff"],
            },
        ],
        "revised_hypotheses": [
            {
                "hypothesis_id": "H-CODE-1",
                "claim": (
                    "The regression is a configuration change: num_workers 4 -> 0 and "
                    "batch_size 64 -> 512. The source file itself is unchanged."
                ),
                "confidence": 0.92,
                "supporting_observations": [
                    "code.diff",
                    "code.config",
                    "repro.benchmark",
                ],
                "contradicting_observations": [],
                "proposed_experiments": ["Restore num_workers=4 and re-benchmark."],
            }
        ],
        "requested_evidence": [],
        "proposed_next_actions": ["Run the counterfactual"],
    }

    consensus_1 = {
        "status": "QUALIFIED_CONSENSUS",
        "agreed_diagnosis": (
            "The evidence points to input-pipeline starvation caused by num_workers=0 "
            "with batch_size=512, but the counterfactual has not been run."
        ),
        "root_cause_hypothesis_id": "H-GPU-1",
        "supporting_observations": [
            "gpu.telemetry",
            "gpu.profile",
            "code.diff",
            "repro.benchmark",
        ],
        "dissent": [
            "The ML specialist notes that low utilisation is consistent with starvation but does not by itself prove causality."
        ],
        "missing_evidence": ["A benchmark with num_workers restored to 4."],
        "next_action": "EXPERIMENT",
        "selected_experiment": "benchmark_config_override",
        "experiment_overrides": {"num_workers": 4},
        "rationale": (
            "Profiler, benchmark and diff evidence agree, but a counterfactual is the "
            "only observation that separates starvation from a coincidental slowdown."
        ),
    }

    consensus_2 = {
        "status": "QUALIFIED_CONSENSUS",
        "agreed_diagnosis": (
            "Dataloader starvation: num_workers=0 serialises loading for 512-sample "
            "batches. Restoring num_workers=4 recovers 5,532 samples/s in the counterfactual."
        ),
        "root_cause_hypothesis_id": "H-GPU-1",
        "supporting_observations": [
            "gpu.profile",
            "experiment.num_workers_4",
            "code.diff",
            "repro.benchmark",
        ],
        "dissent": [
            "The counterfactual ran in a separate process; treat the exact speedup as indicative rather than production-certified."
        ],
        "missing_evidence": [],
        "next_action": "PROPOSE_PATCH",
        "selected_experiment": None,
        "experiment_overrides": {},
        "rationale": (
            "The counterfactual (weight 3), profiler trace (weight 3), benchmark "
            "(weight 3) and config diff (weight 2) all support the same cause."
        ),
    }

    patch = {
        "diff": (
            "--- a/configs/train.yaml\n"
            "+++ b/configs/train.yaml\n"
            "@@ -1,7 +1,7 @@\n"
            " # Training configuration\n"
            " batch_size: 512\n"
            " learning_rate: 0.0003\n"
            "-num_workers: 0\n"
            "+num_workers: 4\n"
            " hidden_dim: 256\n"
            " pin_memory: false\n"
            " precision: fp32\n"
        ),
        "changed_existing_files": ["configs/train.yaml"],
        "rationale": (
            "Restore the prefetch workers removed in the regression commit. The "
            "counterfactual shows this recovers baseline throughput without changing "
            "model quality."
        ),
    }

    llm = FIXTURES / "llm"
    write_json(
        llm / "gpu_specialist.json",
        {
            "role": "gpu_specialist",
            "model": "curated-fixture",
            "turns": [
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "name": "capture_profiler_trace",
                            "args": {"run_id": RUN_ID, "duration_s": 2.0},
                            "id": "gpu-c1",
                        }
                    ],
                },
                _turn(gpu_round1),
            ],
        },
    )
    write_json(
        llm / "ml_specialist.json",
        {
            "role": "ml_specialist",
            "model": "curated-fixture",
            "turns": [
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "name": "detect_nan_inf",
                            "args": {"run_id": RUN_ID},
                            "id": "ml-c1",
                        },
                        {
                            "name": "inspect_validation_quality",
                            "args": {"run_id": RUN_ID},
                            "id": "ml-c2",
                        },
                    ],
                },
                _turn(ml_round1),
            ],
        },
    )
    write_json(
        llm / "code_specialist.json",
        {
            "role": "code_specialist",
            "model": "curated-fixture",
            "turns": [
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "name": "get_git_diff",
                            "args": {"base_sha": DIFF_BASE, "target_sha": DIFF_TARGET},
                            "id": "code-c1",
                        }
                    ],
                },
                _turn(code_round1),
            ],
        },
    )
    write_json(
        llm / "gpu_specialist.critique.json",
        {"role": "gpu_specialist.critique", "model": "curated-fixture", "turns": [_turn(gpu_critique)]},
    )
    write_json(
        llm / "ml_specialist.critique.json",
        {"role": "ml_specialist.critique", "model": "curated-fixture", "turns": [_turn(ml_critique)]},
    )
    write_json(
        llm / "code_specialist.critique.json",
        {"role": "code_specialist.critique", "model": "curated-fixture", "turns": [_turn(code_critique)]},
    )
    write_json(
        llm / "gpu_specialist.response.json",
        {"role": "gpu_specialist.response", "model": "curated-fixture", "turns": [_turn(gpu_response)]},
    )
    write_json(
        llm / "ml_specialist.response.json",
        {"role": "ml_specialist.response", "model": "curated-fixture", "turns": [_turn(ml_response)]},
    )
    write_json(
        llm / "code_specialist.response.json",
        {"role": "code_specialist.response", "model": "curated-fixture", "turns": [_turn(code_response)]},
    )
    for stale in ("gpu_specialist.round2.json", "ml_specialist.round2.json", "code_specialist.round2.json"):
        path = llm / stale
        if path.exists():
            path.unlink()
    write_json(
        llm / "consensus.json",
        {
            "role": "consensus",
            "model": "curated-fixture",
            "turns": [_turn(consensus_1), _turn(consensus_2)],
        },
    )
    write_json(
        llm / "patch_author.json",
        {"role": "patch_author", "model": "curated-fixture", "turns": [_turn(patch)]},
    )


def main() -> int:
    write_incident()
    write_history()
    write_run_fixtures()
    write_sie_fixtures()
    write_llm_fixtures()
    print(f"demo fixtures written under {FIXTURES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
