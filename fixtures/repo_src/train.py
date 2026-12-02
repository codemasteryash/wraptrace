#!/usr/bin/env python3
"""Synthetic training workload used as the WarpTrace demo target.

This is a deliberately small, CPU-only stand-in for a real training job. The
*workload* is synthetic so the demo runs on any machine; the WarpTrace pipeline
that investigates it is not.

It honours ``WARTRACE_MAX_STEPS`` so a benchmark can bound execution time, and it
writes ``runs/latest/metrics.json`` so the training-diagnostics tools and the
verifier have real measurements to read.

The dataloader cost model is explicit: throughput degrades when ``num_workers``
is low and ``batch_size`` is high. That makes a configuration patch measurably
different rather than cosmetic.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

import yaml


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _simulate(config: dict, max_steps: int, seed: int) -> dict:
    random.seed(seed)

    batch_size = int(config.get("batch_size", 64))
    num_workers = int(config.get("num_workers", 4))
    hidden_dim = int(config.get("hidden_dim", 128))
    lr = float(config.get("learning_rate", 3e-4))

    # Cost model: compute scales with batch, loader wait falls with workers.
    compute_ms = 4.0 + batch_size * 0.035 + hidden_dim * 0.004
    loader_ms = (22.0 / (1.0 + num_workers)) * (batch_size / 64.0)

    losses: list[float] = []
    grad_norms: list[float] = []
    step_times: list[float] = []

    loss = 2.6
    for step in range(max_steps):
        jitter = random.uniform(-0.01, 0.01)
        step_time = compute_ms + loader_ms + random.uniform(-0.8, 0.8)
        step_times.append(step_time)

        loss = loss * (1.0 - 0.045 * lr * 1000) + jitter
        losses.append(round(max(loss, 0.05), 5))

        grad = 0.8 + 0.25 * math.exp(-0.05 * step) + random.uniform(-0.03, 0.03)
        grad_norms.append(round(grad, 5))

    median_step_ms = statistics.median(step_times)
    samples_per_second = round((batch_size / median_step_ms) * 1000.0, 2)
    precision = str(config.get("precision", "fp32"))
    peak_vram_mb = round(
        1024.0
        + batch_size * (2.6 if precision == "fp16" else 2.0)
        + hidden_dim * 0.5
        + (256.0 if bool(config.get("pin_memory", False)) else 0.0),
        1,
    )

    return {
        "steps": max_steps,
        "samples_per_second": samples_per_second,
        "median_step_time_ms": round(median_step_ms, 3),
        "dataloader_wait_ms": round(loader_ms, 3),
        "compute_ms": round(compute_ms, 3),
        "peak_vram_mb": peak_vram_mb,
        "loss": losses,
        "grad_norm": grad_norms,
        "val_loss": round(losses[-1] * 0.92 + 0.05, 5),
        "val_accuracy": round(min(0.95, 0.55 + 0.0015 * max_steps), 4),
        "config": {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "hidden_dim": hidden_dim,
            "learning_rate": lr,
            "pin_memory": bool(config.get("pin_memory", False)),
            "precision": precision,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthetic training workload")
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("runs/latest/metrics.json"))
    args = parser.parse_args()

    env_steps = os.environ.get("WARTRACE_MAX_STEPS")
    max_steps = args.max_steps or (int(env_steps) if env_steps else 40)

    config = _load_config(args.config)

    started = time.perf_counter()
    metrics = _simulate(config, max_steps=max(1, max_steps), seed=args.seed)
    metrics["wall_time_s"] = round(time.perf_counter() - started, 4)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"steps={metrics['steps']} sps={metrics['samples_per_second']} "
          f"step_ms={metrics['median_step_time_ms']} loader_ms={metrics['dataloader_wait_ms']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
