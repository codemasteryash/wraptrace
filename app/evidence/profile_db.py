"""SQLite store for Nsight profiling traces and before/after run comparisons.

Every execution of the repository under test (initial current run and patched
copy verification) records its metrics alongside ``nsys`` and ``ncu`` summaries
here. Specialists can query prior runs alongside historical logs, and the
approval gate receives the structured improvement table before anything touches
the real repository.
"""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import threading
import uuid
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()

_DDL = """
CREATE TABLE IF NOT EXISTS run_profiles (
    profile_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    phase TEXT NOT NULL,
    repo_root TEXT NOT NULL,
    target_sha TEXT,
    command TEXT,
    source_mode TEXT NOT NULL,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    nsys_status TEXT NOT NULL DEFAULT 'unavailable',
    nsys_summary_json TEXT NOT NULL DEFAULT '{}',
    nsys_artifact_path TEXT,
    ncu_status TEXT NOT NULL DEFAULT 'unavailable',
    ncu_summary_json TEXT NOT NULL DEFAULT '{}',
    ncu_artifact_path TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_run_profiles_run ON run_profiles(run_id, created_at);
CREATE INDEX IF NOT EXISTS idx_run_profiles_repo ON run_profiles(repo_root, created_at);

CREATE TABLE IF NOT EXISTS run_comparisons (
    run_id TEXT PRIMARY KEY,
    baseline_profile_id TEXT,
    patched_profile_id TEXT,
    verdict TEXT,
    comparison_json TEXT NOT NULL DEFAULT '{}',
    approved INTEGER NOT NULL DEFAULT 0,
    promoted_to_repo INTEGER NOT NULL DEFAULT 0,
    promoted_files_json TEXT NOT NULL DEFAULT '[]',
    approver TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _metric_delta(before: float | None, after: float | None, *, higher_is_better: bool) -> dict[str, Any]:
    if before is None and after is None:
        return {"before": None, "after": None, "delta": None, "delta_pct": None, "improved": None}
    delta = round(after - before, 4) if (before is not None and after is not None) else None
    delta_pct = (
        round(((after - before) / before) * 100.0, 2)
        if (before is not None and after is not None and before != 0)
        else None
    )
    improved: bool | None = None
    if delta is not None:
        improved = delta > 0 if higher_is_better else delta < 0
    return {
        "before": round(before, 4) if before is not None else None,
        "after": round(after, 4) if after is not None else None,
        "delta": delta,
        "delta_pct": delta_pct,
        "improved": improved,
    }


def compute_profile_comparison(
    before_metrics: Mapping[str, Any] | None,
    after_metrics: Mapping[str, Any] | None,
    *,
    before_nsight: Mapping[str, Any] | None = None,
    after_nsight: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a deterministic before-vs-after improvement table."""
    before = dict(before_metrics or {})
    after = dict(after_metrics or {})

    metrics_diff = {
        "samples_per_second": _metric_delta(
            _num(before.get("samples_per_second")),
            _num(after.get("samples_per_second")),
            higher_is_better=True,
        ),
        "median_step_time_ms": _metric_delta(
            _num(before.get("median_step_time_ms")),
            _num(after.get("median_step_time_ms")),
            higher_is_better=False,
        ),
        "peak_vram_mb": _metric_delta(
            _num(before.get("peak_vram_mb")),
            _num(after.get("peak_vram_mb")),
            higher_is_better=False,
        ),
        "val_loss": _metric_delta(
            _num(before.get("val_loss")),
            _num(after.get("val_loss")),
            higher_is_better=False,
        ),
        "val_accuracy": _metric_delta(
            _num(before.get("val_accuracy")),
            _num(after.get("val_accuracy")),
            higher_is_better=True,
        ),
    }

    before_sps = metrics_diff["samples_per_second"]["before"]
    after_sps = metrics_diff["samples_per_second"]["after"]
    speedup_x = round(after_sps / before_sps, 3) if (before_sps and after_sps) else None

    b_nsys = ((before_nsight or {}).get("nsys") or {}) if before_nsight else {}
    a_nsys = ((after_nsight or {}).get("nsys") or {}) if after_nsight else {}
    b_ncu = ((before_nsight or {}).get("ncu") or {}) if before_nsight else {}
    a_ncu = ((after_nsight or {}).get("ncu") or {}) if after_nsight else {}

    nsys_diff = {
        "before_status": b_nsys.get("status", "unavailable"),
        "after_status": a_nsys.get("status", "unavailable"),
        "total_kernel_time_ms": _metric_delta(
            _num((b_nsys.get("summary") or {}).get("total_kernel_time_ms")),
            _num((a_nsys.get("summary") or {}).get("total_kernel_time_ms")),
            higher_is_better=False,
        ),
    }
    ncu_diff = {
        "before_status": b_ncu.get("status", "unavailable"),
        "after_status": a_ncu.get("status", "unavailable"),
        "avg_sm_throughput_pct": _metric_delta(
            _num((b_ncu.get("summary") or {}).get("avg_sm_throughput_pct")),
            _num((a_ncu.get("summary") or {}).get("avg_sm_throughput_pct")),
            higher_is_better=True,
        ),
        "avg_dram_throughput_pct": _metric_delta(
            _num((b_ncu.get("summary") or {}).get("avg_dram_throughput_pct")),
            _num((a_ncu.get("summary") or {}).get("avg_dram_throughput_pct")),
            higher_is_better=True,
        ),
        "avg_occupancy_pct": _metric_delta(
            _num((b_ncu.get("summary") or {}).get("avg_occupancy_pct")),
            _num((a_ncu.get("summary") or {}).get("avg_occupancy_pct")),
            higher_is_better=True,
        ),
    }

    highlights: list[str] = []
    sps_pct = metrics_diff["samples_per_second"]["delta_pct"]
    if before_sps is not None and after_sps is not None:
        highlights.append(
            f"Throughput: {before_sps:.2f} -> {after_sps:.2f} samples/s "
            f"({sps_pct:+.1f}%, {speedup_x:.2f}x)"
            if sps_pct is not None and speedup_x is not None
            else f"Throughput: {before_sps:.2f} -> {after_sps:.2f} samples/s"
        )
    step = metrics_diff["median_step_time_ms"]
    if step["before"] is not None and step["after"] is not None:
        highlights.append(
            f"Step time: {step['before']:.2f} -> {step['after']:.2f} ms ({step['delta_pct']:+.1f}%)"
        )
    vloss = metrics_diff["val_loss"]
    if vloss["before"] is not None and vloss["after"] is not None:
        highlights.append(f"Val loss: {vloss['before']:.4f} -> {vloss['after']:.4f}")
    vacc = metrics_diff["val_accuracy"]
    if vacc["before"] is not None and vacc["after"] is not None:
        highlights.append(f"Val accuracy: {vacc['before']:.4f} -> {vacc['after']:.4f}")
    kern = nsys_diff["total_kernel_time_ms"]
    if kern["before"] is not None and kern["after"] is not None:
        highlights.append(
            f"nsys kernel time: {kern['before']:.3f} -> {kern['after']:.3f} ms ({kern['delta_pct']:+.1f}%)"
        )
    sm = ncu_diff["avg_sm_throughput_pct"]
    if sm["before"] is not None and sm["after"] is not None:
        highlights.append(f"ncu SM throughput: {sm['before']:.1f}% -> {sm['after']:.1f}%")

    return {
        "speedup_x": speedup_x,
        "metrics": metrics_diff,
        "nsys": nsys_diff,
        "ncu": ncu_diff,
        "highlights": highlights,
    }


class ProfileDatabase:
    """Thread-safe SQLite repository for profiling runs and comparisons."""

    def __init__(self, db_path: Path):
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        with _LOCK:
            with self._connect() as conn:
                conn.executescript(_DDL)

    def record_profile(
        self,
        *,
        run_id: str,
        phase: str,
        repo_root: str | Path,
        target_sha: str | None = None,
        command: str | None = None,
        source_mode: str = "live",
        metrics: Mapping[str, Any] | None = None,
        nsys: Mapping[str, Any] | None = None,
        ncu: Mapping[str, Any] | None = None,
    ) -> str:
        profile_id = f"PROF-{uuid.uuid4().hex[:12]}"
        nsys_map = dict(nsys or {})
        ncu_map = dict(ncu or {})
        now = _now()

        with _LOCK:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO run_profiles (
                        profile_id, run_id, phase, repo_root, target_sha, command,
                        source_mode, metrics_json,
                        nsys_status, nsys_summary_json, nsys_artifact_path,
                        ncu_status, ncu_summary_json, ncu_artifact_path,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        profile_id,
                        run_id,
                        phase,
                        str(repo_root),
                        target_sha,
                        command,
                        source_mode,
                        json.dumps(dict(metrics or {}), default=str),
                        str(nsys_map.get("status", "unavailable")),
                        json.dumps(nsys_map, default=str),
                        nsys_map.get("artifact_path"),
                        str(ncu_map.get("status", "unavailable")),
                        json.dumps(ncu_map, default=str),
                        ncu_map.get("artifact_path"),
                        now,
                    ),
                )
        return profile_id

    def record_comparison(
        self,
        *,
        run_id: str,
        baseline_profile_id: str | None,
        patched_profile_id: str | None,
        verdict: str | None,
        comparison: Mapping[str, Any],
    ) -> None:
        now = _now()
        payload = json.dumps(dict(comparison), default=str)
        with _LOCK:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO run_comparisons (
                        run_id, baseline_profile_id, patched_profile_id, verdict,
                        comparison_json, approved, promoted_to_repo, promoted_files_json,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, 0, 0, '[]', ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        baseline_profile_id = excluded.baseline_profile_id,
                        patched_profile_id = excluded.patched_profile_id,
                        verdict = excluded.verdict,
                        comparison_json = excluded.comparison_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        run_id,
                        baseline_profile_id,
                        patched_profile_id,
                        verdict,
                        payload,
                        now,
                        now,
                    ),
                )

    def mark_promoted(
        self,
        *,
        run_id: str,
        approved: bool,
        promoted: bool,
        files: list[str] | None = None,
        approver: str | None = None,
    ) -> None:
        now = _now()
        with _LOCK:
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT run_id FROM run_comparisons WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO run_comparisons (
                            run_id, comparison_json, approved, promoted_to_repo,
                            promoted_files_json, approver, created_at, updated_at
                        ) VALUES (?, '{}', ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            run_id,
                            int(approved),
                            int(promoted),
                            json.dumps(list(files or [])),
                            approver,
                            now,
                            now,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE run_comparisons
                        SET approved = ?, promoted_to_repo = ?, promoted_files_json = ?,
                            approver = ?, updated_at = ?
                        WHERE run_id = ?
                        """,
                        (
                            int(approved),
                            int(promoted),
                            json.dumps(list(files or [])),
                            approver,
                            now,
                            run_id,
                        ),
                    )

    def latest_profiles(
        self,
        *,
        repo_root: str | Path | None = None,
        exclude_run_id: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if repo_root is not None:
            clauses.append("repo_root = ?")
            params.append(str(repo_root))
        if exclude_run_id is not None:
            clauses.append("run_id != ?")
            params.append(exclude_run_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, limit))

        with _LOCK:
            with self._connect() as conn:
                rows = conn.execute(
                    f"SELECT * FROM run_profiles {where} ORDER BY created_at DESC LIMIT ?",
                    params,
                ).fetchall()

        return [self._row_to_profile(row) for row in rows]

    def profiles_for_run(self, run_id: str) -> list[dict[str, Any]]:
        with _LOCK:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM run_profiles WHERE run_id = ? ORDER BY created_at ASC",
                    (run_id,),
                ).fetchall()
        return [self._row_to_profile(row) for row in rows]

    def get_comparison(self, run_id: str) -> dict[str, Any] | None:
        with _LOCK:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM run_comparisons WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
        if row is None:
            return None
        return {
            "run_id": row["run_id"],
            "baseline_profile_id": row["baseline_profile_id"],
            "patched_profile_id": row["patched_profile_id"],
            "verdict": row["verdict"],
            "comparison": json.loads(row["comparison_json"] or "{}"),
            "approved": bool(row["approved"]),
            "promoted_to_repo": bool(row["promoted_to_repo"]),
            "promoted_files": json.loads(row["promoted_files_json"] or "[]"),
            "approver": row["approver"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _row_to_profile(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "profile_id": row["profile_id"],
            "run_id": row["run_id"],
            "phase": row["phase"],
            "repo_root": row["repo_root"],
            "target_sha": row["target_sha"],
            "command": row["command"],
            "source_mode": row["source_mode"],
            "metrics": json.loads(row["metrics_json"] or "{}"),
            "nsys_status": row["nsys_status"],
            "nsys": json.loads(row["nsys_summary_json"] or "{}"),
            "nsys_artifact_path": row["nsys_artifact_path"],
            "ncu_status": row["ncu_status"],
            "ncu": json.loads(row["ncu_summary_json"] or "{}"),
            "ncu_artifact_path": row["ncu_artifact_path"],
            "created_at": row["created_at"],
        }


__all__ = ["ProfileDatabase", "compute_profile_comparison"]
