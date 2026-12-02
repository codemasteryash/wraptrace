"""In-process run manager for the HTTP console.

A run is a thread plus a checkpointed graph. The manager owns the thread, the
approval handshake and the event cursor; the graph owns the investigation. No
endpoint reaches into graph internals.

Limitation, stated rather than hidden: sessions live in this process. Finished
runs remain readable from their artifacts after a restart, but an interrupted
run cannot be resumed across a restart. That would require rebuilding the
``RunContext`` (ports, ledger, budgets) from the checkpoint, which is a
deliberate later step rather than something this console pretends to do.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from app.config.providers import ConfigError, resolve_modes
from app.config.settings import Settings
from app.graph.context import RunContext
from app.runtime import RunRequest, build_runtime, initial_state, run_config

RunStatus = Literal["queued", "running", "awaiting_approval", "completed", "failed"]

TERMINAL: frozenset[str] = frozenset({"completed", "failed"})


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class RunConflict(RuntimeError):
    """The requested transition is not legal for the run's current state."""


class RunNotFound(KeyError):
    """No in-memory session and no persisted report for this id."""


@dataclass
class RunSession:
    run_id: str
    request: RunRequest
    context: RunContext
    graph: Any
    config: dict[str, Any]
    checkpointer: SqliteSaver
    connection: sqlite3.Connection
    status: RunStatus = "queued"
    result: dict[str, Any] | None = None
    final_report: dict[str, Any] | None = None
    approval_request: dict[str, Any] | None = None
    approval_decision: dict[str, Any] | None = None
    error: str | None = None
    created_at: str = field(default_factory=_now)
    finished_at: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def set_status(self, status: RunStatus, *, error: str | None = None) -> None:
        with self.lock:
            self.status = status
            if error is not None:
                self.error = error
            if status in TERMINAL:
                self.finished_at = _now()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "run_id": self.run_id,
                "status": self.status,
                "run_mode": self.context.modes.run_mode,
                "layer_modes": self.context.modes.as_dict(),
                "created_at": self.created_at,
                "finished_at": self.finished_at,
                "error": self.error,
                "approval_request": self.approval_request,
                "approval_decision": self.approval_decision,
                "final_report": self.final_report,
                "budgets": self.context.budgets.snapshot(),
                "metrics": self.context.metrics.snapshot(),
            }


class RunManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        # The SQLite connection is opened before the runtime is built, so the
        # artifact directory must exist first.
        settings.ensure_dirs()
        self._sessions: dict[str, RunSession] = {}
        self._lock = threading.Lock()

    # -- lifecycle --------------------------------------------------------
    def create(self, payload: dict[str, Any]) -> RunSession:
        request = RunRequest.from_incident(payload, self.settings)

        with self._lock:
            if request.run_id in self._sessions:
                raise RunConflict(f"run {request.run_id} already exists in this process")
            if (self.settings.artifact_root / request.run_id / "report.json").is_file():
                raise RunConflict(f"run {request.run_id} already has a report on disk")

        modes = resolve_modes(self.settings)
        if modes.run_mode == "live" and not self.settings.approval_required:
            raise ConfigError(
                "a fully live run cannot disable the approval gate; set WARPTRACE_APPROVAL_REQUIRED=true"
            )

        connection = sqlite3.connect(
            str(self.settings.db_path),
            check_same_thread=False,
        )
        checkpointer = SqliteSaver(connection)
        graph, context = build_runtime(
            self.settings,
            request,
            checkpointer=checkpointer,
            modes=modes,
        )
        session = RunSession(
            run_id=request.run_id,
            request=request,
            context=context,
            graph=graph,
            config=run_config(request.run_id),
            checkpointer=checkpointer,
            connection=connection,
        )

        with self._lock:
            self._sessions[request.run_id] = session
        return session

    def start(self, session: RunSession) -> None:
        session.set_status("running")
        thread = threading.Thread(
            target=self._invoke,
            args=(session, initial_state(session.request)),
            name=f"warptrace-{session.run_id}",
            daemon=True,
        )
        thread.start()

    def approve(self, run_id: str, decision: dict[str, Any]) -> RunSession:
        session = self.get_session(run_id)
        with session.lock:
            if session.status != "awaiting_approval":
                raise RunConflict(f"run {run_id} is {session.status}, not awaiting approval")
            session.status = "running"
            session.approval_request = None
            session.approval_decision = decision

        thread = threading.Thread(
            target=self._invoke,
            args=(session, Command(resume=decision)),
            name=f"warptrace-{run_id}-resume",
            daemon=True,
        )
        thread.start()
        return session

    def _invoke(self, session: RunSession, graph_input: Any) -> None:
        try:
            result = session.graph.invoke(
                graph_input,
                config=session.config,
                context=session.context,
            )
        except Exception as exc:  # noqa: BLE001 - the session records failure
            session.set_status("failed", error=f"{type(exc).__name__}: {exc}")
            self._persist_session(session)
            return

        if "__interrupt__" in result:
            interrupts = result.get("__interrupt__") or ()
            payload = interrupts[0].value if interrupts else {}
            with session.lock:
                session.approval_request = payload if isinstance(payload, dict) else {}
                session.status = "awaiting_approval"
            self._persist_session(session)
            return

        report = result.get("final_report")
        with session.lock:
            session.result = result
            session.final_report = report if isinstance(report, dict) else None
            session.status = "completed" if report else "failed"
            session.finished_at = _now()
            if report is None:
                session.error = "graph finished without producing a report"
        self._persist_session(session)

    def _persist_session(self, session: RunSession) -> None:
        payload = session.snapshot()
        payload["request"] = {
            "incident_text": session.request.incident_text,
            "repo_root": str(session.request.repo_root),
            "base_sha": session.request.base_sha,
            "target_sha": session.request.target_sha,
            "training_command": session.request.training_command,
        }
        target = self.settings.artifact_root / session.run_id / "session.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    # -- reads ------------------------------------------------------------
    def get_session(self, run_id: str) -> RunSession:
        with self._lock:
            session = self._sessions.get(run_id)
        if session is None:
            raise RunNotFound(run_id)
        return session

    def describe(self, run_id: str) -> dict[str, Any] | None:
        try:
            return self.get_session(run_id).snapshot()
        except RunNotFound:
            pass

        report_path = self.settings.artifact_root / run_id / "report.json"
        if not report_path.is_file():
            return None
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        return {
            "run_id": run_id,
            "status": "completed",
            "run_mode": report.get("run_mode"),
            "layer_modes": report.get("layer_modes"),
            "created_at": None,
            "finished_at": report.get("generated_at"),
            "error": None,
            "approval_request": None,
            "approval_decision": None,
            "final_report": report,
            "persisted": True,
        }

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        summaries: dict[str, dict[str, Any]] = {}
        root = self.settings.artifact_root
        if root.is_dir():
            for path in sorted(root.glob("*/report.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                try:
                    report = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
                summaries[path.parent.name] = {
                    "run_id": path.parent.name,
                    "status": report.get("status"),
                    "run_mode": report.get("run_mode"),
                    "verdict": (report.get("verification") or {}).get("status"),
                    "generated_at": report.get("generated_at"),
                }
                if len(summaries) >= limit:
                    break

        with self._lock:
            active = list(self._sessions.values())
        for session in active:
            summaries[session.run_id] = {
                "run_id": session.run_id,
                "status": session.status,
                "run_mode": session.context.modes.run_mode,
                "verdict": (session.final_report or {}).get("verification", {}).get("status")
                if session.final_report
                else None,
                "generated_at": session.finished_at,
            }
        return list(summaries.values())[:limit]

    def new_run_id(self, prefix: str = "WT") -> str:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        return f"{prefix}-{stamp}-{uuid.uuid4().hex[:4]}"


__all__ = [
    "RunManager",
    "RunSession",
    "RunConflict",
    "RunNotFound",
    "TERMINAL",
]
