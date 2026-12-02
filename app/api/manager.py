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
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command

from app.config.providers import ConfigError, LayerMode, resolve_modes
from app.config.settings import Settings
from app.evidence.profile_db import ProfileDatabase
from app.graph.context import RunContext
from app.models.llm_live import LiveLLMFactory
from app.nodes.debate.parsing import content_text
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
        run_settings = self.settings
        tools_override = payload.get("tools_mode")
        if tools_override in {"live", "fixture"}:
            run_settings = self.settings.model_copy(update={"warptrace_tools": tools_override})

        request = RunRequest.from_incident(payload, run_settings)

        with self._lock:
            if request.run_id in self._sessions:
                raise RunConflict(f"run {request.run_id} already exists in this process")
            if (run_settings.artifact_root / request.run_id / "report.json").is_file():
                raise RunConflict(f"run {request.run_id} already has a report on disk")

        modes = resolve_modes(run_settings)
        if modes.run_mode == "live" and not run_settings.approval_required:
            raise ConfigError(
                "a fully live run cannot disable the approval gate; set WARPTRACE_APPROVAL_REQUIRED=true"
            )

        connection = sqlite3.connect(
            str(run_settings.db_path),
            check_same_thread=False,
        )
        checkpointer = SqliteSaver(connection)
        graph, context = build_runtime(
            run_settings,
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
            "existing_script_paths": list(session.request.existing_script_paths),
            "base_sha": session.request.base_sha,
            "target_sha": session.request.target_sha,
            "training_command": session.request.training_command,
            "tools_mode": session.context.modes.tools.value,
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

    # -- follow-up chat ---------------------------------------------------
    def _chat_path(self, run_id: str) -> Path:
        return self.settings.artifact_root / run_id / "chat.json"

    def get_chat(self, run_id: str) -> list[dict[str, Any]]:
        if self.describe(run_id) is None:
            raise RunNotFound(run_id)
        path = self._chat_path(run_id)
        if not path.is_file():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        return data if isinstance(data, list) else []

    def _load_request_meta(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            session = self._sessions.get(run_id)
        if session is not None:
            return {
                "incident_text": session.request.incident_text,
                "repo_root": str(session.request.repo_root),
                "existing_script_paths": list(session.request.existing_script_paths),
                "training_command": session.request.training_command,
                "tools_mode": session.context.modes.tools.value,
            }
        session_path = self.settings.artifact_root / run_id / "session.json"
        if session_path.is_file():
            try:
                data = json.loads(session_path.read_text(encoding="utf-8"))
                req = data.get("request")
                if isinstance(req, dict):
                    return req
            except json.JSONDecodeError:
                pass
        return {}

    def _chat_context_payload(self, run_id: str) -> dict[str, Any]:
        described = self.describe(run_id)
        if described is None:
            raise RunNotFound(run_id)

        report = described.get("final_report") or {}
        approval = described.get("approval_request") or {}
        request_meta = self._load_request_meta(run_id)
        db = ProfileDatabase(self.settings.profile_db)
        profiles = db.profiles_for_run(run_id)
        comparison = db.get_comparison(run_id)

        diff_path = self.settings.artifact_root / run_id / "patch.diff"
        diff_text = diff_path.read_text(encoding="utf-8", errors="replace")[:6000] if diff_path.is_file() else ""
        if not diff_text:
            diff_text = str(approval.get("diff") or (report.get("patch") or {}).get("diff") or "")[:6000]

        return {
            "run_id": run_id,
            "status": described.get("status"),
            "error": described.get("error"),
            "request": request_meta,
            "incident": report.get("incident") or {},
            "diagnosis": report.get("diagnosis") or {},
            "verification": report.get("verification") or approval.get("verification") or {},
            "comparison": (report.get("profiling") or {}).get("comparison") or approval.get("comparison") or (comparison or {}).get("comparison") or {},
            "profiles": profiles,
            "diff": diff_text,
            "promoted_to_repo": bool((report.get("patch") or {}).get("promoted_to_repo") or (comparison or {}).get("promoted_to_repo")),
        }

    def run_and_wait(self, payload: dict[str, Any], *, timeout_s: float = 240.0) -> dict[str, Any]:
        session = self.create(payload)
        self.start(session)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            snap = session.snapshot()
            if snap["status"] not in {"queued", "running"}:
                ctx = self._chat_context_payload(session.run_id)
                ctx["approval_pending"] = snap["status"] == "awaiting_approval"
                return ctx
            time.sleep(0.25)
        ctx = self._chat_context_payload(session.run_id)
        ctx["timed_out"] = True
        return ctx

    def _fixture_chat_reply(self, question: str, ctx_payload: dict[str, Any]) -> str:
        diag = ctx_payload.get("diagnosis") or {}
        ver = ctx_payload.get("verification") or {}
        comp = ctx_payload.get("comparison") or {}
        highlights = comp.get("highlights") or []
        profiles = ctx_payload.get("profiles") or []
        nsys_statuses = [f"{p.get('phase')}:{p.get('nsys_status')}" for p in profiles]
        ncu_statuses = [f"{p.get('phase')}:{p.get('ncu_status')}" for p in profiles]
        parts = [
            f"[fixture-mode summary for {ctx_payload['run_id']}]",
            f"Run status: {ctx_payload.get('status')}. Consensus: {diag.get('consensus_status') or 'pending'}.",
        ]
        if diag.get("agreed_diagnosis"):
            parts.append(f"Diagnosis: {diag['agreed_diagnosis']}")
        if ver.get("status"):
            parts.append(f"Verification verdict: {ver['status']} ({ver.get('reason', '')}).")
        if highlights:
            parts.append("Comparison: " + "; ".join(highlights))
        if nsys_statuses or ncu_statuses:
            parts.append(f"SQL profiles — nsys({', '.join(nsys_statuses)}), ncu({', '.join(ncu_statuses)}).")
        if ctx_payload.get("diff"):
            parts.append("A patch diff has been generated and tested on the isolated copy.")
        parts.append(
            f"(Your question: {question!r}. Set a live FRONTIER_API_KEY in .env for open-ended LLM Q&A.)"
        )
        return "\n".join(parts)

    def chat(self, run_id: str, message: str) -> dict[str, Any]:
        ctx_payload = self._chat_context_payload(run_id)
        history = self.get_chat(run_id)
        modes = resolve_modes(self.settings)
        spawned_run_ids: list[str] = []

        if modes.llm is LayerMode.LIVE:
            model = LiveLLMFactory(self.settings).for_role("chat")
            req_meta = ctx_payload.get("request") or {}

            def _run_live_pipeline(
                incident_prompt: str,
                cuda_or_training_command: str | None = None,
            ) -> str:
                """Run a fresh live WarpTrace diagnosis, isolated patch, profiling, and verification pass."""
                cmd = (cuda_or_training_command or "").strip() or req_meta.get("training_command")
                payload: dict[str, Any] = {
                    "incident_id": self.new_run_id(),
                    "text": incident_prompt.strip() or "Analyze the target code, optimize bottlenecks on an isolated copy, benchmark/profile improvements, and pause for approval.",
                    "repo_root": req_meta.get("repo_root") or str(self.settings.repository_root),
                    "existing_script_paths": list(req_meta.get("existing_script_paths") or []),
                    "training_command": cmd,
                    "tools_mode": "live",
                }
                try:
                    result = self.run_and_wait(payload, timeout_s=360.0)
                except Exception as exc:  # noqa: BLE001
                    return json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
                spawned_run_ids.append(str(result["run_id"]))
                return json.dumps(result, indent=2, default=str)

            live_tool = StructuredTool.from_function(
                func=_run_live_pipeline,
                name="run_live_diagnosis_and_optimization",
                description=(
                    "Execute a real live WarpTrace run on the target repository: compiles/runs CUDA or training code "
                    "on an isolated copy, collects nsys/ncu and runtime profiles into SQLite, debates root causes, "
                    "proposes and benchmarks an optimized patch on the isolated copy, and pauses at the approval gate "
                    "before modifying the real repository."
                ),
            )
            system = (
                "You are the WarpTrace engineering assistant. "
                "When answering questions about an existing run, cite ONLY observed facts from RUN CONTEXT or tool outputs "
                "and never invent metrics or unmeasured claims. "
                "Whenever the user asks you to diagnose, optimize, compile, profile, patch, or re-test the CUDA or training code, "
                "you MUST call `run_live_diagnosis_and_optimization` once (do NOT claim you lack shell, GPU, nvcc, nsys, or ncu access, "
                "and do not call the tool repeatedly in the same turn). "
                "After the tool completes, report the spawned `run_id`, measured diagnosis, code diff, verification verdict, "
                "SQL nsys/ncu profile status, and before/after improvement metrics, and tell the user they can approve applying the patch to the real file."
            )
            lc_messages: list[Any] = [
                HumanMessage(content="RUN CONTEXT:\n" + json.dumps(ctx_payload, indent=2, default=str)),
            ]
            for item in history[-10:]:
                if item.get("role") == "user":
                    lc_messages.append(HumanMessage(content=str(item.get("content", ""))))
                elif item.get("role") == "assistant":
                    lc_messages.append(AIMessage(content=str(item.get("content", ""))))
            lc_messages.append(HumanMessage(content=message))

            agent = create_react_agent(model, tools=[live_tool], prompt=system)
            agent_state = agent.invoke({"messages": lc_messages}, config={"recursion_limit": 8})
            reply = ""
            for msg in reversed(agent_state.get("messages") or []):
                if isinstance(msg, AIMessage):
                    candidate = content_text(msg.content).strip()
                    if candidate:
                        reply = candidate
                        break
            if not reply:
                reply = "(model returned an empty response)"
        else:
            reply = self._fixture_chat_reply(message, ctx_payload)

        now = _now()
        spawned = spawned_run_ids[-1] if spawned_run_ids else None
        assistant_entry: dict[str, Any] = {
            "role": "assistant",
            "content": reply,
            "mode": modes.llm.value,
            "ts": now,
        }
        if spawned:
            assistant_entry["spawned_run_id"] = spawned
        updated = [
            *history,
            {"role": "user", "content": message, "ts": now},
            assistant_entry,
        ]
        chat_path = self._chat_path(run_id)
        chat_path.parent.mkdir(parents=True, exist_ok=True)
        chat_path.write_text(json.dumps(updated, indent=2, default=str), encoding="utf-8")
        if spawned and not self._chat_path(spawned).exists():
            handoff = [
                {"role": "user", "content": message, "ts": now},
                assistant_entry,
            ]
            sp_path = self._chat_path(spawned)
            sp_path.parent.mkdir(parents=True, exist_ok=True)
            sp_path.write_text(json.dumps(handoff, indent=2, default=str), encoding="utf-8")
        return {
            "run_id": run_id,
            "reply": reply,
            "mode": modes.llm.value,
            "messages": updated,
            "spawned_run_id": spawned,
        }


__all__ = [
    "RunManager",
    "RunSession",
    "RunConflict",
    "RunNotFound",
    "TERMINAL",
]
