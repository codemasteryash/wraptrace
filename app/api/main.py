"""HTTP surface for WarpTrace.

Two endpoints matter: start a run, and decide a patch. Everything else is
observation. The console is server-rendered HTML plus SSE; there is no client
build step and no hidden state in the browser.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.api.manager import TERMINAL, RunConflict, RunManager, RunNotFound
from app.config.providers import ConfigError, resolve_modes
from app.config.settings import Settings, get_settings

CONSOLE = Path(__file__).with_name("console.html")


class IncidentBody(BaseModel):
    incident_id: str | None = Field(default=None, max_length=64)
    text: str = Field(min_length=1)
    repo_root: str | None = None
    existing_script_paths: list[str] = Field(default_factory=list)
    base_sha: str | None = None
    target_sha: str | None = None
    training_command: str | None = None
    log_path: str | None = None
    log_dir: str | None = None
    tools_mode: Literal["live", "fixture"] | None = None


class ApprovalBody(BaseModel):
    approved: bool
    approver: str = Field(min_length=1, max_length=120)
    comment: str = Field(default="", max_length=2000)


class ChatBody(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(
        title="WarpTrace",
        version="0.1.0",
        description="Evidence-weighted GPU/training incident investigation",
    )
    app.state.settings = settings or get_settings()
    app.state.manager = RunManager(app.state.settings)

    def manager(request: Request) -> RunManager:
        return request.app.state.manager

    def current_settings(request: Request) -> Settings:
        return request.app.state.settings

    @app.get("/", response_class=HTMLResponse)
    def console() -> HTMLResponse:
        if not CONSOLE.is_file():
            raise HTTPException(status_code=500, detail="console.html is missing")
        return HTMLResponse(CONSOLE.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health(request: Request) -> dict[str, Any]:
        settings = current_settings(request)
        try:
            modes = resolve_modes(settings)
        except ConfigError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return {
            "ok": True,
            "version": app.version,
            "modes": modes.as_dict(),
            "repository_root": str(settings.repository_root),
            "fixture_root": str(settings.fixture_root),
            "approval_required": settings.approval_required,
        }

    @app.get("/api/incidents/demo")
    def demo_incident(request: Request) -> dict[str, Any]:
        path = current_settings(request).fixture_root / "incidents" / "throughput-regression.json"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="demo incident fixture is missing")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.get("/api/runs")
    def list_runs(request: Request, limit: int = 20) -> dict[str, Any]:
        return {"runs": manager(request).list_runs(limit=max(1, min(limit, 100)))}

    @app.post("/api/runs", status_code=202)
    def create_run(body: IncidentBody, request: Request) -> JSONResponse:
        payload = body.model_dump()
        if not payload.get("incident_id"):
            payload["incident_id"] = manager(request).new_run_id()

        try:
            session = manager(request).create(payload)
        except ConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RunConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        manager(request).start(session)
        return JSONResponse(session.snapshot(), status_code=202)

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str, request: Request) -> dict[str, Any]:
        described = manager(request).describe(run_id)
        if described is None:
            raise HTTPException(status_code=404, detail=f"run {run_id} not found")
        return described

    @app.get("/api/runs/{run_id}/report")
    def get_report(run_id: str, request: Request) -> dict[str, Any]:
        described = manager(request).describe(run_id)
        if described is None:
            raise HTTPException(status_code=404, detail=f"run {run_id} not found")
        report = described.get("final_report")
        if not report:
            raise HTTPException(status_code=409, detail=f"run {run_id} has no report yet")
        return report

    @app.get("/api/runs/{run_id}/report.md", response_class=PlainTextResponse)
    def get_markdown_report(run_id: str, request: Request) -> PlainTextResponse:
        described = manager(request).describe(run_id)
        if described is None:
            raise HTTPException(status_code=404, detail=f"run {run_id} not found")
        report = described.get("final_report") or {}
        ref = report.get("markdown_artifact")
        if not ref:
            raise HTTPException(status_code=409, detail=f"run {run_id} has no Markdown report yet")

        root = current_settings(request).artifact_root.resolve()
        path = (root / ref).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(status_code=404, detail=f"Markdown report for {run_id} is missing")
        return PlainTextResponse(
            path.read_text(encoding="utf-8"),
            media_type="text/markdown; charset=utf-8",
        )

    @app.get("/api/runs/{run_id}/artifacts/{artifact_path:path}")
    def get_artifact(run_id: str, artifact_path: str, request: Request) -> FileResponse:
        """Serve a file under this run's artifact directory only."""
        root = current_settings(request).artifact_root.resolve()
        run_root = (root / run_id).resolve()
        if not run_root.is_relative_to(root) or not run_root.is_dir():
            raise HTTPException(status_code=404, detail=f"run {run_id} not found")

        path = (run_root / artifact_path).resolve()
        if not path.is_relative_to(run_root) or not path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"artifact {artifact_path!r} not found for run {run_id}",
            )
        return FileResponse(path)

    @app.get("/api/runs/{run_id}/events")
    async def events(run_id: str, request: Request) -> EventSourceResponse:
        try:
            session = manager(request).get_session(run_id)
        except RunNotFound as exc:
            raise HTTPException(status_code=404, detail=f"run {run_id} is not active") from exc

        async def stream():
            index = 0
            last_status: str | None = None
            yield {"event": "hello", "data": json.dumps(session.snapshot(), default=str)}
            while True:
                emitted = list(session.context.emitted_events)
                while index < len(emitted):
                    yield {
                        "event": "progress",
                        "data": json.dumps({**emitted[index], "seq": index}, default=str),
                    }
                    index += 1

                status = session.status
                if status != last_status:
                    last_status = status
                    yield {"event": "status", "data": json.dumps(session.snapshot(), default=str)}

                if status in TERMINAL:
                    yield {"event": "done", "data": json.dumps(session.snapshot(), default=str)}
                    break

                await asyncio.sleep(0.25)

        return EventSourceResponse(stream(), ping=15000)

    @app.post("/api/runs/{run_id}/approval", status_code=202)
    def approve(run_id: str, body: ApprovalBody, request: Request) -> dict[str, Any]:
        try:
            session = manager(request).approve(
                run_id,
                {
                    "approved": body.approved,
                    "approver": body.approver,
                    "comment": body.comment,
                },
            )
        except RunNotFound as exc:
            raise HTTPException(status_code=404, detail=f"run {run_id} not found") from exc
        except RunConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return session.snapshot()

    @app.get("/api/runs/{run_id}/chat")
    def get_chat(run_id: str, request: Request) -> dict[str, Any]:
        try:
            messages = manager(request).get_chat(run_id)
        except RunNotFound as exc:
            raise HTTPException(status_code=404, detail=f"run {run_id} not found") from exc
        return {"run_id": run_id, "messages": messages}

    @app.post("/api/runs/{run_id}/chat")
    def post_chat(run_id: str, body: ChatBody, request: Request) -> dict[str, Any]:
        try:
            return manager(request).chat(run_id, body.message)
        except RunNotFound as exc:
            raise HTTPException(status_code=404, detail=f"run {run_id} not found") from exc

    return app


app = create_app()


__all__ = ["app", "create_app"]
