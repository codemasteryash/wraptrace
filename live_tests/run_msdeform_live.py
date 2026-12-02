"""Live run of the WarpTrace pipeline against the MSDeformAttn CUDA kernel.

This is an out-of-domain probe: the kernel is real source, but the repository
has no train.py/configs harness, so the deterministic build gate cannot evaluate
a CUDA translation unit. The run is still fully live: SIE performs classification,
extraction, embeddings and reranking; the frontier role is the SIE-hosted
OpenAI-compatible endpoint.

Usage:
    .\\venv\\Scripts\\python.exe live_tests\\run_msdeform_live.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.types import Command  # noqa: E402

from app.config.settings import Settings  # noqa: E402
from app.runtime import RunRequest, build_runtime, initial_state, run_config  # noqa: E402

HERE = ROOT / "live_tests" / "msdeform"
INCIDENT = HERE / "incident.json"
OUT = HERE / "live_run"


def _sie_key() -> str:
    for line in (ROOT / ".env.real-backup").read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("SIE_API_KEY"):
            value = line.split("=", 1)[1].strip()
            if value:
                return value
    raise SystemExit("SIE_API_KEY not found in .env.real-backup")


def main() -> int:
    key = _sie_key()
    OUT.mkdir(parents=True, exist_ok=True)

    settings = Settings(
        sie_api_key=key,
        frontier_api_key=key,
        frontier_provider="openai",
        frontier_base_url="https://api.superlinked.com/v1",
        frontier_model="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        warptrace_tools="live",
        repository_root=HERE / "repo",
        artifact_root=HERE / "artifacts",
        approval_required=False,
        # A CUDA tree has no train.py/configs harness, so a repair attempt would
        # only spend model calls on a gate this repository cannot satisfy.
        max_repair_attempts=0,
        performance_repeats=1,
        performance_warmup_steps=0,
    )

    payload = json.loads(INCIDENT.read_text(encoding="utf-8"))
    payload["repo_root"] = str((HERE / "repo").resolve())
    request = RunRequest.from_incident(payload, settings)

    started = time.monotonic()
    graph, context = build_runtime(settings, request, checkpointer=InMemorySaver())
    config = run_config(request.run_id)

    print(f"run {request.run_id} | modes {context.modes.as_dict()}", flush=True)
    result = graph.invoke(initial_state(request), config=config, context=context)
    print(f"first pass: {len(context.emitted_events)} events", flush=True)

    if "__interrupt__" in result:
        print("approval interrupt received; approving", flush=True)
        result = graph.invoke(
            Command(resume={"approved": True, "approver": "live-test", "comment": "live probe"}),
            config=config,
            context=context,
        )

    elapsed = round(time.monotonic() - started, 2)
    report = result.get("final_report") or {}

    transcript = {
        "run_id": request.run_id,
        "elapsed_s": elapsed,
        "modes": context.modes.as_dict(),
        "events": context.emitted_events,
        "tool_results": result.get("tool_results") or [],
        "report": report,
        "final_state_keys": sorted(result.keys()),
        "errors": result.get("errors") or [],
    }
    (OUT / "transcript.json").write_text(json.dumps(transcript, indent=2), encoding="utf-8")
    (OUT / "final_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nRESULT")
    print(f"  status: {report.get('status')}")
    print(f"  run_mode: {report.get('run_mode')}")
    print(f"  consensus: {(report.get('diagnosis') or {}).get('consensus_status')}")
    print(f"  verdict: {(report.get('verification') or {}).get('status')}")
    print(f"  reason: {(report.get('verification') or {}).get('reason')}")
    for gate in (report.get("verification") or {}).get("gates", []):
        print(
            f"  gate {gate['gate']}: {'pass' if gate['passed'] else 'fail'} "
            f"[{gate['source_mode']}] {gate.get('detail', '')}"
        )
    print(f"  evidence items: {len(report.get('evidence', []))}")
    print(f"  artifact: {report.get('artifact_path')}")

    patch = result.get("candidate_patch") or {}
    if patch.get("diff"):
        (OUT / "candidate_patch.diff").write_text(patch["diff"], encoding="utf-8")
        print(f"  patch: {len(patch['diff'].splitlines())} diff lines")

    if result.get("errors"):
        print("\nERRORS")
        for error in result["errors"]:
            print(f"  {error}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
