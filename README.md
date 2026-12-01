# WarpTrace

WarpTrace investigates GPU and training incidents in an existing PyTorch
repository. It collects engineering evidence, runs a three-specialist debate
with evidence-weighted consensus, proposes a minimal patch to existing files,
and verifies that patch with deterministic gates before a human approves it.

The system is built so that **the same pipeline runs in fixture mode and live
mode**. Only the three outbound ports change: SIE, the frontier model, and the
engineering tools. Nothing inside the graph knows which mode it is in.

## What the demo shows

The checked-in incident is a throughput regression: a commit raised
`batch_size` from 64 to 512 and set `num_workers` from 4 to 0. Throughput fell
from ~5,532 to ~2,575 samples/s.

```text
fixture tools  → INCONCLUSIVE   (all gates pass, but the measurements are recorded)
live tools     → PASS           (the same gates pass on measurements this host took)
```

The live-tools path runs the real training script on CPU, so it works without a
GPU. GPU telemetry reports `unavailable` on such a host, and the debate proceeds
without it rather than inventing a reading.

## Quickstart

Python 3.12 is required.

```powershell
py -3.12 -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env

# Build the two-commit demo repository (idempotent; also ensured by run_demo.py).
venv\Scripts\python.exe scripts\bootstrap_demo.py

# Fixture mode: no network, no spend, no GPU.
venv\Scripts\python.exe scripts\run_demo.py --no-approval
```

Expected result: `status: inconclusive`, `verdict: INCONCLUSIVE`, consensus
`QUALIFIED_CONSENSUS`, 20 evidence items, and four passing gates whose
`source_mode` is `fixture` for the measured gates.

Run the same graph with live engineering tools:

```powershell
venv\Scripts\python.exe scripts\run_demo.py --no-approval --tools live
```

Expected result: `status: completed`, `verdict: PASS`, and a performance gate of
`8820.19` patched vs `2574.82` current samples/s.

To exercise the human gate and the reject path:

```powershell
venv\Scripts\python.exe scripts\run_demo.py            # pauses, then a scripted approver resumes
venv\Scripts\python.exe scripts\run_demo.py --reject   # patch rejected, run ends rejected
```

The CLI demo resumes with a scripted approver (`demo-operator`). For an actual
operator decision, use the HTTP console below.

## HTTP console

```powershell
venv\Scripts\python.exe -m uvicorn app.api.main:app --port 8000
```

Open <http://127.0.0.1:8000>. The console is server-rendered HTML plus an SSE
event stream; there is no client build step.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Console |
| `GET` | `/api/health` | Modes, approval policy, version |
| `GET` | `/api/incidents/demo` | Demo incident payload |
| `POST` | `/api/runs` | Start a run (202) |
| `GET` | `/api/runs` | List runs known to this process |
| `GET` | `/api/runs/{id}` | Session snapshot |
| `GET` | `/api/runs/{id}/report` | Final report from artifacts |
| `GET` | `/api/runs/{id}/events` | SSE timeline |
| `POST` | `/api/runs/{id}/approval` | Approve or reject the patch |

Run sessions are in-process. A finished run's report is also written to
`artifacts/<run_id>/report.json`; an interrupted run cannot be resumed after a
process restart.

## How a run works

```text
intake → preprocess/redact → SIE extract → SIE classify → route
      → history, reproduction, GPU, training, source diagnostics (fan-out)
      → debate subgraph
            round 1: three specialists with their own read-only tools
            round 2: cross-critique
            consensus: support floor, contradiction check, dissent preserved
            optional: one discriminating experiment (config override)
      → recommend → patch author → approval gate
      → apply in an isolated git worktree → four verification gates → report
```

The main graph is in `app/graph/builder.py`; the debate subgraph is in
`app/nodes/debate/graph.py`.

### The diagram is checked, not drawn by hand

![WarpTrace pipeline](docs/graph.png)

`scripts/draw_graph.py` declares the node and edge sets explicitly, refuses to
draw an undeclared edge, and fails if a declared edge is missing. The test suite
compiles both graphs and asserts those sets are exactly the compiled topology:

```powershell
venv\Scripts\python.exe -m pytest tests/test_diagram_conformance.py -q
venv\Scripts\python.exe scripts\draw_graph.py
```

The end-to-end test also asserts that the demo incident actually executes the
happy-path nodes, and `tests/test_branches.py` drives the branches the demo does
not take (`human_review`, `retry_prepare`, `forge_tool`, and `decide_next`).
`forge_tool` is drawn as a placeholder because that is what it is: it records a
refusal and creates nothing.

### Evidence weighting

Every observation is written to one ledger with a fixed weight:

| Class | Weight | Example |
|---|---|---|
| measurement | 3 | benchmark, profiler, verifier gate |
| repository | 2 | git diff, source inspection |
| extraction | 1 | SIE classification or entity extraction |
| assertion | 0 | a model claim with no observation behind it |

Specialists cite **observation names** (`gpu.profile`, `code.diff`), never
runtime evidence IDs. The ledger resolves names to IDs; an invented name is
dropped and contributes zero. Consensus cannot upgrade a claim below the
support floor into a patch request. That rule is enforced in code
(`app/nodes/debate/consensus.py`), not only in the prompt.

### Verification

`app/verification/verifier.py` runs four gates against the patched worktree:

1. **build** — the script compiles and the config parses.
2. **correctness** — loss is finite and matches the baseline within tolerance.
3. **quality** — validation accuracy and loss do not regress beyond tolerance.
4. **performance** — patched throughput improves beyond the noise band and does
   not fall below the baseline.

The verdict matrix is deterministic:

- any failed mandatory gate → `REJECT`;
- all mandatory gates pass but any consumed fixture evidence → `INCONCLUSIVE`;
- all mandatory gates pass on live evidence → `PASS`.

The verifier is the only component allowed to return `PASS`.

## Provider modes and the fake-key contract

`app/config/providers.py` is the only place that classifies credentials.

A credential is a **test credential** only when it is one of the exact words
`dummy`, `fake`, `test`, `offline`, `changeme`, or starts with
`sk-sie-dummy-`, `sk-sie-test-`, `sk-dummy-`, `sk-test-`, `dummy-`, or
`fake-`.

- A test credential selects the fixture implementation for that port.
- A missing/empty credential is **not** dummy. It raises `ConfigError` in live
  mode instead of silently falling back.
- `WARPTRACE_TOOLS` selects the tool layer explicitly (`fixture` or `live`),
  because tools have no credential of their own.
- A live frontier provider also requires an explicit `FRONTIER_MODEL`.

The three ports are declared in `app/models/ports.py`:

- `SIEPort` — classify, extract, encode, score, redact;
- `LLMFactory` — one chat model per role;
- `ToolRegistry` — per-run tools bound to a repository and policy.

`ProviderModes.run_mode` is `fixture`, `live`, or `mixed`, and every report
records the three layer modes.

## Fixtures are recordings, not inventions

Fixture mode is not a mock of the pipeline. It replaces the network boundary:

- **SIE** replays a response only for an exact request key, computed as
  `sha256(model + items + labels + output_schema + instruction)[:16]`. A changed
  prompt changes the key and raises `FixtureMiss`; it never falls back to a
  nearby recording.
- **LLM** replays ordered turns per role from `fixtures/llm/<role>.json`. Running
  out raises `FixtureExhausted`.
- **Tools** read recorded measurements from `fixtures/runs/<run_id>/`.

The demo recordings are produced by `scripts/make_demo_fixtures.py`. The
counterfactual metrics are **measured** by running the real `train.py` with the
patched configuration, not copied from the baseline. Re-run the generator after
changing the incident text or the request builders.

There is no live-capture script in this build. Recordings are curated and
measured; capturing them from a live account is a documented next step, not a
hidden behaviour.

## Safety boundaries

These checks run before a filesystem read, a subprocess, or `git apply`:

- **Path policy** — relative paths only, inside the approved repository,
  allowlisted extensions, symlink escapes rejected.
- **Command policy** — only `python <script>.py ...`; shell metacharacters,
  absolute paths, and `..` arguments rejected.
- **Patch policy** — existing files only; no new files, deletions, renames, or
  `/dev/null`.
- **Artifact policy** — artifact references cannot be absolute or contain `..`.
- **Worktree isolation** — the patch is applied in a disposable git worktree;
  the investigated repository is never modified.
- **Redaction** — secrets, private keys, emails, IPs, and home paths are removed
  before text reaches a model.
- **Human gate** — the patch is not applied until approval, unless approval is
  explicitly disabled for a demo.
- **Budgets** — repair attempts, tool steps, debate rounds, specialist calls,
  experiments, and forged tools are bounded.

The unsafe-action tests live in `tests/test_policy.py` and
`tests/test_redaction.py`.

## Tests and checks

```powershell
venv\Scripts\python.exe -m pytest tests -q
venv\Scripts\python.exe -m pytest tests -m slow -q
venv\Scripts\python.exe -m ruff check app scripts tests conftest.py
venv\Scripts\python.exe -m mypy
```

The suite covers reducers, ledger arithmetic, path/command/patch policy,
redaction, the verifier matrix, the HTTP approval flow, diagram conformance
against the compiled graphs, the branches the demo does not take, and an
end-to-end parity test that runs the same incident with fixture tools and live
tools and asserts that only provenance and the verdict differ.

The `slow` marker covers the two end-to-end runs. Everything else is fast.

## Layout

```text
app/
  api/            FastAPI surface, run manager, server-rendered console
  config/         settings and the single mode-resolution function
  evidence/       artifact store and weighted evidence ledger
  graph/          state schema, runtime context, main graph builder
  models/         ports, schemas, live and fixture SIE/LLM implementations
  nodes/          intake through report, plus the debate subgraph
  tools/          policy, registry, git/GPU/training tools
  verification/   deterministic gates and verdict matrix
fixtures/
  repo_src/       the two-commit demo repository's tracked sources
  repo/           the built demo repository (generated, with git history)
  incidents/      demo incident payload
  runs/           recorded tool measurements
  sie/, llm/      recorded SIE responses and model turns
scripts/
  bootstrap_demo.py       rebuild the demo repository history
  make_demo_fixtures.py   regenerate recordings and measured metrics
  run_demo.py             end-to-end CLI runner
docs/
  PLAN.md                 architecture and build plan
  reference/              source blueprints
```

## Known limitations

- **Toolforge is a deliberate placeholder.** The debate can select `FORGE_TOOL`,
  and the node records an explicit refusal instead of pretending a tool was
  built. The sandboxed code-generation pipeline from the plan is not implemented.
- **No live fixture capture.** Fixtures are curated and measured, not recorded
  from a live SIE/frontier account.
- **In-process run manager.** Completed runs persist as artifacts; active runs
  do not survive a restart.
- **CPU-only live tools.** `nvidia-smi` is optional; when absent, GPU evidence is
  marked unavailable rather than synthesised.
- **`create_react_agent` is deprecated upstream.** LangGraph 1.2.25 still ships
  it; migrating to `langchain.agents.create_agent` requires the `langchain`
  package and is deferred.
