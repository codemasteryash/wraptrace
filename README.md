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
`QUALIFIED_CONSENSUS`, 26 evidence items, and four passing gates whose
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
| `GET` | `/api/runs/{id}/report` | Final JSON report from artifacts |
| `GET` | `/api/runs/{id}/report.md` | Evidence-linked Markdown report |
| `GET` | `/api/runs/{id}/artifacts/{path}` | File under the run's artifact directory |
| `GET` | `/api/runs/{id}/events` | SSE timeline |
| `POST` | `/api/runs/{id}/approval` | Approve or reject the patch |

Run sessions are in-process. A finished run's report is also written to
`artifacts/<run_id>/report.json` and `artifacts/<run_id>/report.md`; an
interrupted run cannot be resumed after a process restart.

## How a run works

```text
intake → preprocess/redact → SIE extract → SIE classify → route
      → history, reproduction, GPU, training, source, log diagnostics (fan-out)
      → debate subgraph
            round 1: three specialists with their own read-only tools
            round 2: cross-agent critique, then each specialist answers the
                     critiques aimed at its own hypotheses
            consensus: support floor, contradiction check, dissent preserved
            optional: one discriminating experiment (config override)
            optional: Toolforge builds, sandboxes, registers, and runs one
                      whitelisted numeric tool when a calculation is missing
      → recommend → patch author → approval gate
      → apply in an isolated git worktree → four verification gates → report
```

The log diagnostic fetches the current run's log directory, segments bursts,
collapses repeated templates, marks novel versus recurring groups, extracts
per-group facts with SIE (with a deterministic local fallback), and compares the
templates against a persistent historical incident index. The branch is additive:
the original five diagnostics and the debate structure are unchanged. See
[`docs/LOG_INTELLIGENCE.md`](docs/LOG_INTELLIGENCE.md) for the contracts.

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
not take (`human_review`, `retry_prepare`, `toolforge`, and `decide_next`).
Toolforge is a real seven-stage subgraph: proposal, validation, source
generation, sandbox execution, registration, execution, and evidence.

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

The patched tree is measured with one warm-up run followed by
`performance_repeats` trials (default 3). Throughput is the median of the trials;
the gate reports the observed spread and widens the noise band to at least that
spread, capped at 25%, so a win smaller than the run-to-run variation cannot be
declared. Peak VRAM is compared against the baseline when the workload reports
it. Fixture mode replays one recorded metric set the same number of times and is
still blocked from producing `PASS`.

The verdict matrix is deterministic:

- any failed mandatory gate → `REJECT`;
- all mandatory gates pass but any consumed fixture evidence → `INCONCLUSIVE`;
- all mandatory gates pass on live evidence → `PASS`.

The verifier is the only component allowed to return `PASS`.

### Repair routing

A rejection is not a generic retry. `app/verification/verifier.py` classifies it,
and `app/nodes/verify.py` retries only categories another patch can plausibly
fix:

| Category | Retryable | Meaning |
|---|---|---|
| `BUILD_FAILURE` | yes | the patched tree did not run |
| `CORRECTNESS_FAILURE` | yes | outputs changed beyond tolerance |
| `QUALITY_REGRESSION` | yes | validation quality dropped |
| `PERFORMANCE_REGRESSION` | yes | throughput still below baseline |
| `INCONCLUSIVE` | no | fixture evidence cannot prove a live claim |
| `FIXTURE_BLOCKED` | no | a mandatory gate consumed recorded evidence |
| `UNKNOWN` | no | no actionable gate failure |

The retry context carries the category, the failed gate rows, the failure
evidence IDs, the previous patch, and a category-specific repair instruction.
The repair budget is bounded by `MAX_REPAIR_ATTEMPTS`.

Before `git apply` runs, the patch is checked against `PatchPolicy` (existing
files only; no create, delete, or rename). A failing `git apply --check` gets one
deterministic `--recount` repair, which recomputes hunk counts from the diff body.
If that also fails, the patch is rejected and the attempts are recorded as
evidence. A patch is never guessed into place.

### Toolforge: build, sandbox, register, execute

Toolforge runs only when consensus selects `FORGE_TOOL` and supplies a
`requested_tool`. The model does **not** author Python. It authors a typed
numeric expression in a fixed DSL (`input`, `const`, `add`, `sub`, `mul`,
`div`), and the builder compiles that expression into a fixed Python template. The restriction is deliberate: validation stays decidable instead of
depending on an AST allowlist trying to outguess generated code.

The subgraph is seven real stages:

```text
tool_proposal → tool_builder → tool_validator → tool_sandbox
              → tool_register → tool_execute → tool_evidence
```

- **Validation** checks the name, input/output schemas, declared inputs,
  expression depth and node count, and every input binding. Bindings are dotted
  selectors inside `reproduction_result`, `incident_metadata`,
  `specialist_decision`, or `verification_result` — never environment variables,
  files, or network access.
- **Generation** writes a real module and scans its source with an AST policy
  before anything runs.
- **Sandbox** runs the module in a separate process with `python -I -S`, a clean
  environment, a dedicated working directory, a wall-clock timeout, and a
  JSON `{"value": number}` stdout contract. It runs a synthetic case and the
  actual bound inputs.
- **Registration** adds the tool to the per-run registry for the requesting
  agent only, with its source hash and artifact path.
- **Execution** records the returned value as evidence. A computation has weight
  1: it is reproducible, but it is not a measurement of the system.
- A rejected proposal is recorded as untrusted evidence with weight 0, and no
  tool is registered.

`tests/test_toolforge.py` executes the compiled subgraph, including the accepted
path, a forbidden binding, a runtime division by zero caught by the sandbox, and
source-scanner rejection.

### MCP tool access

An external MCP server can be attached to a run. It is a real subprocess
speaking MCP over stdio, not an in-process function wearing an MCP label.

```powershell
$env:WARPTRACE_MCP_SERVER = "app.mcp.server"
$env:WARPTRACE_MCP_AGENTS = "code_specialist"
$env:WARPTRACE_MCP_TOOLS  = "read_repository_file,list_repository_files,repository_summary"
```

At run setup the runtime launches `python -m <module> --repo-root <repo>`, lists
the server's tools over MCP, filters them through the allowlist, and registers
only those for the configured agents. Every call consumes the `mcp_calls`
budget and is timed. A configured server that cannot start is a hard error; the
run never silently degrades to no tools.

`app/mcp/server.py` is a real read-only server for the investigated repository.
It enforces the same `PathPolicy` as the in-process tools, so a path escape is
refused on the server side. `tests/test_mcp.py` launches it as a subprocess,
discovers its tools, calls them, and checks the allowlist and path policy.

### Observability and reproducibility

Each run writes three separate artifacts under `artifacts/<run_id>/`:

- `manifest.json` — mode resolution, Python/platform, non-secret configuration
  fingerprint, incident text hash, base/target revisions, and the full executed
  graph node list, including subgraph paths. Credentials are excluded by
  construction: the manifest is built from an allowlist, not by dumping settings.
- `events.jsonl` — append-only events with `ts`, `run_id`, `node`, `message`, and
  optional structured fields, written while the run is executing.
- `metrics.json` — counters and observations with labels kept in the key
  (`llm_calls{role=gpu_specialist,turn=critique}`), plus the budget snapshot.

`report.json` embeds the metrics and the ledger, so the evidence and the cost of
producing it travel together.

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
- **Toolforge** — fixed expression grammar, schema/input validation, AST scan,
  separate-process sandbox, and a per-run registration for one agent.
- **MCP** — tool allowlist, configured agents only, per-call budget, server-side
  path policy, and a hard failure when a configured server is unreachable.
- **Budgets** — repair attempts, tool steps, debate rounds, specialist calls,
  experiments, MCP calls, generated-tool calls, and forged tools are bounded.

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
redaction, log normalisation/segmentation/grouping, historical retrieval and
novelty, patch recount repair, repeated-trial performance statistics, the
verifier matrix and failure categories, the HTTP approval flow, diagram
conformance against the compiled graphs, the branches the demo does not take,
critique/response grounding, the Toolforge subgraph, the real MCP client and
server, manifest/metrics/event-log artifacts, and an end-to-end parity test that
runs the same incident with fixture tools and live tools and asserts that only
provenance and the verdict differ.

The `slow` marker covers the two end-to-end runs. Everything else is fast.

## Layout

```text
app/
  api/            FastAPI surface, run manager, server-rendered console
  config/         settings and the single mode-resolution function
  evidence/       artifact store and weighted evidence ledger
  graph/          state schema, runtime context, main graph builder
  logs/           bounded log fetch, bursts, templates, historical index
  mcp/            real stdio client and read-only repository server
  models/         ports, schemas, live and fixture SIE/LLM implementations
  nodes/          intake through report, log intelligence, debate subgraph
  reporting/      evidence-linked Markdown report renderer
  toolforge/      expression schema, compiler, sandbox, and build subgraph
  tools/          policy, registry, git/GPU/training tools
  verification/   deterministic gates, failure categories, verdict matrix
  observability.py  manifest, labelled metrics, JSONL event log
fixtures/
  repo_src/       the two-commit demo repository's tracked sources
  repo/           the built demo repository (generated, with git history)
  incidents/      demo incident payload
  logs/           current-run multi-file log corpus for WT-001
  history/        historical incident corpus and per-run log directories
  runs/           recorded tool measurements
  sie/, llm/      recorded SIE responses and model turns
scripts/
  bootstrap_demo.py       rebuild the demo repository history
  make_demo_fixtures.py   regenerate recordings and measured metrics
  run_demo.py             end-to-end CLI runner
  draw_graph.py           checked topology in, PNG out
docs/
  PLAN.md                 architecture and build plan
  LOG_INTELLIGENCE.md     log/history contracts and upgrade record
  reference/              source blueprints
```

## Known limitations

- **Toolforge computes, it does not read or execute.** The forge supports one
  pure numeric expression tool over already-recorded state. Repository reads,
  shell execution, and file writes remain in-process tools under policy.
- **The bundled MCP server is read-only.** It exposes repository reads over
  stdio. It intentionally has no write path and no credential. Log intelligence
  is fetched by the run itself, not through MCP.
- **Log input is a bounded local directory.** The fetcher reads `.log`, `.txt`,
  `.out`, `.err`, and `.jsonl` under approved roots with byte/file caps. There is
  no object-store, syslog, or streaming ingestion path.
- **The historical index is SQLite, not a vector database.** It is sized for a
  demo corpus and uses exact embedding scans plus deterministic structural and
  metric scoring; it is not an approximate-nearest-neighbour service.
- **Fixture log extraction falls back locally.** SIE extraction is attempted
  first; a fixture miss produces a deterministic local classification stamped
  `local`, never a fabricated model response.
- **No live fixture capture.** Fixtures are curated and measured, not recorded
  from a live SIE/frontier account.
- **In-process run manager.** Completed runs persist as artifacts; active runs
  do not survive a restart.
- **CPU-only live tools.** `nvidia-smi` is optional; when absent, GPU evidence is
  marked unavailable rather than synthesised.
- **`create_react_agent` is deprecated upstream.** LangGraph 1.2.25 still ships
  it; migrating to `langchain.agents.create_agent` requires the `langchain`
  package and is deferred.
