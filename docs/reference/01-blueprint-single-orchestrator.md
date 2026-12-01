# WarpTrace — Blueprint v1 (Single Orchestrator)

> **Stored reference document.** This is the first of two pasted architecture texts, kept verbatim
> in substance for reference. Two normalizations were applied by the archivist:
> 1. The original paste contained two exported Mermaid diagrams whose raw text was a large block of
>    ChatGPT-injected CSS. Those blocks are replaced with a readable `text` flow that preserves every
>    node label and edge label from the diagram.
> 2. Several fenced code blocks had lost their line breaks in the paste. Line breaks are restored
>    where unambiguous. No code was otherwise altered.
>
> This document describes a **single parent orchestrator** design. It is superseded on the
> investigation stage by `02-blueprint-multi-orchestrator.md`, but remains authoritative for
> SIE integration, the state schema, verification, API, and team division.

---

# **WarpTrace: Complete agentic pipeline implementation blueprint**

**Architecture decision:** Build one LangGraph `StateGraph`, with a shared hybrid state, one parent investigation orchestrator, one specialist decision model, a constrained repair stage, and an independent verifier.

The most important architectural correction is about SIE:

- **SIE Python SDK** should be the primary runtime interface for invoking SIE models from WarpTrace's graph nodes.
- **SIE MCP Server** can expose SIE capabilities as discoverable tools to an agent.
- **WarpTrace's own MCP Server** should expose GPU profiling, training diagnostics, Git inspection and verification tools.
- **LangGraph** controls the entire workflow and owns state transitions.

Do not force every operation through MCP. Use direct Python calls for deterministic internal functions and MCP where tool discovery, interoperability and independent access are valuable.

# **Part I — Final architecture decisions**

## **1. Technology choices**

| Layer                       | Recommended technology                               | Owner                  |
| --------------------------- | ---------------------------------------------------- | ---------------------- |
| Orchestration               | LangGraph `StateGraph`                               | Yash Bansal            |
| Parent reasoning            | Frontier LLM via LangChain model integration         | Yash Bansal            |
| Specialist model            | Fine-tuned GLiClass decision model, after evaluation | Riishabh + Yash Bansal |
| Initial classification      | GLiNER2.5-Decide through SIE                         | Yash Bansal            |
| Structured extraction       | gliner2-large-v1 through SIE                         | Riishabh               |
| Embeddings                  | Qwen3-Embedding-4B through SIE                       | Riishabh               |
| Reranking                   | Qwen3-Reranker-4B through SIE                        | Riishabh               |
| MCP client                  | `langchain-mcp-adapters`                             | Yash Bansal            |
| SIE MCP                     | `sie-mcp`                                            | Yash Bansal            |
| GPU MCP                     | Custom FastMCP server                                | Aarav                  |
| Training diagnostics        | PyTorch Profiler, PyTorch hooks, pynvml              | Aarav + Riishabh       |
| Existing-file modifications | Git worktree, GitPython                              | Yash Bansal            |
| Verifier                    | Python, PyTest, benchmark harness                    | Aarav + Riishabh       |
| Backend                     | FastAPI                                              | Yash Gupta             |
| Frontend                    | React, TypeScript                                    | Yash Gupta             |
| Persistence                 | SQLite                                               | Yash Gupta             |

These choices follow LangGraph's stateful graph model and the SIE Cookbook's workflow-first approach.

## **2. The architecture I want you to build**

```
FastAPI / React
Incident submission · run status · evidence display

LangGraph — Parent Orchestrator
One StateGraph · conditional routing · retries · checkpoints

Hybrid Shared State
Facts + SIE results + specialist decision + agent plan + verification

SIE inference
Extract · Decide · Encode · Score · Redact

Specialist model
Fine-tuned incident classification and routing

WarpTrace MCP
GPU · Git · profiling · benchmark · tests

Historical memory
Previous incidents · verified fixes · configurations

Parent investigation and decision
Evidence synthesis · recommendations · minimal patch proposal

Human approval + isolated repair
Existing files only · Git worktree

Independent verifier
Correctness · training quality · performance · safety

PASS / REJECT / INCONCLUSIVE
```

# **Part II — LangGraph: exact objects and functions**

## **3. Which LangGraph APIs you should use**

These are the actual building blocks I recommend.

| LangGraph object/function          | How WarpTrace uses it                         |
| ---------------------------------- | --------------------------------------------- |
| `StateGraph`                       | Creates the main agent graph                  |
| `START`, `END`                     | Graph entry and termination                   |
| `add_node()`                       | Registers every node                          |
| `add_edge()`                       | Defines fixed execution sequence              |
| `add_conditional_edges()`          | Routes incidents and verification results     |
| `compile()`                        | Compiles the graph                            |
| `TypedDict`                        | Defines graph state                           |
| `Annotated` + reducers             | Safely accumulates events and evidence        |
| `Command`                          | Optional combined state update and routing    |
| `Send`                             | Optional parallel diagnostic tasks            |
| `interrupt()`                      | Human approval before sensitive modifications |
| `InMemorySaver`                    | Initial checkpoint testing                    |
| `SqliteSaver` / `AsyncSqliteSaver` | Persistent graph checkpoints                  |
| `ToolNode`                         | Executes LangChain-compatible tools           |
| `tools_condition`                  | Routes a tool-calling model to its tool node  |
| `RetryPolicy`                      | Retries selected transient node failures      |

`StateGraph` uses nodes that read the current state and return partial state updates. It is compiled before execution.

**One important choice:** I would not use `create_supervisor()` or `langgraph-supervisor` for the MVP. You have a specific workflow, so a custom `StateGraph` provides better control.

# **Part III — The entire state schema**

This is where your hybrid-state concept becomes concrete.

## **4. Four categories of state**

Don't mix every object into one giant conversation history.

Organize it into four state domains:

| Domain       | Contains                                                 | Who updates it?      |
| ------------ | -------------------------------------------------------- | -------------------- |
| Evidence     | Logs, benchmark data, source references, profiler output | Engineering tools    |
| Specialist   | Classification, extraction, routing, confidence          | SIE/fine-tuned model |
| Orchestrator | Hypotheses, plans, tool selection, recommendations       | Frontier LLM         |
| Verification | Correctness, quality and performance verdicts            | Deterministic Python |

I recommend keeping graph state separate from runtime configuration:

- `WarpTraceState`: mutable state for a particular incident.
- `RunContext`: immutable or externally supplied runtime dependencies such as clients, repository root and allowed environment.
- `WarpTraceInput`: input accepted at graph entry.
- `WarpTraceOutput`: safe public result returned to the API.

## **5. Project folder structure**

Create this structure before splitting implementation among the team.

```
warptrace/
│
├── app/
│   ├── main.py
│   ├── api/
│   │   ├── routes.py
│   │   └── schemas.py
│   │
│   ├── graph/
│   │   ├── state.py
│   │   ├── context.py
│   │   ├── builder.py
│   │   ├── routing.py
│   │   └── prompts.py
│   │
│   ├── nodes/
│   │   ├── intake.py
│   │   ├── preprocess.py
│   │   ├── classify.py
│   │   ├── retrieve.py
│   │   ├── reproduce.py
│   │   ├── diagnose.py
│   │   ├── recommend.py
│   │   ├── patch.py
│   │   ├── approval.py
│   │   ├── verify.py
│   │   └── report.py
│   │
│   ├── models/
│   │   ├── sie_client.py
│   │   ├── specialist.py
│   │   └── frontier.py
│   │
│   ├── tools/
│   │   ├── git_tools.py
│   │   ├── gpu_tools.py
│   │   ├── profiler_tools.py
│   │   ├── training_tools.py
│   │   ├── verification_tools.py
│   │   └── policy.py
│   │
│   ├── mcp/
│   │   ├── gpu_server.py
│   │   └── register.py
│   │
│   ├── memory/
│   │   ├── embeddings.py
│   │   ├── retrieval.py
│   │   └── store.py
│   │
│   └── verification/
│       ├── correctness.py
│       ├── quality.py
│       └── performance.py
│
├── experiments/
│   ├── incident_dataset/
│   └── cases/
│
├── artifacts/
├── tests/
├── .env.example
├── pyproject.toml
└── README.md
```

This layout is an implementation proposal. The first integration should be a single working vertical slice rather than creating every empty module at once.

# **Part IV — Node-by-node pipeline and state transitions**

## **6. Complete node inventory**

I recommend 18 logical nodes. Some are pure Python workflows, some call SIE, and only a few call the parent LLM.

| ID  | Node                   | Type                   | Responsibility                                    |
| --- | ---------------------- | ---------------------- | ------------------------------------------------- |
| N01 | `validate_input`       | Python                 | Validate existing repository and script           |
| N02 | `preprocess_logs`      | Python + SIE           | Normalize and redact logs                         |
| N03 | `extract_incident`     | SIE                    | Extract error and training fields                 |
| N04 | `classify_incident`    | Fine-tuned model / SIE | Classify incident                                 |
| N05 | `route_incident`       | Python                 | Decide supported investigation path               |
| N06 | `retrieve_history`     | SIE + Python           | Retrieve relevant previous incidents              |
| N07 | `reproduce_incident`   | Python tools           | Reproduce the issue                               |
| N08 | `gpu_diagnostics`      | Python / MCP           | GPU measurements                                  |
| N09 | `training_diagnostics` | Python                 | Loss, gradients, validation, memory               |
| N10 | `source_inspection`    | Python / MCP           | Inspect existing files and Git history            |
| N11 | `investigation_agent`  | Frontier LLM           | Generate hypotheses and investigation conclusions |
| N12 | `recommendation_node`  | Frontier LLM           | Recommend corrections/optimizations               |
| N13 | `patch_proposal`       | Frontier LLM           | Produce minimal diff for existing files           |
| N14 | `approval_gate`        | Human-in-the-loop      | Approve candidate application                     |
| N15 | `apply_patch`          | Python / Git           | Apply patch in isolated worktree                  |
| N16 | `independent_verifier` | Deterministic Python   | Test correctness, quality, speed, safety          |
| N17 | `retry_router`         | Python                 | Retry, reject, or stop                            |
| N18 | `final_report`         | SIE / Python           | Evidence-linked report                            |

The pipeline should not execute every node blindly.

For example, an incident that only needs recommendations must not enter the patching pipeline. An unsupported incident must go to human review.

## **7. State changes at every node**

This is the state ownership contract I recommend.

| Node                       | Reads                          | Writes                                                 |
| -------------------------- | ------------------------------ | ------------------------------------------------------ |
| N01 `validate_input`       | Input, repository path         | `input_validation`, `repo_metadata`                    |
| N02 `preprocess_logs`      | Raw logs                       | `sanitized_log_ref`, `redaction_summary`               |
| N03 `extract_incident`     | Sanitized logs, run metadata   | `extracted_fields`, `incident_metadata`                |
| N04 `classify_incident`    | Extracted fields, observations | `specialist_decision`                                  |
| N05 `route_incident`       | Specialist decision            | `routing_decision`                                     |
| N06 `retrieve_history`     | Incident summary               | `historical_matches`                                   |
| N07 `reproduce_incident`   | Script, command, environment   | `reproduction_result`                                  |
| N08 `gpu_diagnostics`      | Reproduced run                 | `gpu_observations`, `profiler_refs`                    |
| N09 `training_diagnostics` | Training run                   | `training_observations`, `quality_baseline`            |
| N10 `source_inspection`    | Git SHAs and existing files    | `code_context`, `suspect_commits`                      |
| N11 `investigation_agent`  | All evidence                   | `hypotheses`, `investigation_summary`, `evidence_gaps` |
| N12 `recommendation_node`  | Diagnosis                      | `recommendations`, `repair_decision`                   |
| N13 `patch_proposal`       | Repair decision, relevant code | `candidate_patch`, `patch_rationale`                   |
| N14 `approval_gate`        | Candidate diff                 | `approval_status`                                      |
| N15 `apply_patch`          | Approved candidate             | `worktree_id`, `applied_patch_ref`                     |
| N16 `independent_verifier` | Candidate, baseline            | `verification_result`                                  |
| N17 `retry_router`         | Verification and retry count   | `retry_decision`, `repair_attempt`                     |
| N18 `final_report`         | All previous evidence          | `final_report`, `run_status`                           |

Use separate fields for each output instead of letting every node rewrite the entire state.

## **8. Exact conditional routing**

The main graph should follow this flow:

```text
START
  -> Validate Input
        -> [Invalid] Input Error
        -> [Valid]   Preprocess Logs
  -> Extract Incident
  -> Specialist Classification
  -> Route Incident
        -> [Unsupported] Human Review
        -> [Supported]   Retrieve History
  -> Reproduce Incident
  -> GPU Diagnostics
  -> Training Diagnostics
  -> Existing Code Inspection
  -> Investigation Agent
  -> Recommendation Node
        -> [Patch not justified] Final Report
        -> [Patch justified]    Patch Proposal
  -> Human Approval
        -> [Rejected] Final Report
        -> [Approved] Apply Isolated Patch
  -> Independent Verifier
  -> Verification
        -> PASS                    -> Final Report
        -> REJECT, retry available -> (reinvestigate)
        -> REJECT, exhausted       -> Final Report
        -> INCONCLUSIVE            -> Final Report
  -> END
```

**An important refinement:** GPU diagnostics, training diagnostics and source inspection can run in parallel after reproduction. LangGraph supports joining multiple completed nodes with `add_edge(["gpu_diagnostics", "training_diagnostics", "source_inspection"], "investigation_agent")`.

# **Part V — Full shared-state implementation**

## **9. `app/graph/state.py`**

This is the central schema I would use. It supports the hybrid state model, node outputs, tool audit trail, repair attempts and final verification.

```python
from typing import Annotated, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

IncidentType = Literal[
    "THROUGHPUT_REGRESSION",
    "GPU_MEMORY_OOM",
    "TRAINING_INSTABILITY",
    "CONFIGURATION_ERROR",
    "UNKNOWN",
]

VerificationStatus = Literal[
    "PASS",
    "REJECT",
    "INCONCLUSIVE",
]

RepairDecision = Literal[
    "RECOMMEND_ONLY",
    "PROPOSE_PATCH",
    "NEEDS_HUMAN",
]

class EvidenceRef(TypedDict):
    evidence_id: str
    source: str
    artifact_path: str | None
    summary: str
    observed_at: str
    git_sha: str | None
    trusted: bool
```

### **Why this schema matters**

- `specialist_decision` holds the small model's structured output.
- `hypotheses` and `investigation_plan` belong to the parent orchestrator.
- `evidence_refs` preserve where the results came from.
- `verification_result` belongs to deterministic Python code.
- `candidate_patch` can only refer to existing files.
- `tool_events` make every operation auditable.

**Do not put complete profiler traces, model weights, tensors, whole Git repositories or huge log contents into the graph checkpoint.** Save them as artifacts and put their paths, hashes and concise summaries in state.

## **10. Runtime context: `app/graph/context.py`**

Clients and secrets should not live in mutable graph state.

```python
from dataclasses import dataclass
from typing import Any

@dataclass
class RunContext:
    repo_root: str
    artifact_root: str

    # Runtime clients; never write their credentials into state.
    sie_client: Any
    frontier_model: Any

    # Callable registry for allowlisted tools.
    tools: dict[str, Any]

    # Runtime policy/configuration.
    allowed_paths: list[str]
    max_repair_attempts: int = 2
```

This is the correct place for injected clients and application dependencies. LangGraph supports a separate `context_schema` on `StateGraph`.

# **Part VI — SIE models and integration**

## **11. Exact model allocation**

This is the model configuration I would lock for the first implementation.

| Task                             | SIE model                  | Execution method                                   |
| -------------------------------- | -------------------------- | -------------------------------------------------- |
| Incident classification          | `fastino/GLiNER2.5-Decide` | `SIEClient.extract()`                              |
| Error-field extraction           | `gliner2-large-v1`         | `SIEClient.extract()`                              |
| Sensitive-log redaction          | `pii-redact`               | SIE MCP `redact_pii` or corresponding SIE workflow |
| Incident embeddings              | `Qwen3-Embedding-4B`       | `SIEClient.encode()`                               |
| Historical context ranking       | `Qwen3-Reranker-4B`        | `SIEClient.score()`                                |
| Fine-tuned decision model        | `GLiClass edge v3.0`       | SIE Local/Cluster after fine-tuning                |
| Final report drafting (optional) | `Qwen3.8-27B-FP8`          | SIE generation                                     |

The SIE Cookbook lists these models and related recipes. Model identifiers must be checked against the deployment's available model catalog before use.

### **My preferred rollout**

Phase 1 — Build now

**GLiNER2.5-Decide + GLiNER2 + Qwen embeddings/reranking as needed**

Get the incident pipeline working with existing SIE models. Build a small labelled evaluation dataset.

Phase 2 — Fine-tuning

**GLiClass edge v3.0**

Train a specialist classifier using your own labelled GPU/training incidents. Evaluate it against the original model and keep it only if it improves the relevant classification and routing metrics.

A particularly important point: the SIE Cookbook's fine-tuning recipe trains GLiClass locally and serves the resulting model through SIE Local or Cluster. It does not imply that you can upload an arbitrary trained GLiClass model to Serverless.

## **12. SIE integration: SDK versus MCP**

I want you to understand the difference precisely.

**SIE Python SDK**

WarpTrace's application directly calls specific model IDs with typed inputs.

Best for:

- GLiNER2.5-Decide.
- Qwen embeddings.
- Qwen reranking.
- Structured extraction.

Primary runtime integration

**SIE MCP Server**

Makes documented SIE operations available as tools to an MCP-compatible agent.

Best for:

- PII redaction.
- Document/text extraction tools.
- Structured-output utilities.
- Agent-accessible inference operations.

Tool interoperability layer

This distinction is important because the documented SIE Serverless MCP server currently exposes a particular tool catalogue, not every possible direct SIE model operation. The documented tools include `answer_questions`, `extract_entities`, `redact_pii`, `generate_structured` and `extract_structured`. Don't assume that every custom model ID can be selected through every MCP tool.

### **A. Connect the SIE Python SDK**

Install:

```
uv add sie-sdk
```

Create `app/models/sie_client.py`:

```python
import os
from sie_sdk import SIEClient
from sie_sdk.types import Item

sie = SIEClient(
    base_url=os.getenv(
        "SIE_BASE_URL",
        "https://api.superlinked.com"
    ),
    api_key=os.environ["SIE_API_KEY"],
    timeout_s=60,
)

def classify_incident(text: str) -> dict:
    result = sie.extract(
        "fastino/GLiNER2.5-Decide",
        Item(text=text),
        output_schema={
            "incident_type": {
                "type": "choice",
                "instructions": (
                    "Classify the training engineering incident."
                ),
                "criteria": {
                    "throughput_regression": (
                        "Training throughput or step time regressed"
                    ),
                    "gpu_memory_oom": (
                        "GPU memory exhaustion or CUDA OOM"
                    ),
                    "training_instability": (
                        "Loss becomes NaN, infinite or unstable"
                    ),
                    # ... remaining criteria
                },
            },
        },
    )
```

The `encode`, `score` and `extract` methods and their input structures are documented by the SIE Python SDK.

Use one shared SIE client per application lifecycle. Add timeouts, error handling, model availability checks and request logging. Never put the API key in graph state or agent messages.

### **B. Start the official SIE MCP server**

There is an important deployment detail: **SIE Serverless does not currently provide a hosted MCP endpoint in its documented setup.** You run the open-source `sie-mcp` server locally; it forwards supported tool operations to SIE Serverless. The documented version is 0.11.1 and requires Python 3.12.

In a terminal:

```
export SIE_API_KEY="YOUR_SIE_API_KEY"
export SIE_BASE_URL="https://api.superlinked.com"

export SIE_MCP_CONNECTOR_SECRET="$(openssl rand -hex 32)"

export SIE_MCP_CONNECTOR_SECRETS="${SIE_MCP_CONNECTOR_SECRET}:warptrace"
```

Start it:

```
uvx --from "sie-mcp==0.11.1" \
    sie-mcp serve \
    --host 127.0.0.1 \
    --port 8088
```

Your SIE MCP endpoint becomes:

```
http://127.0.0.1:8088/mcp
```

Keep it bound to localhost for your development setup. The connector secret authenticates incoming requests.

### **C. Connect the SIE MCP tools to LangGraph**

Install:

```
uv add langchain-mcp-adapters
```

Create `app/mcp/sie_connector.py`:

```python
import os
from langchain_mcp_adapters.client import (
    MultiServerMCPClient
)

async def get_sie_tools():
    secret = os.environ[
        "SIE_MCP_CONNECTOR_SECRET"
    ]
    client = MultiServerMCPClient({
        "sie": {
            "transport": "http",
            "url": "http://127.0.0.1:8088/mcp",
            "headers": {
                "Authorization": f"Bearer {secret}"
            }
        }
    })
    tools = await client.get_tools()
    print("Available SIE MCP tools:")
    for tool in tools:
        print(tool.name)
    return tools
```

The adapter converts discovered MCP tools into LangChain-compatible tools that LangGraph nodes can use. It supports Streamable HTTP and custom request headers.

Don't assume the full catalogue is available until you actually run `get_tools()` and inspect its output.

## **13. Create WarpTrace's own MCP server**

This is the second MCP integration I strongly recommend.

SIE MCP provides inference capabilities. It does not replace the engineering tools that your product needs.

Your custom server should expose:

| Tool                            | Owner            |
| ------------------------------- | ---------------- |
| `wt.inspect_existing_script`    | Yash Bansal      |
| `wt.inspect_git_history`        | Yash Bansal      |
| `wt.get_git_diff`               | Yash Bansal      |
| `wt.run_training_benchmark`     | Aarav            |
| `wt.collect_gpu_telemetry`      | Aarav            |
| `wt.capture_profiler_trace`     | Aarav            |
| `wt.inspect_training_metrics`   | Riishabh         |
| `wt.run_correctness_check`      | Riishabh         |
| `wt.run_quality_check`          | Riishabh         |
| `wt.create_existing_file_patch` | Yash Bansal      |
| `wt.verify_candidate`           | Aarav + Riishabh |

### **Example custom MCP server**

Create `app/mcp/gpu_server.py`:

```python
@mcp.tool()
def inspect_existing_script(repo_id: str, relative_path: str) -> dict:
    """
    Inspect an existing script inside the approved repository.
    """
    # Call your validated repository inspector here.
    return {
        "status": "inspection_required",
        "repo_id": repo_id,
        "path": relative_path
    }

@mcp.tool()
def run_training_benchmark(
    run_id: str,
    workload_id: str
) -> dict:
    """
    Run an approved benchmark workload.
    """
    # Call Aarav's allowlisted benchmark runner.
    return {
        "run_id": run_id,
        "status": "queued"
    }

@mcp.tool()
def collect_gpu_telemetry(
    run_id: str
) -> dict:
    """
    Collect approved GPU metrics.
    """
    # Call Aarav's telemetry collector.
    return {
        "run_id": run_id,
        "metrics": {}
    }

@mcp.tool()
def inspect_training_metrics(
    run_id: str
) -> dict:
    """
    Inspect loss, gradients and validation records.
    """
    # Call Riishabh's metric-analysis module.
    return {
        "run_id": run_id,
        "metrics": {}
    }

@mcp.tool()
def verify_candidate(
    candidate_id: str,
    baseline_id: str
) -> dict:
    """
    Independently verify an existing-file change.
    """
    # Call the deterministic verifier.
    return {
        "candidate_id": candidate_id,
        "status": "INCONCLUSIVE"
    }

if __name__ == "__main__":
    mcp.run(transport="streamable-http")
```

This is a server skeleton, not the final implementation of the tool bodies. You need to connect each to the real Aarav/Riishabh/Yashu functions.

The official MCP Python SDK supports Streamable HTTP through `mcp.run(transport="streamable-http")`.

Start it:

```
python -m app.mcp.gpu_server
```

Configure the server on localhost and port 8001 using your installed MCP SDK's supported run settings. Then test its `/mcp` endpoint with an MCP client before connecting the graph.

### **D. Connect both MCP servers**

Your LangGraph application should discover both tool sets:

```python
import os
from langchain_mcp_adapters.client import (
    MultiServerMCPClient
)

async def load_warptrace_tools():
    sie = MultiServerMCPClient({
        "sie": {
            "transport": "http",
            "url": "http://127.0.0.1:8088/mcp",
            "headers": {
                "Authorization": (
                    "Bearer "
                    + os.environ[
                        "SIE_MCP_CONNECTOR_SECRET"
                    ]
                )
            }
        }
    })

    engineering = MultiServerMCPClient({
        "warptrace": {
            "transport": "http",
            "url": "http://127.0.0.1:8001/mcp"
        }
    })

    sie_tools = await sie.get_tools()
    engineering_tools = await engineering.get_tools()

    return {
        "sie": sie_tools,
        "engineering": engineering_tools,
    }
```

**Important:** Keep the tool sets separate initially. Give redaction tools to preprocessing, retrieval tools to the history workflow and GPU/patch tools to the relevant engineering stage. Do not automatically hand every available MCP tool to every agent.

# **Part VII — Building the LangGraph nodes**

## **14. Create the first node: input validation**

Create `app/nodes/intake.py`.

This node is particularly important because WarpTrace must only work on existing files.

It should verify:

- Repository exists.
- Target training script exists.
- Script resides inside the approved repository.
- Baseline and target Git references exist, when supplied.
- Training command is allowlisted.
- GPU environment is available.
- Input is not requesting generation of a new model/training script.

Example:

```python
from pathlib import Path

def validate_input(state: dict) -> dict:
    repo = Path(state["repo_root"]).resolve()
    if not repo.exists():
        return {
            "input_validation": {
                "valid": False,
                "reason": "Repository does not exist"
            },
            "run_status": "INVALID_INPUT"
        }

    scripts = state.get("existing_script_paths", [])
    if not scripts:
        return {
            "input_validation": {
                "valid": False,
                "reason": "No existing script was provided"
            },
            "run_status": "INVALID_INPUT"
        }

    resolved = []
    for item in scripts:
        path = (repo / item).resolve()
        if not path.is_relative_to(repo):
            raise ValueError(
                "Script path escapes repository"
            )
        # ... extension, symlink and existence checks
        resolved.append(str(path.relative_to(repo)))

    return {
        "input_validation": {"valid": True},
        "repo_metadata": {"repo_root": str(repo)},
    }
```

The path check is a starting point; additionally restrict extensions, symlinks, repository write access and command execution.

## **15. Node N02 — log preprocessing**

This node should:

1. Read the existing run logs from an artifact reference.
2. Normalize repeated log messages.
3. Remove secrets locally where possible.
4. Call SIE redaction when necessary.
5. Save a sanitized copy.
6. Preserve the original logs securely.

Output:

```json
{
  "sanitized_log_ref": "artifacts/run_001/logs_clean.txt",
  "redaction_summary": {
    "redacted": true,
    "items_redacted": 3
  }
}
```

This adapts the Cookbook recipe:

**Group every log line in Python, embed only what's new, and hand the odd cases to an agent.**

## **16. Node N03 — structured incident extraction**

Use:

`gliner2-large-v1`

Extract the following information from existing logs:

- Error message.
- Exception type.
- CUDA/PyTorch version.
- Affected file/function when identifiable.
- Batch size.
- Input shape.
- Learning rate.
- Training step.
- GPU memory information.

The extracted information is passed into the next node.

## **17. Node N04 — specialist classification**

Initially use:

`fastino/GLiNER2.5-Decide`

After you have evaluated your own fine-tuned classifier, route the same node to:

`GLiClass edge v3.0 (fine-tuned)`.

Both return a structured specialist decision. Keep the same output schema so the parent orchestrator doesn't need to know which model produced it.

## **18. Node N05 — routing**

This should be deterministic Python code, not another LLM.

Example routing logic:

```python
def route_incident(state):
    decision = state["specialist_decision"]

    if decision["needs_human"]:
        return "human_review"

    incident = decision["incident_type"]
    supported = {
        "THROUGHPUT_REGRESSION",
        "GPU_MEMORY_OOM",
        "TRAINING_INSTABILITY",
        "CONFIGURATION_ERROR",
    }
    if incident not in supported:
        return "unsupported"

    return "supported"
```

You should also check confidence against an evaluated threshold. Don't choose `0.7` arbitrarily and call it a reliable confidence cutoff; calibrate it against your labelled examples.

## **19. Node N06 — historical incident retrieval**

This is optional in the initial vertical slice, but valuable after the main benchmark works.

Use:

- Qwen3-Embedding-4B.
- Qwen3-Reranker-4B.
- SQLite for incident metadata.
- Qdrant for vector search, if the historical dataset becomes large enough.

The retrieval flow:

1. Convert the current incident into a text query.
2. Create its embedding through SIE.
3. Retrieve candidate historical incidents.
4. Rerank the candidates through SIE.
5. Return the top three to five relevant cases.
6. Keep the original incident and Git references attached.

Never treat a retrieved fix as automatically applicable.

## **20. Nodes N07–N10 — diagnostic collection**

These four parts should be mostly deterministic.

| Node                   | Implementation                                                            | Owner       |
| ---------------------- | ------------------------------------------------------------------------- | ----------- |
| `reproduce_incident`   | Run existing workload using recorded environment/configuration            | Aarav       |
| `gpu_diagnostics`      | CUDA Events, `nvidia-smi`, PyTorch Profiler, optional Nsight              | Aarav       |
| `training_diagnostics` | Loss, gradients, samples/sec, validation and memory observations          | Riishabh    |
| `source_inspection`    | Git status, history, diff, AST and existing YAML configuration inspection | Yash Bansal |

These diagnostics should run as parallel branches where safe.

Store large logs and profiler traces outside the graph, with evidence references in shared state.

## **21. Node N11 — parent investigation agent**

This is the main reasoning node.

It receives:

- Specialist classification.
- Extracted errors.
- Historical matches.
- GPU observations.
- Training observations.
- Existing source-code context.
- Previous investigation results.

It should output a structured object:

```json
{
  "root_cause_hypotheses": [
    {
      "cause": "DATALOADER_BOTTLENECK",
      "confidence": 0.82,
      "evidence_ids": [
        "GPU-OBS-001",
        "TRAIN-OBS-002"
      ],
      "next_experiment": "Compare num_workers configurations"
    }
  ],
  "missing_evidence": [],
  "investigation_status": "EVIDENCE_SUFFICIENT"
}
```

The numbers here are illustrative.

The parent should distinguish a measured fact from a hypothesis. For example, low GPU utilization may support a DataLoader hypothesis but does not prove it.

## **22. Node N12 — recommendation node**

This is where WarpTrace produces useful engineering advice even when no patch is justified.

Example:

```
Finding:
GPU utilization remains low during training.

Supporting evidence:
- Repeated GPU idle periods.
- High DataLoader wait time.
- Step-time variation.

Recommendation:
Inspect existing DataLoader settings.
Evaluate num_workers and pin_memory.

Patch decision:
Not yet justified.

Next step:
Run a controlled benchmark with the same dataset.
```

Recommendations should contain the evidence IDs, affected existing files, expected benefit and risks.

## **23. Nodes N13–N15 — bounded repair**

The frontier LLM proposes a minimal unified diff against existing files.

The patch validator must check:

1. Every modified path already exists.
2. No new model or training script is created.
3. No unrelated file is modified.
4. No unsafe command or dependency is introduced.
5. The patch applies cleanly to the expected base revision.
6. The candidate stays inside the isolated worktree.

Then use LangGraph's `interrupt()` for human approval.

## **24. Node N16 — independent verifier**

This must not be another LLM judging the patch.

Run the following gates:

| Gate                        | Responsible |
| --------------------------- | ----------- |
| Existing script builds/runs | Riishabh    |
| Numerical correctness       | Riishabh    |
| Loss and validation quality | Riishabh    |
| GPU performance             | Aarav       |
| Memory behaviour            | Aarav       |
| Patch boundary/safety       | Yash Bansal |

Example result:

```json
{
  "status": "PASS",
  "build_passed": true,
  "correctness_passed": true,
  "quality_passed": true,
  "performance_passed": true
}
```

Do not mark `PASS` unless all mandatory gates have genuinely passed.

## **25. Nodes N17–N18 — bounded retry and reporting**

My recommendation is a maximum of **two patch attempts** for the MVP.

- `PASS`: finish and generate the report.
- `REJECT`: return to investigation if another distinct repair is justified and the retry budget remains.
- `INCONCLUSIVE`: stop and provide recommendations and missing evidence.

Do not retry a patch simply to make the loop look autonomous.

# **Part VIII — Building the actual LangGraph**

## **26. The main graph builder**

Create `app/graph/builder.py`.

```python
import sqlite3
from langgraph.graph import (
    StateGraph,
    START,
    END,
)
from langgraph.checkpoint.sqlite import SqliteSaver

from app.graph.state import WarpTraceState
from app.graph.context import RunContext

from app.nodes.intake import validate_input
from app.nodes.preprocess import preprocess_logs
from app.nodes.extract import extract_incident
from app.nodes.classify import classify_incident
from app.nodes.route import route_incident
from app.nodes.retrieve import retrieve_history
from app.nodes.reproduce import reproduce_incident
from app.nodes.diagnostics import (
    gpu_diagnostics,
    training_diagnostics,
    source_inspection,
)
from app.nodes.investigate import investigation_agent
from app.nodes.recommend import recommendation_node
from app.nodes.patch import patch_proposal
from app.nodes.approval import approval_gate
from app.nodes.patch_apply import apply_patch
from app.nodes.verify import independent_verifier
from app.nodes.retry import retry_router
from app.nodes.report import final_report
```

This is the graph topology and control-flow skeleton. The imported nodes must implement the contracts from the earlier sections before it runs. In your implementation, pass `RunContext` when building/executing the graph, and retain the SQLite connection for the checkpointer's lifetime.

The official `StateGraph` API supports parallel fan-out and a join that waits for all source nodes.

## **27. How to invoke the graph**

```python
result = graph.invoke(
    {
        "run_id": "wt-001",
        "incident_text": (
            "Training throughput dropped after the latest change."
        ),
        "repo_root": "/workspace/model-project",
        "existing_script_paths": [
            "train.py",
            "configs/train.yaml"
        ],
        "base_sha": "GOOD_COMMIT_SHA",
        "target_sha": "CURRENT_COMMIT_SHA",
        "training_command": (
            "python train.py --config configs/train.yaml"
        ),
        "repair_attempt": 0,
        "max_repair_attempts": 2,
        "evidence_refs": [],
        "tool_events": [],
        "gpu_observations": [],
        "training_observations": []
    },
    config={
        "configurable": {
            "thread_id": "wt-001"
        }
    },
    context=runtime_context
)
```

A unique `thread_id` is essential when you use persistent checkpointing, so one incident does not mix its state with another.

## **28. Human approval with `interrupt()`**

Create an approval node like this:

```python
from langgraph.types import interrupt

def approval_gate(state):
    decision = interrupt({
        "type": "PATCH_APPROVAL",
        "message": (
            "Review the proposed change to existing files."
        ),
        "patch": state["candidate_patch"]["diff"],
        "changed_files": (
            state["candidate_patch"]["changed_existing_files"]
        ),
        "rationale": (
            state["candidate_patch"]["rationale"]
        )
    })

    return {
        "approval_status": (
            "APPROVED"
            if decision.get("approved")
            else "REJECTED"
        )
    }
```

When a human approves it, resume:

```python
from langgraph.types import Command

graph.invoke(
    Command(
        resume={
            "approved": True
        }
    ),
    config={
        "configurable": {
            "thread_id": "wt-001"
        }
    },
    context=runtime_context
)
```

LangGraph requires a checkpointer for interrupts. It resumes at the interrupted node, so don't put a file-writing or other irreversible side effect before the `interrupt()` call.

# **Part IX — The actual agent inside LangGraph**

## **29. How the parent orchestrator uses MCP tools**

Now we need to make this genuinely agentic.

I recommend using a small nested graph for the Investigation Agent. Its job is to reason, call selected read-only tools, inspect their outputs and decide whether additional evidence is needed.

This is where `ToolNode` and `tools_condition` become useful.

Use:

```python
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import SystemMessage
```

The conceptual structure is:

```text
Investigation Agent
       |
       v
  Frontier LLM
       |
       v
  tools_condition
       |
       +------ no tool call ------> END
       |
       v
  ToolNode
       |
       v
  Inspect returned evidence
       |
       v
  Frontier LLM again
```

However, add your own maximum tool-step condition. `tools_condition` by itself does not enforce an investigation budget.

### **Example bounded investigator graph**

```python
async def investigator_model(state):
    response = await model.ainvoke(
        state["messages"]
    )
    return {
        "messages": [response]
    }

def route_after_model(state):
    last_message = state["messages"][-1]

    if not getattr(last_message, "tool_calls", []):
        return "done"

    if state.get("tool_steps", 0) >= MAX_TOOL_STEPS:
        return "limit"

    return "tools"

def count_tool_step(state):
    return {
        "tool_steps": state.get("tool_steps", 0) + 1
    }

async def force_finalize(state):
    # No further tools are bound to this call.
    # The model must summarize existing evidence only.
    response = await llm.ainvoke(
        state["messages"] + [
            SystemMessage(
                content=(
                    "Stop investigating. Summarize only the "
                    "available evidence. State explicitly "
                    "what remains unverified."
                )
            )
        ]
    )
    return {
        "messages": [response],
        "investigation_complete": True
    }

graph = StateGraph(InvestigatorState)
graph.add_node("model", investigator_model)
graph.add_node("tools", tool_node)
graph.add_node("count_tool_step", count_tool_step)
graph.add_node("force_finalize", force_finalize)

graph.add_edge(START, "model")
graph.add_conditional_edges(
    "model",
    route_after_model,
    {
        "tools": "tools",
        "done": END,
        "limit": "force_finalize"
    }
)
graph.add_edge("tools", "count_tool_step")
graph.add_edge("count_tool_step", "model")
graph.add_edge("force_finalize", END)

return graph.compile()
```

This is your read-only investigative loop. The `ToolNode` executes the approved tools; `count_tool_step` enforces the budget. LangGraph's official MCP adapter examples show how to load MCP tools into `ToolNode` and connect them to a state graph.

**Do not expose these tools in this investigator:**

- `patch.apply`
- `git.push`
- `git.merge`
- `delete_artifact`
- `execute_arbitrary_command`

The investigator should only inspect and measure. Repair is a separate, constrained stage.

## **30. Parent orchestrator's system prompt**

Use a strict system prompt.

```
You are WarpTrace, an engineering investigation orchestrator.

Your job is to investigate problems in EXISTING ML training
scripts and recommend or perform minimal corrections.

STRICT CONSTRAINTS:
1. Never generate a new model from scratch.
2. Never create a new training script.
3. Only inspect files inside the supplied repository.
4. Do not treat model predictions as measured facts.
5. Every root-cause hypothesis must cite evidence IDs.
6. Do not claim a fix is successful without verifier results.
7. Do not execute destructive or unrestricted commands.
8. Do not edit shared or protected branches.
9. Request human approval before applying a candidate patch.
10. If evidence is insufficient, return INCONCLUSIVE.

INVESTIGATION PROCESS:
- Read the specialist model decision.
- Inspect current and historical run evidence.
- Select the most relevant diagnostic tools.
- Reproduce the reported problem.
- Compare relevant source and configuration changes.
- Form and rank root-cause hypotheses.
- Recommend the smallest justified correction.
- Propose a minimal patch only when evidence supports it.

OUTPUT:
Return structured hypotheses, evidence references,
missing evidence, recommended next action and a repair decision.

Never invent benchmark results, profiler metrics or
historical fixes.
```

## **31. How the specialist model influences the parent**

The specialist should not be a separate tool-calling agent.

Its position is between preprocessing and investigation.

For instance:

**Incident received**

Existing training run reports a 30% drop in samples/sec.

**Fine-tuned specialist**

Classification result

`THROUGHPUT_REGRESSION`

Routing: GPU diagnostics + training analysis + source inspection.

**Parent orchestrator**

Receives the classification but does not automatically trust it.

It checks the benchmark evidence, chooses the diagnostic path and may decide that additional measurements are needed.

This is precisely the hybrid model I would build.

# **Part X — Fine-tuning your own SIE specialist**

## **32. What model should you fine-tune?**

My first choice is:

Recommended specialist

# **GLiClass Edge v3.0**

**Task:** GPU/training incident classification and routing.

**Training data:** Labelled incident examples collected from the team's controlled experiments and real logs.

**Serving:** SIE Local or SIE Cluster using the Cookbook's fine-tuning recipe.

Don't fine-tune a general-purpose LLM to become the whole WarpTrace agent. That would require more data, training resources and evaluation than you need.

### **Dataset format**

Prepare rows like:

| Incident description                        | Expected class        |
| ------------------------------------------- | --------------------- |
| CUDA out of memory during forward pass      | GPU_MEMORY_OOM        |
| Samples/sec dropped after DataLoader change | THROUGHPUT_REGRESSION |
| Loss became NaN after several iterations    | TRAINING_INSTABILITY  |
| Incorrect precision flag in existing config | CONFIGURATION_ERROR   |
| Unknown failure with no supporting evidence | UNKNOWN               |

I would create additional labelled examples for routing:

- `GPU_DIAGNOSTICS`
- `TRAINING_DIAGNOSTICS`
- `SOURCE_INSPECTION`
- `HISTORICAL_SEARCH`
- `HUMAN_REVIEW`

Keep incident class and investigation routing as separate fields in your evaluation data. They are related, but not identical.

### **Fine-tuning workflow**

```text
Collect real and controlled incidents
  -> Manual labeling
  -> Clean and deduplicate
  -> Train / validation / test split
  -> Base GLiClass evaluation
  -> Fine-tune GLiClass Edge v3.0
  -> Evaluate on held-out incidents
  -> Better than base?
        -> Yes: Serve through SIE Local or Cluster -> Connect to specialist node
        -> No:  Keep base model
```

The SIE Cookbook gives you a starting recipe for fine-tuning GLiClass using 100 labelled rows. Treat that as a prototype dataset size, not a sufficient benchmark for production-quality classification.

### **What should you measure?**

Compare base GLiClass and fine-tuned GLiClass on the same held-out data.

| Metric            | Purpose                                        |
| ----------------- | ---------------------------------------------- |
| Accuracy          | Overall correctness                            |
| Macro F1          | Performance across imbalanced incident classes |
| Per-class recall  | Whether important failures are missed          |
| Routing accuracy  | Whether the correct diagnostic path is chosen  |
| Unknown detection | Whether unsupported inputs are handled safely  |
| Latency           | Whether the smaller model is worth using       |

Only switch from the base SIE classifier when the fine-tuned model demonstrably improves the important metrics.

# **Part XI — Implementing the parent model and hybrid decision contract**

## **33. Parent model selection**

The parent model needs to be good at:

- Tool calling.
- Planning an investigation.
- Comparing competing hypotheses.
- Understanding long diagnostic context.
- Producing structured output.
- Following strict file and execution restrictions.

My preferred choices:

| Model                                                 | Role                                            |
| ----------------------------------------------------- | ----------------------------------------------- |
| Claude Opus 5.5, as used by the supplied SIE Cookbook | Parent orchestrator                             |
| Qwen3.8-27B-FP8 through SIE                           | Alternative to evaluate for reasoning/reporting |
| Fine-tuned GLiClass Edge v3.0                         | Narrow incident specialist                      |

The Cookbook's agentic examples use Claude Opus 5.5 for the agent loop and SIE models for supporting inference. SIE's broader model catalogue also lists Qwen3.8-27B for agent-loop tasks. Test tool calling and deployment availability before making that substitution.

**I would start with the Cookbook's demonstrated split: external frontier model for reasoning, SIE for specialist inference.** Don't fine-tune the parent model for the MVP.

## **34. Define a strict specialist output schema**

Use Pydantic to validate the specialist result before inserting it into the graph.

Create `app/models/schemas.py`:

```python
from typing import Literal
from pydantic import BaseModel, Field

class SpecialistResult(BaseModel):
    incident_type: Literal[
        "THROUGHPUT_REGRESSION",
        "GPU_MEMORY_OOM",
        "TRAINING_INSTABILITY",
        "CONFIGURATION_ERROR",
        "UNKNOWN"
    ]
    severity: Literal[
        "LOW", "MEDIUM", "HIGH", "CRITICAL"
    ]
    confidence: float = Field(
        ge=0,
        le=1
    )
    routing: list[
        Literal[
            "GPU_DIAGNOSTICS",
            "TRAINING_DIAGNOSTICS",
            "SOURCE_INSPECTION",
            "HISTORICAL_SEARCH",
            "HUMAN_REVIEW"
        ]
    ]
    suspected_categories: list[str]
```

This makes your parent/specialist relationship explicit.

The specialist has a restricted output contract. The parent has a larger decision contract. Neither can alter the verifier's result.

## **35. Specialist node implementation**

Create `app/nodes/classify.py`.

```python
from app.models.schemas import SpecialistResult
from app.models.sie_client import classify_incident

def classify_incident_node(state):
    text = (
        state["incident_text"]
        + "\n"
        + str(state.get("extracted_fields", {}))
        + "\n"
        + str(state.get("training_observations", []))
    )

    raw = classify_incident(text)

    # Normalize the SIE result into your application schema.
    normalized = {
        "incident_type": raw["incident_type"]["choice"],
        "severity": "MEDIUM",
        "confidence": raw["incident_type"]["confidence"],
        "routing": [],
        "suspected_categories": [],
        "recommended_first_action": "COLLECT_EVIDENCE",
        "needs_human": (
            raw["needs_human"]["answer"] == "yes"
            if isinstance(raw["needs_human"], dict)
            else False
        )
    }

    parsed = SpecialistResult.model_validate(
        normalized
    )
```

This example illustrates the interface, not a guaranteed result shape for every SIE response. Inspect the actual response from your model, then implement an explicit model-specific adapter. In particular, use the actual score result for severity rather than setting it to a constant as in this initial skeleton.

# **Part XII — Verification and state control**

## **36. Do not treat the LLM as the verifier**

Your verifier must operate outside the LLM's authority.

I recommend four separate verification modules:

```
verification/
    build_check.py
    correctness_check.py
    quality_check.py
    performance_check.py
```

### **Build and execution**

Did the existing script execute without errors?

### **Correctness**

Are the outputs within the expected numerical tolerance?

### **Model quality**

Did the candidate change degrade validation quality?

### **Performance**

Did samples/sec, step time or memory usage improve beyond the agreed threshold?

Each of these should return machine-readable data.

## **37. Retry policy**

I would implement this exact policy:

| Condition                                      | Action             |
| ---------------------------------------------- | ------------------ |
| Candidate passes all mandatory gates           | PASS               |
| Candidate fails correctness                    | REJECT             |
| Candidate damages model quality                | REJECT             |
| Candidate creates a new performance regression | REJECT             |
| Benchmark results are too noisy                | INCONCLUSIVE       |
| Failure is fixable and attempts remain         | Reinvestigate      |
| Attempts exhausted                             | Stop and recommend |

Start with:

```python
MAX_REPAIR_ATTEMPTS = 2
MAX_INVESTIGATION_TOOL_STEPS = 8
```

Track these separately. Investigation tool calls and repair attempts are different budgets.

## **38. Evidence ledger**

I recommend creating a lightweight append-only evidence ledger.

Each item should have:

```json
{
  "evidence_id": "GPU-OBS-001",
  "run_id": "WT-001",
  "source": "pytorch_profiler",
  "git_sha": "abc123",
  "artifact_path": "artifacts/WT-001/profile.json",
  "summary": "GPU idle periods observed during data loading",
  "timestamp": "2026-12-01T18:20:00Z"
}
```

Use this evidence ledger for the whole pipeline:

- The specialist references evidence.
- The parent uses evidence.
- Recommendations reference evidence.
- Patch decisions reference evidence.
- Verification adds new evidence.
- The final report references all important evidence.

This is what makes WarpTrace auditable.

# **Part XIII — Development setup and integration**

## **39. Install the initial dependencies**

I would use `uv` to keep dependencies isolated and reproducible.

```
uv init warptrace
cd warptrace

uv add \
    langgraph \
    langchain \
    langchain-mcp-adapters \
    mcp \
    sie-sdk \
    pydantic \
    typing-extensions \
    python-dotenv \
    fastapi \
    uvicorn \
    gitpython \
    pytest \
    langgraph-checkpoint-sqlite \
    qdrant-client \
    nvidia-ml-py
```

For your frontier provider, add its corresponding LangChain integration, such as `langchain-anthropic` when using Anthropic.

Install PyTorch separately according to the selected GPU and CUDA-compatible environment. Do not blindly overwrite your existing working CUDA/PyTorch setup.

The SIE documentation supports the native Python SDK and framework integrations, while LangGraph provides the orchestration and checkpoint mechanisms.

## **40. Environment configuration**

Create `.env.example`:

```
# SIE
SIE_API_KEY=
SIE_BASE_URL=https://api.superlinked.com

# SIE MCP
SIE_MCP_URL=http://127.0.0.1:8088/mcp
SIE_MCP_CONNECTOR_SECRET=

# Parent LLM
ANTHROPIC_API_KEY=
FRONTIER_MODEL=

# WarpTrace
REPOSITORY_ROOT=
ARTIFACT_ROOT=./artifacts

# GPU
CUDA_VISIBLE_DEVICES=0

# Control
MAX_REPAIR_ATTEMPTS=2
MAX_INVESTIGATION_TOOL_STEPS=8
```

Do not commit `.env`.

## **41. Integration order**

I would not have everyone independently finish their whole module and integrate at the end.

Use this integration sequence:

## **Integration milestones**

1. **Milestone 1 — Shared contract**

   Yashu defines `WarpTraceState`, Pydantic schemas and node inputs/outputs.

   All four members agree on the JSON structures.

2. **Milestone 2 — GPU evidence**

   Aarav produces a real benchmark result and profiler artifact.

   Riishabh produces a training-metrics record.

3. **Milestone 3 — SIE inference**

   Yashu and Riishabh connect the classification and extraction workflows.

   Test one real log against the SIE API.

4. **Milestone 4 — First LangGraph execution**

   The graph receives an incident, classifies it and invokes diagnostic tools.

   It produces one evidence-backed diagnosis.

5. **Milestone 5 — Repair and verification**

   Existing-file diff is generated, approved, applied in isolation and verified.

6. **Milestone 6 — Product integration**

   Gupte streams the graph's node updates and displays evidence, recommendations and verdicts.

# **Part XIV — How the four members should build their respective modules**

## **42. Aarav — GPU MCP and diagnostics module**

**Build:** `gpu_tools.py`, `profiler_tools.py`, `benchmark_tools.py`.

Implement three core functions first:

```
run_training_benchmark(run_id, workload_id)
collect_gpu_telemetry(run_id)
capture_profiler_trace(run_id)
```

Expected outputs should be JSON-serializable.

For example:

```json
{
  "run_id": "WT-001",
  "gpu": "NVIDIA RTX 4060",
  "gpu_memory_used_mb": 6200,
  "gpu_utilization_percent": 72,
  "samples_per_second": 184.5,
  "median_step_time_ms": 54.2,
  "artifact_ref": "artifacts/WT-001/gpu.json"
}
```

Use actual measurements from the machine. The example is illustrative.

Your node functions:

- `reproduce_incident`
- `gpu_diagnostics`

Your acceptance criterion: another team member should be able to call your tools and receive reliable, structured GPU evidence without knowing the implementation details.

## **43. Riishabh — Training analysis and specialist-model module**

**Build:** `training_tools.py`, `training_observer.py`, `specialist_dataset.py`, `quality.py`.

Implement:

```
inspect_training_metrics(run_id)
detect_nan_inf(run_id)
inspect_validation_quality(run_id)
verify_numerical_correctness(candidate_id)
```

Riishabh also owns the labelled dataset used to evaluate and fine-tune the specialist model.

Your node functions:

- `training_diagnostics`
- `quality_verification`
- `specialist_model_evaluation`

Your acceptance criterion: the system should distinguish a faster training run from a genuinely better training configuration.

## **44. Yash Bansal — Agentic pipeline and SIE integration**

**You own the main graph.**

Your implementation order:

1. Create `WarpTraceState`.
2. Create runtime context and schemas.
3. Build `StateGraph`.
4. Integrate SIE Python SDK.
5. Start and connect SIE MCP.
6. Connect WarpTrace MCP.
7. Implement the specialist node.
8. Implement the parent investigation agent.
9. Implement recommendation and patch proposal.
10. Implement approval and retry routing.
11. Integrate deterministic verifier results.
12. Connect checkpointing and execution traces.

Your main deliverables:

- `builder.py`
- `state.py`
- `routing.py`
- `sie_client.py`
- `sie_connector.py`
- `investigator.py`
- `prompts.py`
- `approval.py`

Your acceptance criterion: one incident should travel through the graph from intake to an evidence-backed final decision, with no manual intervention except the defined approval points.

## **45. Yash Gupta — Backend, frontend and integration**

Your job is to expose LangGraph as a usable application.

Recommended API endpoints:

| Endpoint                       | Purpose                        |
| ------------------------------ | ------------------------------ |
| `POST /api/incidents`          | Submit incident                |
| `POST /api/runs/{id}/start`    | Start workflow                 |
| `GET /api/runs/{id}`           | Get current run state          |
| `GET /api/runs/{id}/events`    | Stream execution updates       |
| `GET /api/runs/{id}/evidence`  | Retrieve evidence references   |
| `GET /api/runs/{id}/report`    | Get final report               |
| `POST /api/runs/{id}/approval` | Resume an interrupted approval |

Use LangGraph's streaming methods to send updates to the UI, such as `graph.astream(..., stream_mode="updates")`.

The dashboard should display:

- Current node and run status.
- Specialist classification.
- Parent investigation plan.
- GPU and training diagnostics.
- Historical matches.
- Recommendations.
- Proposed existing-file diff.
- Verification verdict.

Yash Gupta should not need to understand or implement the internal logic of GPU profiling or SIE classification. He consumes their documented interfaces.

# **Part XV — Observability, testing and development tools**

## **46. Additional tools worth using**

You already have LangGraph, SIE and MCP. These are the additional tools I would consider.

| Tool             | Recommendation                    | Purpose                                              |
| ---------------- | --------------------------------- | ---------------------------------------------------- |
| LangSmith        | Strongly recommended if available | Visualize graph execution, node traces and LLM calls |
| LangGraph Studio | Optional                          | Inspect graph state and debug node transitions       |
| PyTest           | Required                          | Test individual nodes and verifier                   |
| Pydantic         | Required                          | Validate state contracts and model output            |
| Qdrant           | Optional                          | Historical incident vector search                    |
| GitPython        | Required                          | Git history and isolated worktree operations         |
| TensorBoard      | Optional                          | Training metrics visualization                       |
| SQLite           | Required for MVP                  | Persist incidents, evidence metadata and reports     |

LangGraph's checkpointer and LangSmith's tracing solve different problems: the former preserves execution state; the latter helps inspect execution.

### **One additional MCP server?**

I would start with exactly two:

1. **SIE MCP:** inference-related tools.
2. **WarpTrace MCP:** domain-specific GPU, Git, benchmark and verification tools.

A GitHub MCP server is optional if you later need remote issues, PRs and CI information. For a local repository and local GPU, your own restricted Git tools are sufficient.

Do not install a generic filesystem MCP server with unrestricted write access. Your application already knows which repository and existing files it is allowed to inspect.

## **47. Testing your graph**

Create separate tests for every level.

| Test level       | What to test                                                      |
| ---------------- | ----------------------------------------------------------------- |
| SIE tests        | Model responses, schema validation, timeout and unavailable model |
| Specialist tests | Classification and routing accuracy                               |
| Node tests       | Individual node inputs/outputs                                    |
| MCP tests        | Tool discovery, argument validation and execution                 |
| Graph tests      | Conditional routing, stopping, retries and checkpointing          |
| Verifier tests   | PASS, REJECT and INCONCLUSIVE decisions                           |
| End-to-end tests | Existing script incident through final report                     |

Use fake SIE and GPU clients in graph unit tests. Do not make every CI test consume Serverless credits or require the physical GPU.

## **48. Things that should never be left to the LLM**

| Decision                                    | Who controls it?                            |
| ------------------------------------------- | ------------------------------------------- |
| Is a script inside the approved repository? | Python                                      |
| Is a file new or existing?                  | Git and filesystem validator                |
| Is a command allowed?                       | Python policy                               |
| Is an incident reproducible?                | Benchmark workflow                          |
| Did numerical correctness pass?             | Test harness                                |
| Did model quality remain acceptable?        | Validation harness                          |
| Did performance actually improve?           | Benchmark verifier                          |
| Should a shared file/branch be modified?    | Human approval                              |
| Which experiment is most useful next?       | Parent orchestrator, informed by specialist |
| Which incident category is likely?          | Specialist model, validated by Python       |

This boundary is essential to make WarpTrace a trustworthy engineering system.

# **Part XVI — Exact implementation order**

## **49. What you should build first, starting tomorrow**

Given the December 7 deadline, don't start coding all 18 nodes simultaneously.

Build in this order:

## **Development roadmap**

1. **Day 1 — Foundation**

   Critical
   - Create the repository structure.
   - Install LangGraph and dependencies.
   - Define `WarpTraceState`.
   - Establish the Pydantic contracts.
   - Validate one existing training script.
   - Start SIE MCP and verify its tools.

2. **Day 2 — SIE and hybrid specialist**
   - Integrate GLiNER2.5-Decide.
   - Integrate structured error extraction.
   - Implement redaction.
   - Create the specialist output adapter.
   - Prepare the initial incident dataset.

3. **Day 3 — Investigation pipeline**
   - Build GPU benchmark tools.
   - Build training observation tools.
   - Integrate Git inspection and profiler.
   - Connect WarpTrace MCP.
   - Implement the parent investigation graph.

4. **Day 4 — Hybrid reasoning and memory**
   - Integrate the fine-tuned specialist if evaluation is ready.
   - Add embedding and reranking if useful.
   - Implement evidence synthesis.
   - Implement recommendations.

5. **Day 5 — Repair and verification**
   - Add existing-file diff generation.
   - Create isolated worktree.
   - Add human approval.
   - Build deterministic verifier.
   - Add bounded retry logic.

6. **Day 6 — End-to-end integration**
   - Integrate FastAPI and React.
   - Run three real incident cases.
   - Capture traces and results.
   - Test unsafe-action blocking.

7. **December 7 — Submission**
   - Freeze implementation.
   - Verify demo and README.
   - Submit evidence and architecture.

## **50. The final decisions I want you to lock**

There are five architectural decisions I would not change during the first implementation.

| Decision             | Final choice                                                           |
| -------------------- | ---------------------------------------------------------------------- |
| Main agent framework | LangGraph                                                              |
| Shared state         | TypedDict + Pydantic + evidence/artifact references                    |
| Parent orchestrator  | One frontier LLM with restricted tool access                           |
| Specialist           | GLiNER2.5-Decide first, fine-tuned GLiClass Edge v3.0 after evaluation |
| Tool architecture    | SIE MCP + custom WarpTrace MCP + direct Python/SIE SDK calls           |

And one further decision:

**Do not build three parent orchestrators or a swarm of five agents. Build one parent orchestrator with specialized SIE and fine-tuned model calls inside the graph.**

The parent should own the investigation trajectory. The specialist should give it structured decisions. The engineering tools should produce evidence. The verifier should control the final outcome.

# **Part XVII — Official implementation references**

These are the documentation pages I would give your team as the common technical reference.

| Technology               | Official resource                                                                                                                         |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------- |
| LangGraph StateGraph     | [StateGraph API](https://reference.langchain.com/python/langgraph/graph/state/StateGraph)                                                 |
| LangGraph routing        | [Conditional edges](https://reference.langchain.com/python/langgraph/graph/state/StateGraph/add_conditional_edges)                        |
| LangGraph persistence    | [SQLite checkpointer](https://reference.langchain.com/python/langgraph/checkpoint/sqlite/SqliteSaver)                                     |
| LangGraph human approval | [interrupt API](https://reference.langchain.com/python/langgraph/types/interrupt)                                                         |
| MCP adapters             | [LangGraph MCP integration](https://reference.langchain.com/python/langchain-mcp-adapters)                                                |
| SIE Cookbook             | [Official recipes](https://github.com/superlinked/cookbook)                                                                               |
| SIE MCP setup            | [SIE MCP Server documentation](https://superlinked.com/docs/cloud/mcp)                                                                    |
| SIE Python SDK           | [SDK reference](https://superlinked.com/docs/reference/sdk)                                                                               |
| SIE model catalogue      | [Model catalogue](https://superlinked.com/models)                                                                                         |

## **My final architectural opinion**

I want you to think about WarpTrace in three layers:

Layer 1

**Specialized intelligence**

Fine-tuned GLiClass + SIE models. They understand incoming incidents, extract information, classify and suggest relevant investigation directions.

Layer 2

**Agentic reasoning and orchestration**

LangGraph + parent frontier LLM + hybrid state + MCP tools. This is the intelligence that plans and carries out adaptive investigations.

Layer 3

**Deterministic engineering and proof**

PyTorch execution + GPU profiler + Git + controlled patching + independent verification.

The differentiator is the connection between these three layers.

A small specialist model reduces repetitive reasoning work. The parent agent adapts its investigation to the evidence. The engineering tools provide actual results, and the independent verifier determines whether the proposed repair works.

**One final practical instruction:** before building the fine-tuned model, first complete one end-to-end LangGraph run using `GLiNER2.5-Decide`, a parent frontier LLM, one real GPU diagnostic tool and a deterministic verifier. Then replace the specialist classifier with your fine-tuned GLiClass model and measure whether it improves the pipeline. That way, fine-tuning becomes a demonstrated engineering improvement rather than a risky dependency.

This is the architecture I would commit to for WarpTrace.
