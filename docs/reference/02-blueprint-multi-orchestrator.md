# WarpTrace — Blueprint v2 (Multi-Orchestrator Deliberation)

> **Stored reference document.** This is the second of two pasted architecture texts, kept verbatim in
> substance for reference. It is a **revision**, not a replacement: it changes the investigation stage of
> `01-blueprint-single-orchestrator.md` and leaves SIE integration, verification, backend, frontend and
> team division intact.
>
> Archivist normalizations (same as document 01):
> 1. Exported Mermaid diagrams whose raw text was ChatGPT-injected CSS are replaced with readable
>    `text` flows that preserve every node and edge label.
> 2. Fenced code blocks that lost line breaks in the paste have line breaks restored where
>    unambiguous. No code was otherwise altered.

---

I understand what you're clarifying now. You **don't want a single parent orchestrator that sequentially consults specialists**. You want a genuinely multi-agent architecture where several orchestrators/agents act like a panel of engineers—independently analyzing an incident, debating their hypotheses, challenging each other, reaching a consensus, and then deciding what action to take.

And in your envisioned Stage 5, agents can dynamically create tools they need for their investigation, rather than only being restricted to a predefined toolbox.

The previous architecture **does not fully contain this design**. It has one parent orchestrator, one specialist classifier, and diagnostic tools. So you should modify the orchestration and investigation sections, not rebuild everything else.

# **Updated architecture context — replace the single-agent investigation design**

## **1. The new multi-orchestrator architecture**

WarpTrace will use a **multi-agent deliberation system** inside its investigation stage. Instead of one orchestrator deciding everything, multiple specialist orchestrators independently investigate the same incident, share evidence, critique each other's conclusions and converge on an agreed investigation/repair plan.

## **Stage 5 — Multi-Orchestrator Deliberation**

```text
                        Parent / Debate Coordinator
        Controls rounds, state, budgets, consensus and routing — not the diagnosis itself.

   Orchestrator A                 Orchestrator B                 Orchestrator C
   GPU & CUDA Specialist          Training & ML Specialist       Code & Configuration Specialist
   Profiling, memory, kernels,    Loss, gradients, numerical     Existing code, configs,
   utilization, throughput        stability, model quality       dependencies, minimal fixes

                        Cross-Agent Discussion & Critique
        Specialists review each other's hypotheses, evidence, objections and proposed experiments.

                            Consensus Orchestrator
        Synthesizes the debate, determines agreement or unresolved disagreement
        and proposes a unified plan.

              Approved Investigation Plan → Evidence Collection / Execution / Verification
```

The coordinator should not blindly accept majority votes. Consensus should be **evidence-weighted**: a hypothesis supported by a reproducible profiler trace should outweigh three unsupported agent opinions.

## **2. The agents that participate**

### **Agent A — GPU/CUDA Orchestrator**

Specialization: hardware, performance and low-level execution.

Responsibilities:

- Investigate GPU underutilization.
- Diagnose memory pressure and OOM.
- Analyze CPU-to-GPU bottlenecks and data loading.
- Inspect kernel timing and profiler traces.
- Investigate CUDA errors and potential kernel-level bottlenecks.
- Recommend performance experiments.
- Critique other agents' performance claims.

Its evidence should come primarily from GPU telemetry, profiler traces, benchmarks, CUDA diagnostics and hardware data.

### **Agent B — ML/Training Orchestrator**

Specialization: training behavior and model correctness.

Responsibilities:

- Investigate NaN/Inf loss and gradients.
- Examine convergence, validation metrics and numerical stability.
- Inspect batch size, precision, optimizer and training settings.
- Evaluate whether a speed improvement harms quality.
- Identify training-specific problems that GPU profiling alone cannot detect.
- Challenge proposed optimizations that may change training behavior.

Its evidence should come from training logs, loss curves, validation metrics, gradient checks, experiment history and reproducibility.

### **Agent C — Code/Configuration Orchestrator**

Specialization: existing repository, implementation and configuration.

Responsibilities:

- Inspect existing training scripts.
- Analyze relevant Git changes and dependency versions.
- Find configuration mistakes and suspicious code paths.
- Verify whether other agents' hypotheses match the source code.
- Propose the smallest existing-file correction.
- Identify conflicts, side effects and unsafe changes.

Its evidence should come from the source code, configuration files, Git history, dependency metadata, tests and execution outputs.

### **Agent D — Consensus / Debate Orchestrator**

This is not a fourth domain specialist. It is a dedicated synthesis agent.

Responsibilities:

- Read all independent initial hypotheses.
- Identify contradictions and unsupported claims.
- Ask agents to challenge competing explanations.
- Decide which missing evidence would discriminate between hypotheses.
- Request additional experiments.
- Combine compatible conclusions.
- Record dissent when consensus cannot be reached.
- Produce a unified investigation plan for the next stage.

The consensus agent must not invent evidence or force an agreement when the agents disagree.

## **3. Debate process: how agents actually discuss**

The agents should not simply produce three reports and have a fourth agent summarize them. The design needs actual iterative deliberation.

### **Round 1 — Independent analysis**

All three specialists receive the same incident, initial logs and relevant shared context.

They produce independent hypotheses without seeing one another's answers, reducing anchoring.

### **Round 2 — Shared evidence exchange**

Each agent's hypotheses, confidence, supporting evidence and proposed tests become visible to the other specialists.

Each specialist then identifies:

- Which other hypothesis is plausible?
- Which claim is unsupported?
- What evidence contradicts their own hypothesis?
- What additional experiment would distinguish the explanations?

### **Round 3 — Cross-agent challenge**

Agents critique one another's proposals.

For example:

- GPU agent: "Data loading is limiting GPU utilization."
- ML agent: "The utilization drop is correlated with increased sequence length and a change in batch composition."
- Code agent: "The recent config change enabled dynamic padding, and the DataLoader worker configuration is unchanged."

They should challenge the claims using evidence rather than simply agreeing.

### **Round 4 — Evidence-driven experiment selection**

If there is disagreement, the consensus orchestrator determines what experiment or tool call is most useful.

It could request:

- A profiler capture.
- A controlled benchmark.
- A comparison of baseline and current configurations.
- A targeted source inspection.
- A numerical correctness test.

The selected experiment should discriminate between competing hypotheses rather than simply gather more data.

### **Round 5 — Consensus and handoff**

The debate ends with one of three outcomes:

- **Consensus:** agents agree on the evidence-supported diagnosis and plan.
- **Qualified consensus:** agents agree on the next experiment but not the root cause.
- **Unresolved:** disagreement remains, so the system reports competing hypotheses and requests more evidence or human review.

Consensus should be a bounded process, not an infinite agent conversation.

## **4. Agents creating their own investigation tools**

This is also a key difference from the previous architecture.

You want agents to be able to identify that they need a tool which does not currently exist, create that tool, test it, and then use it in their investigation.

This is feasible—but the agents should not have unrestricted permission to generate Python and execute it on your host machine.

## **Proposed dynamic tool creation architecture**

```text
Agent identifies missing capability
  -> Tool proposal
  -> Tool Builder Agent
  -> Generate tool in isolated workspace
  -> Schema and policy validation
  -> Static checks
  -> Sandboxed tests
  -> Tests pass?
        -> No:  Reject or repair tool  (loop back)
        -> Yes: Register temporary tool
  -> Agent calls tool
  -> Capture output and evidence
  -> Tool expires or is archived
```

## **Example**

Suppose WarpTrace is investigating a CUDA memory issue, but none of the existing tools can compare memory allocation changes across two training runs.

The GPU orchestrator identifies the missing capability:

> I need a tool that compares memory snapshots between baseline and candidate runs, groups allocation differences by category and identifies the largest increases.

It submits a tool proposal.

```json
{
  "tool_name": "compare_memory_snapshots",
  "purpose": "Compare baseline and candidate GPU memory snapshots",
  "inputs": {
    "baseline_run_id": "string",
    "candidate_run_id": "string"
  },
  "outputs": {
    "memory_delta_mb": "number",
    "largest_allocation_changes": "array"
  },
  "risk_level": "low",
  "execution_type": "read_only"
}
```

The Tool Builder generates the implementation in an isolated workspace. A policy validator checks its permissions, tests validate its schema and behavior, and a sandbox executes it against approved snapshots.

Only after passing all gates is the tool registered for the current investigation.

The GPU orchestrator can then call it and use its results as evidence in the debate.

## **Tool permission levels**

| Permission                    | Example                                            | Approval                     |
| ----------------------------- | -------------------------------------------------- | ---------------------------- |
| Level 0: Pure computation     | Parse a log, compare metrics, calculate deltas     | Automatic if validated       |
| Level 1: Read-only access     | Read approved repo files, inspect profiler traces  | Automatically sandboxed      |
| Level 2: Controlled execution | Run a benchmark or existing training script        | Resource limits + run policy |
| Level 3: Modify files         | Create or apply a patch in isolated worktree       | Human approval for applying  |
| Level 4: External/destructive | Delete files, push changes, modify system settings | Prohibited in MVP            |

The agents can autonomously create and register Level 0–1 tools after validation. Level 2 tools must be subject to execution policies and resource limits. Level 3 needs explicit approval. Level 4 is blocked.

**This gives you agentic tool creation without giving the agents uncontrolled shell access.**

## **5. How to modify the LangGraph architecture**

You do not need to discard LangGraph. It is a good fit for this architecture. But you need to change the graph from a single investigator loop into a nested multi-agent deliberation graph.

I recommend:

- `StateGraph` — main pipeline and debate state.
- `Send` — fan-out to multiple specialist agents for parallel independent investigation.
- `Command` — agents or routing nodes update state and route to the next node when appropriate.
- `add_conditional_edges` — control debate rounds, experiment selection and stopping.
- `ToolNode` — execute approved agent tool calls.
- `interrupt` — pause for human approval.
- Checkpointing — save the shared state and resume.
- Subgraphs — encapsulate each specialist orchestrator and the debate process.

### **Revised investigation subgraph**

```text
Investigation Stage Entry
  -> Parallel Initial Analysis
        -> GPU/CUDA Agent
        -> ML/Training Agent
        -> Code/Config Agent
  -> Shared Hypotheses
  -> Consensus Orchestrator
  -> Critique Round
  -> Evidence gap or disagreement?
        -> Yes: Select Experiment or Missing Tool
                 -> Tool Proposal and Validation
                 -> Execute Approved Tool
                 -> Update Evidence
                 -> Re-deliberate  (loop back to Consensus Orchestrator)
        -> No:  Consensus Plan
  -> Next Pipeline Stage
```

The parallel initial analysis is important. If one agent starts by saying "this is a DataLoader problem," and the other agents immediately see that, the whole group can anchor on that explanation.

## **6. Updated shared state schema**

Replace the earlier single-agent state with a multi-orchestrator state that tracks individual opinions, debate rounds, evidence, tool proposals and consensus.

```python
from typing import TypedDict, Literal, Annotated
from operator import add

class Hypothesis(TypedDict):
    hypothesis_id: str
    agent_id: str
    claim: str
    confidence: float
    supporting_evidence_ids: list[str]
    contradicting_evidence_ids: list[str]
    proposed_experiments: list[str]
    status: Literal[
        "PROPOSED",
        "SUPPORTED",
        "CONTRADICTED",
        "UNRESOLVED",
    ]

class AgentOpinion(TypedDict):
    agent_id: str
    round_number: int
    hypotheses: list[Hypothesis]
    critique_of_others: list[dict]
    requested_evidence: list[str]
    proposed_next_actions: list[str]

class ToolProposal(TypedDict):
    proposal_id: str
    requested_by: str
    name: str
    purpose: str
    input_schema: dict
    output_schema: dict
    # ... risk_level, execution_type, status
```

### **Important implementation note**

In a real LangGraph implementation, the `add` reducer must be used carefully. You should not use append reducers for fields that several agents update with the same logical key without a deduplication strategy. I recommend giving each opinion a unique `(round_number, agent_id)` key and merging opinions through a dedicated aggregation node. Similarly, tool proposals and evidence should be deduplicated by ID.

The state above is the shared contract, not a complete production implementation.

## **7. Updated agent interfaces**

All specialist orchestrators should have the same basic interface, with a different system prompt, allowed tools and specialization.

```python
class SpecialistAgentConfig(TypedDict):
    agent_id: str
    specialty: str
    model_id: str
    allowed_tool_names: list[str]
    max_tool_calls: int
    max_tokens: int
```

Each specialist returns an opinion, not a final decision.

```json
{
  "agent_id": "gpu_specialist",
  "round_number": 1,
  "hypotheses": [
    {
      "hypothesis_id": "H-GPU-001",
      "agent_id": "gpu_specialist",
      "claim": "GPU utilization is being limited by input pipeline stalls",
      "confidence": 0.71,
      "supporting_evidence_ids": [],
      "contradicting_evidence_ids": [],
      "proposed_experiments": [
        "capture profiler trace",
        "compare data-loader throughput"
      ],
      "status": "PROPOSED"
    }
  ],
  "critique_of_others": [],
  "requested_evidence": [
    "profiler trace",
    "GPU utilization timeline"
  ],
  "proposed_next_actions": [
    "profile input pipeline"
  ]
}
```

## **8. What changes in your LangGraph implementation?**

The previous design used a single investigation loop:

```
Parent → tools → parent → tools → conclusion
```

Replace it with:

```
Specialists in parallel
        ↓
Shared opinion aggregation
        ↓
Consensus orchestrator
        ↓
Critique / debate round
        ↓
Evidence gap decision
        ↓
Create tool if missing capability
        ↓
Validate + sandbox tool
        ↓
Run experiment
        ↓
Debate again
        ↓
Consensus plan
```

### **LangGraph objects to use**

| LangGraph object/API        | New purpose                                                    |
| --------------------------- | -------------------------------------------------------------- |
| `StateGraph`                | Build the main pipeline and deliberation subgraph              |
| `Send`                      | Fan out initial specialist analysis to independent agent nodes |
| `add_conditional_edges`     | Select debate, tool creation, evidence collection or stopping  |
| `Command`                   | Route dynamically from a node while updating state             |
| `ToolNode`                  | Execute tools assigned to each agent                           |
| `interrupt`                 | Human approval for patch application and restricted actions    |
| `compile(checkpointer=...)` | Persist debate rounds, experiments and approvals               |
| `astream`                   | Stream multi-agent progress to the dashboard                   |

I would use **parallel initial analysis followed by controlled sequential debate rounds**. Do not run every specialist in an unrestricted conversation loop with every other agent.

## **9. The debate protocol and stopping rules**

Add the following rules to the consensus orchestrator's system prompt:

```
You are the Consensus Orchestrator of WarpTrace.

Your task is to coordinate independent GPU, ML-training and
code/config specialist orchestrators.

You are NOT allowed to invent evidence or force agreement.

PROTOCOL:

1. Read all independent specialist hypotheses.
2. Identify conflicting explanations.
3. Identify unsupported claims and missing evidence.
4. Ask specialists to critique the competing hypotheses.
5. If necessary, select a discriminating experiment.
6. If a tool is missing, request a tool proposal.
7. Ensure proposed tools are validated and permitted before use.
8. Re-evaluate hypotheses after experiment results.
9. Produce a unified plan only when evidence supports it.

CONSENSUS OUTCOMES:

CONSENSUS:
Specialists agree on the supported diagnosis and plan.

QUALIFIED_CONSENSUS:
Specialists agree on the next action, but the root cause
is not yet established.

UNRESOLVED:
Evidence is insufficient or disagreement remains.

Never equate majority agreement with evidence.

STOP when:
- Evidence adequately supports the plan.
- The maximum debate rounds are reached.
- The investigation budget is exhausted.
- The required tool cannot safely be created.
- A safety policy or human approval requirement blocks progress.

When stopping without full consensus, preserve dissenting
hypotheses and report uncertainty.
```

Recommended initial limits for your hackathon:

| Limit                                            | Value |
| ------------------------------------------------ | ----- |
| Initial independent analyses                     | 3     |
| Debate rounds                                    | 2     |
| Maximum total specialist calls                   | 9     |
| Maximum newly generated tools per incident       | 2     |
| Maximum tool generation/repair attempts per tool | 2     |
| Maximum investigation experiments                | 3     |
| Maximum repair attempts                          | 2     |

These limits are configurable, not hard-coded throughout the graph.

## **10. What exactly to change in your previous architecture document**

You do **not** need to rewrite the entire document. Keep the GPU tooling, SIE model integration, verification, backend, frontend and team division. Modify these sections:

| Previous section                    | Modification                                                                                            |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Part IX — Investigation Agent       | Replace single investigator with 3 specialist orchestrators + consensus orchestrator                    |
| Part X — Parent system prompt       | Replace with multi-agent debate coordinator prompt                                                      |
| Part XI — Specialist model          | Keep GLiClass/SIE classifier, but make it an initial specialist—not a replacement for the orchestrators |
| Part XII — Verification             | Keep deterministic verifier unchanged                                                                   |
| Part XIII — Integration             | Add specialist graph integration and debate-state testing                                               |
| Part XIV — Team division            | Yashu now owns multi-orchestrator graph, consensus and dynamic tool-creation framework                  |
| Part XV — Observability             | Add agent-to-agent critiques, debate rounds, consensus status, tool creation and tool validation events |
| Part XVI — Roadmap                  | Add parallel agent analysis, debate protocol and sandboxed dynamic tool creation                        |
| Shared state                        | Replace single-investigator state with the multi-agent state from Section 6 above                       |

## **Final architecture you should aim for**

## **WarpTrace — Hybrid Multi-Agent Engineering System**

SIE models + fine-tuned specialist + frontier orchestrators + dynamically validated tools

```text
Stage 1 — Incident intake and redaction
Logs, run information, repository, secret redaction

Stage 2 — SIE specialist intelligence
Classification, extraction, routing, historical retrieval

Stage 3 — Evidence collection
GPU metrics, training metrics, Git/source/config evidence

Stage 4 — Preliminary diagnosis
Specialist model creates initial structured diagnosis and evidence summary

Stage 5 — Multi-Orchestrator Debate & Investigation
GPU/CUDA Agent ↔ ML/Training Agent ↔ Code/Config Agent
Independent reasoning → critique → discussion → missing tool creation
→ evidence experiments → consensus

Consensus plan → Controlled repair → Independent verifier → Report
```

**Yes, this is the architecture you were actually describing.** Your earlier design was missing the philosopher-style debate, independent orchestrators, genuine iterative disagreement resolution, and autonomous-but-validated tool creation. These additions correct that without throwing away the rest of the work.

One thing I would strongly recommend: implement the multi-orchestrator debate and dynamic tool creation as your main innovation, but make tool creation a constrained MVP feature—at least demonstrate one tool being proposed, generated, sandbox-tested, registered and used during a real investigation. That would make your demo substantially more distinctive than just showing several agents talking to each other.
