# WarpTrace incident report — MSDEFORM-LIVE-001

**Status:** `needs_human`  
**Run mode:** `live`  
**Generated:** 2026-12-02T10:15:45+00:00

## Incident

| Field | Value |
|---|---|
| Type | THROUGHPUT_REGRESSION |
| Severity | HIGH |
| Classifier confidence | 0.9696 |
| Repository | C:\Users\asus\Downloads\wraptrace\live_tests\msdeform\repo |
| Base revision |  |
| Target revision |  |

> Self-written CUDA multi-scale deformable attention forward pass in csrc/ms_deform_attn.cu is both incorrect and slow. Output does not match the PyTorch reference even for num_levels=1 and num_points=1, and the error grows as num_points increases. Throughput is roughly five times below the reference on an A100 at num_queries=20000, num_heads=8, head_dim=32, num_levels=4, num_points=4. The kernel was written from scratch rather than derived from mmcv. This is a standalone kernel: there are no training metrics, no profiler trace and no log capture, and the repository has no build system because the caller compiles the file into its extension module. The file must keep its existing path and the exported solve() signature.

## Diagnosis

**Consensus:** `UNRESOLVED`  
**Next action:** `HUMAN_REVIEW`  
**Root-cause hypothesis:** `None`

_No agreed diagnosis was recorded._

consensus output could not be parsed: empty model output

### Evidence-linked claims

- historical precedent: HIST-002, HIST-001, HIST-003 — supported (`HIST-OBS-001`)

## Log intelligence

No log corpus was supplied for this run.

## Historical intelligence

- Evidence: `HIST-OBS-001`, `HIST-OBS-002`

| Incident | Title | Score | Structural | Tags | Fix verified | Metric regressions |
|---|---|---|---|---|---|---|
| HIST-002 | CUDA OOM after doubling batch size | 0.282 | 0.00 | oom, memory, batch_size | yes | none |
| HIST-001 | Throughput collapse after dataloader workers were disabled | 0.275 | 0.00 | throughput, dataloader, num_workers | yes | none |
| HIST-003 | NaN loss after switching to fp16 | 0.250 | 0.00 | nan, instability, precision | yes | none |

### Verified fixes

- **HIST-002** — Halve the micro-batch and accumulate gradients. (score 0.282)
- **HIST-001** — Restore num_workers to at least 4 and re-benchmark. (score 0.275)
- **HIST-003** — Enable dynamic loss scaling or use bf16. (score 0.250)

## Hypotheses

| Agent | ID | Claim | Confidence | Supporting evidence |
|---|---|---|---|---|
| gpu_specialist | H-GPU-1 | The ~5x throughput deficit is a kernel-internal latency/occupancy stall: the from-scratch forward pass issues per-point, per-level scalar global loads of sampling locations and attention weights with no shared-memory staging or vectorisation, so the kernel is memory-latency-bound at head_dim=32 rather than compute-bound, and the stall scales with num_levels*num_points. | 0.30 | SIE-OBS-001, SIE-OBS-002, CODE-OBS-003 |
| gpu_specialist | H-GPU-2 | The correctness error and the throughput loss share one hardware-visible root cause: the per-point sampling-location/weight offset arithmetic uses a wrong stride or level offset, which both mis-addresses values (error growing with num_points) and forces strided, uncoalesced global accesses that dominate runtime. | 0.25 | SIE-OBS-001, CODE-OBS-003, CODE-OBS-002 |
| gpu_specialist | H-GPU-3 | The reported 5x gap is not yet attributable to any GPU stall because no GPU telemetry, profiler trace, benchmark harness or training metrics exist for this run, so the figure may reflect an un-warmed or non-like-for-like comparison (dtype, contiguity, or reference-side fusion) rather than a hardware-visible inefficiency. | 0.20 | GPU-OBS-001, GPU-OBS-002, VERIFY-001, TRAIN-OBS-001, CODE-OBS-001, HIST-OBS-002 |
| ml_specialist | H-ML-1 | The output mismatch that grows monotonically with num_points is a per-point accumulation/indexing defect in the hand-written forward pass (e.g. sampling-offset or level-stride indexing, or a missing/incorrect normalisation over the point set) rather than a floating-point precision effect, which is why it already appears at num_levels=1, num_points=1. | 0.30 | CODE-OBS-003, SIE-OBS-001, CODE-OBS-001, CODE-OBS-002 |
| ml_specialist | H-ML-2 | Part of the error growth with num_points is numerical: accumulation of attention-weighted samples across points and levels is not carried in a stable fp32 accumulator (or an accumulator/shared-memory buffer is not fully initialised), so rounding and stale-value contributions compound as the point count rises. | 0.20 | CODE-OBS-003 |
| ml_specialist | H-ML-3 | The reported ~5x throughput deficit is a memory-access and launch-configuration property of the from-scratch kernel (uncoalesced per-point gathers, no shared-memory staging of value tensors, poor occupancy at head_dim=32), not a training-dynamics or numerical-stability phenomenon. | 0.15 | SIE-OBS-002, CODE-OBS-003, CODE-OBS-001 |
| code_specialist | H-CODE-1 | The kernel addresses value and output in a d-major permuted layout (value index built as ((d*num_heads + h) * (level_offset + h_l*w_l)) + cy*w_l + cx and output index as (d*num_heads + h)*num_queries + q) instead of the documented [S][num_heads][head_dim] and [num_queries][num_heads][head_dim] layouts, so it reads the wrong value elements and writes a transposed output, which by itself breaks agreement with the PyTorch reference at num_levels=1 and num_points=1. | 0.78 | CODE-OBS-003, CODE-OBS-002, CODE-OBS-001 |
| code_specialist | H-CODE-2 | attn_weight is applied twice per sample (each interpolation term is already multiplied by weight inside 'interp', and the accumulator then adds 'weight * interp'), so the kernel returns a weight-squared contribution whose deviation from the reference grows monotonically as num_points and num_levels increase. | 0.70 | CODE-OBS-003, SIE-OBS-001 |
| code_specialist | H-CODE-3 | The roughly 5x throughput deficit at num_queries=20000, num_heads=8, head_dim=32, num_levels=4, num_points=4 is dominated by the gather addressing pattern (each thread performs 4 scattered global loads per point whose stride is scaled by (level_offset + h_l*w_l) and by d*num_heads, destroying coalescing), compounded by an O(num_levels^2) prefix-sum recomputed from global memory per thread, a per-point __powf(1.0f, 2.0f) SFU call, and two cudaDeviceSynchronize calls per solve() invocation. | 0.50 | CODE-OBS-003, CODE-OBS-002, CODE-OBS-001 |
| gpu_specialist | H-GPU-1 | The ~5x throughput deficit, if real, is device-side (in-kernel) rather than host-side launch overhead, and its cost should scale with num_levels*num_points because that product is the only per-query work multiplier in the reported shape (num_queries=20000, num_heads=8, head_dim=32, num_levels=4, num_points=4). The specific mechanism — per-point scalar global loads of sampling locations and attention weights with no shared-memory staging or vectorisation, making the kernel latency-bound at head_dim=32 — is withdrawn as unverified: no observation in the catalogue exposes the kernel's memory access pattern. | 0.20 | SIE-OBS-001, SIE-OBS-002, CODE-OBS-003 |
| gpu_specialist | H-GPU-2 | The correctness defect is in the per-point/per-level sampling-location and attention-weight offset arithmetic: the output mismatches the PyTorch reference even at num_levels=1 and num_points=1, and the error grows with num_points, which is the signature of a wrong point stride or level offset rather than a wrong reduction. This is a correctness hypothesis only; I no longer claim it is the same root cause as the throughput loss. | 0.45 | SIE-OBS-001, CODE-OBS-003, CODE-OBS-002 |
| gpu_specialist | H-GPU-3 | The reported 5x figure is currently unvalidated as a hardware-visible inefficiency: there is no benchmark harness, no GPU telemetry, no profiler trace and no training metrics for this run, so the ratio may reflect an un-warmed or non-like-for-like comparison (dtype, contiguity, or reference-side fusion) rather than a device-side stall. This is a measurement-validity caveat that gates ranking of H-GPU-1, not a competing root cause. | 0.40 | GPU-OBS-001, GPU-OBS-002, VERIFY-001, TRAIN-OBS-001, CODE-OBS-001, HIST-OBS-002 |
| ml_specialist | H-ML-1 | The output mismatch that is already present at num_levels=1, num_points=1 and grows monotonically with num_points is a per-point sampling/indexing or accumulation defect in the hand-written forward pass in csrc/ms_deform_attn.cu (sampling-offset or level-stride indexing, or a missing/incorrect normalisation over the point set), not a floating-point precision effect. | 0.45 | CODE-OBS-003, SIE-OBS-001, CODE-OBS-001, CODE-OBS-002 |
| ml_specialist | H-ML-2 | Withdrawn as an explanation of the base mismatch. A residual, second-order possibility remains that accumulation precision or an uninitialised staging buffer contributes to the growth of error between num_points=1 and num_points=4, but it cannot account for the num_points=1 mismatch and has no live support in this run. | 0.05 | CODE-OBS-003 |
| ml_specialist | H-ML-3 | The reported ~5x throughput deficit is a property of the from-scratch kernel implementation and its launch/memory-access configuration, not a training-dynamics or numerical-stability phenomenon; the specific mechanism (uncoalesced per-point gathers, absent shared-memory staging of value tensors, occupancy at head_dim=32) remains an untested candidate rather than a claim. | 0.12 | SIE-OBS-002, CODE-OBS-003, CODE-OBS-001 |
| code_specialist | H-CODE-1 | The kernel addresses value and output in a d-major permuted layout (value index built as ((d*num_heads + h) * (level_offset + h_l*w_l)) + cy*w_l + cx and output index as (d*num_heads + h)*num_queries + q) instead of the documented [S][num_heads][head_dim] and [num_queries][num_heads][head_dim] layouts, so it reads the wrong value elements and writes a transposed output, which by itself breaks agreement with the PyTorch reference at num_levels=1 and num_points=1. | 0.80 | CODE-OBS-003, CODE-OBS-002, CODE-OBS-001 |
| code_specialist | H-CODE-2 | attn_weight is applied twice per sample (each interpolation term is already multiplied by weight inside 'interp', and the accumulator then adds 'weight * interp'), so the kernel returns sum_i w_i^2 * v_i where the reference returns sum_i w_i * v_i; the per-point deviation is bounded by the weight distribution rather than monotone in num_points, but the total error grows with the number of contributing points and levels because every term carries the extra factor w_i. | 0.65 | CODE-OBS-003, SIE-OBS-001 |
| code_specialist | H-CODE-3 | The roughly 5x throughput deficit at num_queries=20000, num_heads=8, head_dim=32, num_levels=4, num_points=4 is dominated by the gather addressing pattern (each thread performs 4 scattered global loads per point whose stride is scaled by (level_offset + h_l*w_l) and by d*num_heads, destroying coalescing), compounded by an O(num_levels^2) prefix-sum recomputed from global memory per thread; the two cudaDeviceSynchronize calls and the __powf(1.0f, 2.0f) term are withdrawn as contributors because the former is negligible against a 20000-query launch and the latter is a compile-time constant. | 0.40 | CODE-OBS-003, CODE-OBS-002, CODE-OBS-001 |

## Experiments

_None._

## Patch

| Field | Value |
|---|---|
| Proposed | False |
| Changed files |  |
| Applied | False |
| Approval |  |
| Worktree |  |
| Diff artifact |  |

## Verification

**Verdict:** `None`
**Reason:** None
**Blocked by fixture evidence:** None

_None._

## Evidence index

| ID | Key | Weight | Source | Mode | Summary |
|---|---|---|---|---|---|
| CODE-OBS-001 | repo.metadata | 2 | filesystem+git | live | repository repo: 0 python files, 0 config files, head ce575e4b91cb |
| SIE-OBS-001 | sie.extraction | 1 | gliner2-large-v1 | live | SIE extraction: observed_values: 20000, 8, 32 |
| SIE-OBS-002 | sie.classification | 1 | fastino/GLiNER2.5-Decide | live | SIE classified THROUGHPUT_REGRESSION at 0.97 confidence |
| VERIFY-001 | repro.benchmark | 0 | run_training_benchmark | live | run_training_benchmark unavailable (no training command was supplied for this run) |
| TRAIN-OBS-001 | training.metrics | 0 | inspect_training_metrics | live | inspect_training_metrics unavailable (no metrics recorded for run MSDEFORM-LIVE-001; run a benchmark first or provide runs/latest/metrics.json) |
| GPU-OBS-001 | gpu.telemetry | 0 | collect_gpu_telemetry | live | collect_gpu_telemetry unavailable (nvidia-smi is not available on this host) |
| CODE-OBS-002 | code.git_history | 2 | inspect_git_history | live | git history: 1 commits, head ce575e4b91cbc39225d4af27ebef62521480c2c3 |
| HIST-OBS-001 | history.match | 1 | historical-incident-index | live | historical matches: HIST-002 (0.31), HIST-001 (0.30), HIST-003 (0.28) |
| HIST-OBS-002 | history.structural | 1 | historical-log-index | live | 0 current template(s) compared with 3 historical run(s); best structural containment 0.00 |
| TRAIN-OBS-002 | training.nan_scan | 0 | detect_nan_inf | live | detect_nan_inf unavailable (no metrics recorded for run MSDEFORM-LIVE-001; run a benchmark first or provide runs/latest/metrics.json) |
| GPU-OBS-002 | gpu.profile | 0 | capture_profiler_trace | live | capture_profiler_trace unavailable (nvidia-smi is not available on this host) |
| VERIFY-002 | experiment. | 0 | benchmark_config_override | live | benchmark_config_override unavailable (override key not permitted: num_levels) |
| CODE-OBS-003 | code.file.ms_deform_attn | 2 | inspect_existing_script | live | source: csrc/ms_deform_attn.cu (113 lines) |

## Errors

- `cross_agent_critique`: model output did not match CrossCritiqueTurn: 2 validation errors for CrossCritiqueTurn
critique_of_others.0.stance
  Input should be 'SUPPORTS', 'DISPUTES' or 'UNDECIDED' [type=literal_error, input_value='DISPUTE', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/literal_error
critique_of_others.1.stance
  Input should be 'SUPPORTS', 'DISPUTES' or 'UNDECIDED' [type=literal_error, input_value='DISPUTE', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/literal_error; repair failed: model output did not match CrossCritiqueTurn: 2 validation errors for CrossCritiqueTurn
critique_of_others.0.stance
  Input should be 'SUPPORTS', 'DISPUTES' or 'UNDECIDED' [type=literal_error, input_value='DISPUTE', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/literal_error
critique_of_others.1.stance
  Input should be 'SUPPORTS', 'DISPUTES' or 'UNDECIDED' [type=literal_error, input_value='DISPUTE', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/literal_error
- `consensus_round`: empty model output

## Artifacts

- JSON report: `MSDEFORM-LIVE-001/report.json`
- Markdown report: `report.md`
- Metrics: `MSDEFORM-LIVE-001/metrics.json`
- Log analysis: `None`
- Verification: `None`
