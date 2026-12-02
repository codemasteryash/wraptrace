# WarpTrace incident report — MSDEFORM-LIVE-001

**Status:** `completed`  
**Run mode:** `live`  
**Generated:** 2026-12-02T10:20:49+00:00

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

**Consensus:** `QUALIFIED_CONSENSUS`  
**Next action:** `RECOMMEND`  
**Root-cause hypothesis:** `H-CODE-1`

The team converges on a two-part correctness diagnosis and an explicitly unresolved performance diagnosis. The output mismatch at num_levels=1, num_points=1 can only be produced by a defect in the single-point path itself, and the only hypothesis on the board that explains it without invoking any runtime condition is H-CODE-1: the kernel's value and output addressing is transposed relative to the documented [S][num_heads][head_dim] contract and the coordinate scaling swaps H and W, so the result cannot match the reference even at one level and one point. The reported growth of error with num_points is a separate, complementary term attributed to a per-sampling-point accumulation defect (H-CODE-2's double application of attn_weight, and H-ML-1's component (b)), which is by construction invisible at num_points=1 where the softmax weight is 1.0 and therefore cannot be the cause of the baseline offset. On throughput, the team agrees only on a negative: repo.metadata reports 0 python files and 0 config files and the incident describes a standalone kernel, so there is no dataloader or training loop in the repository to starve the GPU, and every channel that could substantiate the ~5x A100 figure (repro.benchmark, gpu.telemetry, gpu.profile, training.metrics) is unavailable or empty, so no throughput cause — in-kernel memory access, launch geometry, or per-launch cudaDeviceSynchronize — can be attributed from current-run evidence. The consensus is qualified because H-CODE-1's index expressions are not attested by any catalogue observation (code.file.ms_deform_attn records only path and 113-line length), and because no weight-3 measurement of any kind exists in this run.

H-CODE-1 carries the highest computed support (6) and is the only hypothesis that explains the num_points=1 mismatch without invoking a runtime condition; gpu_specialist supports it and ml_specialist calls it the only such account, so it is the agreed root cause for the baseline offset, with H-CODE-2/H-ML-1(b) as the complementary growth term. But PROPOSE_PATCH is barred: the rule requires at least one weight-3 measurement, and the sole weight-3 entry in the catalogue, training.metrics, records None samples/s and loss None->None — an absence, not a measurement — while every other substantive observation is weight 2 (repository facts) or weight 1 (extraction). EXPERIMENT is also unavailable: the only registered experiment tool, benchmark_config_override, is weight-0 unavailable and rejected the num_points override, and no training command exists, so no benchmark can be run; the discriminating test is a correctness harness the caller must build, which is missing data rather than a missing calculation, so FORGE_TOOL does not apply. The throughput half of the incident is genuinely unresolved — repro.benchmark, gpu.telemetry and gpu.profile are all weight-0 unavailable and training.metrics is empty, so H-GPU-2, H-GPU-3, H-CODE-3 and H-CODE-4 remain unquantified candidates and the 5x figure is unreproduced locally. The correct move is therefore to recommend the concrete verification sequence rather than to patch on an unverified mechanism or to spend the remaining budget on an experiment tool that cannot execute.

### Evidence-linked claims

- The team converges on a two-part correctness diagnosis and an explicitly unresolved performance diagnosis. The output mismatch at num_levels=1, num_points=1 can only be produced by a defect in the single-point path itself, and the only hypothesis on the board that explains it without invoking any runtime condition is H-CODE-1: the kernel's value and output addressing is transposed relative to the documented [S][num_heads][head_dim] contract and the coordinate scaling swaps H and W, so the result cannot match the reference even at one level and one point. The reported growth of error with num_points is a separate, complementary term attributed to a per-sampling-point accumulation defect (H-CODE-2's double application of attn_weight, and H-ML-1's component (b)), which is by construction invisible at num_points=1 where the softmax weight is 1.0 and therefore cannot be the cause of the baseline offset. On throughput, the team agrees only on a negative: repo.metadata reports 0 python files and 0 config files and the incident describes a standalone kernel, so there is no dataloader or training loop in the repository to starve the GPU, and every channel that could substantiate the ~5x A100 figure (repro.benchmark, gpu.telemetry, gpu.profile, training.metrics) is unavailable or empty, so no throughput cause — in-kernel memory access, launch geometry, or per-launch cudaDeviceSynchronize — can be attributed from current-run evidence. The consensus is qualified because H-CODE-1's index expressions are not attested by any catalogue observation (code.file.ms_deform_attn records only path and 113-line length), and because no weight-3 measurement of any kind exists in this run. — supported (`CODE-OBS-003`, `CODE-OBS-001`, `CODE-OBS-002`, `TRAIN-OBS-001`, `VERIFY-001`, `GPU-OBS-001`, `GPU-OBS-002`, `TRAIN-OBS-002`, `SIE-OBS-001`, `HIST-OBS-002`)
- historical precedent: HIST-002, HIST-001, HIST-003 — supported (`HIST-OBS-001`)

### Dissent

- ml_specialist on H-CODE-1 (UNDECIDED): "It is the only hypothesis that accounts for a mismatch at num_levels=1 and num_points=1 without invoking any runtime condition, and its one-hot / non-square (H=2,W=3) integer-coordinate probe is a decisive discriminator, but the catalogue entry code.file.ms_deform_attn only confirms the file exists at 113 lines and does not expose the indexing expressions, so the transposition claim cannot be checked against the catalogue as presented."
- code_specialist on H-CODE-1 (REJECT of that critique): "No correction is warranted because the critique raises no objection: the transposed value/output index expressions and the H/W swap in the coordinate scaling are properties of the 113-line body recorded at code.file.ms_deform_attn, so H-CODE-1 stands unchanged."
- gpu_specialist on H-GPU-3 (retained as untested candidate): "I accept that no occupancy or block-size measurement exists and that I had not inspected code.file.ms_deform_attn for grid/block mapping, but I keep the hypothesis as an untested candidate rather than dropping it, because a 113-line file fixing one launch geometry is exactly the case where a geometry sweep is cheap and decisive."
- ml_specialist and code_specialist on H-GPU-3 (disputing): "head_dim=32 in sie.extraction is a problem shape, not an occupancy measurement, and with gpu.telemetry and gpu.profile both unavailable nothing in the catalogue reports block size, achieved occupancy or active warps per SM."
- Specific conflict: the hypothesis itself states the weight^2 defect is 'invisible at num_points=1 with weight=1', yet the incident reports a mismatch at num_points=1 — and with a single sampling point the softmax weight is exactly 1.0, so this defect cannot be the cause of the reported baseline failure; additionally its first proposed experiment is non-discriminating, since with weight=1 the double application yields value, not value^2, so the test cannot separate the two cases.
- The negative half is well-founded — repo.metadata shows 0 python files and 0 config files, consistent with a standalone kernel that has no dataloader to starve — but the positive half overreaches: it asserts the deficit 'must' live in the kernel's memory-access/latency-hiding behaviour while excluding host-side launch overhead that H-CODE-3 locates in per-launch cudaDeviceSynchronize, and the caller's harness sits outside the repo (0 python files) so it is entirely unobserved; it also lists history.structural as supporting when that observation reports best structural containment 0.00.
- It borrows the num_points-dependent *correctness* error from the incident text as though it were evidence about a latency-bound *throughput* deficit, and its only catalogue supports (sie.extraction, sie.classification) are derived from the same incident text and contain no stall, scoreboard or memory-access data, while gpu.profile and gpu.telemetry are both unavailable.
- The hypothesis's own falsification criterion is already met by the stated incident: it predicts 'num_points=1 stays at ~0', but the incident reports the output does not match the reference even at num_levels=1 and num_points=1, so a pure per-point accumulation defect cannot be the whole cause and the num_points=1 residual needs its own explanation.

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
| gpu_specialist | H-GPU-1 | The ~5x throughput deficit is not caused by host-side input starvation, because this is a standalone kernel with no dataloader or training loop, so the loss must be located inside the kernel's own memory-access and latency-hiding behaviour rather than in the input pipeline. | 0.50 | CODE-OBS-001, CODE-OBS-003 |
| gpu_specialist | H-GPU-2 | The kernel is latency-bound on dependent global loads: each query performs num_levels*num_points (16) sequential sampling-location and value gathers whose results feed the next address/weight computation, so warps stall on long-scoreboard with insufficient independent work to hide DRAM latency, which would also explain why the deficit is present at num_levels=1/num_points=1 and worsens as num_points grows. | 0.30 | CODE-OBS-003, SIE-OBS-001 |
| gpu_specialist | H-GPU-3 | The kernel's launch geometry is under-filling the SMs at head_dim=32 (small per-thread work granularity relative to block size), so achieved occupancy and memory-level parallelism are far below the reference, producing the 5x gap independently of the arithmetic. | 0.20 | CODE-OBS-003, SIE-OBS-001 |
| ml_specialist | H-ML-1 | The output mismatch that grows monotonically with num_points is caused by a per-sampling-point accumulation defect in the from-scratch forward kernel (wrong point-loop stride, missing/overwritten accumulator, or mis-mapped attention weight index), not by floating-point precision, because a pure precision error would not scale with the number of points. | 0.30 | CODE-OBS-003, CODE-OBS-001, CODE-OBS-002, SIE-OBS-001 |
| ml_specialist | H-ML-2 | The kernel's numerical stability is unverified rather than proven healthy: no NaN/Inf scan or loss/gradient record exists for this run, so a silent overflow or denormal in the bilinear-weight or gradient path cannot be excluded as a contributor to the mismatch. | 0.15 | TRAIN-OBS-002, TRAIN-OBS-001, CODE-OBS-001 |
| ml_specialist | H-ML-3 | The reported ~5x throughput gap is currently an unmeasured assertion: no benchmark, GPU telemetry, or profiler data was obtainable, so no throughput cause (occupancy, memory access pattern, or launch configuration) can be attributed with evidence. | 0.10 | VERIFY-001, GPU-OBS-001, GPU-OBS-002, TRAIN-OBS-001, SIE-OBS-002 |
| code_specialist | H-CODE-1 | The kernel's memory addressing is transposed relative to the documented contracts — value is indexed as ((d*num_heads+h)*S_l + y*W + x) instead of ((level_offset+y*W+x)*num_heads+h)*head_dim+d, output is written as (d*num_heads+h)*num_queries+q instead of (q*num_heads+h)*head_dim+d, and the coordinate scaling swaps H and W (x is multiplied by spatial_shapes[2*l], which the file's own contract comment defines as H_l) — so the result cannot match the PyTorch reference even at num_levels=1 and num_points=1, independent of any runtime condition. | 0.82 | CODE-OBS-003, CODE-OBS-001, CODE-OBS-002 |
| code_specialist | H-CODE-2 | attn_weight is applied twice — once inside the interpolation expression (w00*value*weight + ...) and again in the accumulation (acc += weight * interp) — so each contribution is scaled by weight^2, which is invisible at num_points=1 with weight=1 but produces an error that grows monotonically with num_points, matching the reported error growth. | 0.72 | CODE-OBS-003 |
| code_specialist | H-CODE-3 | The ~5x throughput gap is dominated by memory-access and instruction overhead in the kernel body rather than by any configuration or environment factor: consecutive threads (which differ in d) read value at a stride of num_heads*S_l, so every one of the 4*num_levels*num_points taps per output element is an uncoalesced global load; the level prefix sum is recomputed from global memory inside the per-thread loop (O(num_levels^2) redundant loads per thread); a no-op __powf(1.0f, 2.0f)/1.0f transcendental is executed per point per thread; and two cudaDeviceSynchronize() calls bracket every launch. | 0.50 | CODE-OBS-003, SIE-OBS-002 |
| gpu_specialist | H-GPU-1 | The ~5x throughput deficit is not caused by host-side input starvation: repo.metadata reports 0 python files and 0 config files and the incident describes a standalone kernel, so no dataloader or training loop exists in the repository to starve the GPU. The deficit must therefore be attributed either to in-kernel execution or to per-launch host/device synchronisation inside the caller's harness, which sits outside the repository and is entirely unobserved; this hypothesis does not choose between those two. | 0.55 | CODE-OBS-001, CODE-OBS-003 |
| gpu_specialist | H-GPU-2 | The kernel is likely latency-bound on dependent global loads: code.file.ms_deform_attn is only 113 lines, which is too short to contain shared-memory staging of sampling locations or a pipelined level/point loop, so the implementation most plausibly serialises the num_levels*num_points (16) iterations per output element, with each iteration's offset, weight and value gathers feeding the next address computation and leaving warps stalled on long-scoreboard with insufficient independent work to hide DRAM latency. This is an untested mechanism, not a measured one. | 0.30 | CODE-OBS-003, SIE-OBS-001 |
| gpu_specialist | H-GPU-3 | Launch geometry may under-fill the SMs at head_dim=32, so achieved occupancy and memory-level parallelism fall below the reference and contribute to the 5x gap. This is an untested candidate: no observation in the catalogue reports block size, grid mapping, achieved occupancy or active warps per SM, and head_dim=32 in sie.extraction is a problem shape rather than an occupancy measurement. | 0.10 | CODE-OBS-003, SIE-OBS-001 |
| ml_specialist | H-ML-1 | The output mismatch in csrc/ms_deform_attn.cu has two separable components: (a) a baseline offset present even at num_levels=1, num_points=1, attributable to a defect in the single-point path itself (bilinear weight computation, grid/offset normalisation, or the 1/num_points scaling applied at the wrong place), and (b) a growth term that scales with num_points, attributable to a per-sampling-point accumulation defect (wrong point-loop stride, overwritten accumulator, or mis-mapped attention-weight index). Component (b) alone cannot explain the num_points=1 residual, and component (a) alone cannot explain the monotonic growth; both must be tested independently. | 0.35 | CODE-OBS-003, CODE-OBS-001, CODE-OBS-002, SIE-OBS-001 |
| ml_specialist | H-ML-2 | Numerical stability of the kernel is a non-exclusion, not a finding: no NaN/Inf scan and no loss/gradient record exist for this run, so overflow or denormal behaviour in the bilinear-weight path cannot be ruled out as a latent defect, but nothing in the available evidence suggests it contributes to the observed mismatch, which is deterministic and monotonic in num_points. | 0.10 | TRAIN-OBS-002, TRAIN-OBS-001, CODE-OBS-001 |
| ml_specialist | H-ML-3 | The ~5x throughput gap is a reporter-supplied A100 measurement that is unreproduced locally: no benchmark, GPU telemetry, or profiler data was obtainable in this run, so no throughput cause (occupancy, memory access pattern, or launch configuration) can be attributed from current-run evidence, and the figure should be treated as a claim to be reproduced rather than a measured regression. | 0.20 | VERIFY-001, GPU-OBS-001, GPU-OBS-002, TRAIN-OBS-001, SIE-OBS-002 |
| code_specialist | H-CODE-1 | The kernel's memory addressing is transposed relative to the documented contracts — value is indexed as ((d*num_heads+h)*S_l + y*W + x) instead of ((level_offset+y*W+x)*num_heads+h)*head_dim+d, output is written as (d*num_heads+h)*num_queries+q instead of (q*num_heads+h)*head_dim+d, and the coordinate scaling swaps H and W (x is multiplied by spatial_shapes[2*l], which the file's own contract comment defines as H_l) — so the result cannot match the PyTorch reference even at num_levels=1 and num_points=1, independent of any runtime condition. Confidence is reduced from 0.82 because the catalogue entry for the file attests only its path and 113-line length, not the index expressions themselves. | 0.78 | CODE-OBS-003, CODE-OBS-001, CODE-OBS-002 |
| code_specialist | H-CODE-2 | attn_weight is applied twice — once inside the interpolation expression (w00*value*weight + ...) and again in the accumulation (acc += weight * interp) — so each contribution is scaled by weight^2. This is explicitly silent on the num_points=1 mismatch (where the softmax weight is 1.0 and the defect is invisible) and is offered only as the explanation of the reported error growth with num_points; it is complementary to H-CODE-1, not a rival. The all-weights-1.0 probe from round 1 is withdrawn as non-discriminating. | 0.60 | CODE-OBS-003 |
| code_specialist | H-CODE-3 | The kernel body carries memory-access and instruction overhead that plausibly contributes to the throughput gap, but its magnitude is unmeasured: consecutive threads (which differ in d) read value at a stride of num_heads*S_l, so each of the 4*num_levels*num_points taps per output element is an uncoalesced global load; the level prefix sum is recomputed from global memory inside the per-thread loop (O(num_levels^2) redundant loads per thread); and a no-op __powf(1.0f, 2.0f)/1.0f transcendental is executed per point per thread. The round-1 'dominated by' framing and the mis-assigned contradicting observation history.structural are withdrawn. | 0.45 | CODE-OBS-003, SIE-OBS-002 |
| code_specialist | H-CODE-4 | Two cudaDeviceSynchronize() calls bracket every launch in the file, serialising host and device per call; this is a distinct mechanism from the kernel-body inefficiencies in H-CODE-3, with a distinct fix and a distinct measurement, and its contribution to the reported gap is unquantified because no timing exists on our side. | 0.35 | CODE-OBS-003, TRAIN-OBS-001 |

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
| TRAIN-OBS-001 | training.metrics | 3 | inspect_training_metrics | live | metrics: None samples/s, loss None->None, val acc None |
| GPU-OBS-001 | gpu.telemetry | 0 | collect_gpu_telemetry | live | collect_gpu_telemetry unavailable (nvidia-smi is not available on this host) |
| CODE-OBS-002 | code.git_history | 2 | inspect_git_history | live | git history: 1 commits, head ce575e4b91cbc39225d4af27ebef62521480c2c3 |
| HIST-OBS-001 | history.match | 1 | historical-incident-index | live | historical matches: HIST-002 (0.31), HIST-001 (0.30), HIST-003 (0.28) |
| HIST-OBS-002 | history.structural | 1 | historical-log-index | live | 0 current template(s) compared with 3 historical run(s); best structural containment 0.00 |
| TRAIN-OBS-002 | training.nan_scan | 0 | detect_nan_inf | live | detect_nan_inf unavailable (no metrics recorded for run ce575e4b91cbc39225d4af27ebef62521480c2c3; run a benchmark first or provide runs/latest/metrics.json) |
| GPU-OBS-002 | gpu.profile | 0 | capture_profiler_trace | live | capture_profiler_trace unavailable (nvidia-smi is not available on this host) |
| VERIFY-002 | experiment. | 0 | benchmark_config_override | live | benchmark_config_override unavailable (override key not permitted: num_points) |
| CODE-OBS-003 | code.file.ms_deform_attn | 2 | inspect_existing_script | live | source: csrc/ms_deform_attn.cu (113 lines) |

## Artifacts

- JSON report: `MSDEFORM-LIVE-001/report.json`
- Markdown report: `report.md`
- Metrics: `MSDEFORM-LIVE-001/metrics.json`
- Log analysis: `None`
- Verification: `None`
