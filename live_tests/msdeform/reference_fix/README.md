# Reference fix (not pipeline output)

`ms_deform_attn.cu` here is a **human-authored reference correction** written
after the live run. It is not generated, validated or verified by WarpTrace.

Why the pipeline did not produce it:

- `MSDEFORM-LIVE-001` reached `QUALIFIED_CONSENSUS` with root cause `H-CODE-1`
  (transposed value/output indexing).
- The consensus gate requires at least one weight-3 measurement plus one
  repository fact before `PROPOSE_PATCH`. This host has no NVIDIA GPU and no CUDA
  toolkit, so the four deterministic gates could only return `unavailable`.
- The pipeline therefore routed to `RECOMMEND`, not `patch_proposal`. That is
  the intended behaviour: it refuses to emit an unmeasured code change.

To make the pipeline author and verify its own patch, the repository needs a
runnable harness that the deterministic verifier can execute: a `train.py` that
takes `--config configs/train.yaml --max-steps --seed --out` and writes
`metrics.json` with `samples_per_second`, `val_loss`, `val_accuracy` and
`peak_vram_mb`, plus `runs/baseline/metrics.json`. On a CUDA host that harness
can compile this file and benchmark it. Without it, no weight-3 evidence exists.

The correction itself addresses the defects the live debate identified:
transposed value/output addressing, swapped H/W usage, missing `-0.5` half-pixel
offset with truncating casts instead of `floorf`, edge clamping instead of zero
padding, double-applied attention weight, O(levels²) offset recomputation, and
uncoalesced per-thread gathers.
