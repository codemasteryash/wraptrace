# demo-training-repo

A synthetic CPU-only training workload used as the WarpTrace demo target.

This repository is a **fixture**. The WarpTrace pipeline that investigates it is
real: it reads this repo, runs this script, parses its metrics, proposes a patch
and verifies the patch by re-running the script.

## Layout

```
train.py                    synthetic trainer (numpy + pyyaml only)
configs/train.yaml          current configuration
configs/train.baseline.yaml known-good configuration
runs/latest/metrics.json    written by train.py
```

## Running

```
python train.py --config configs/train.yaml
```

`WARTRACE_MAX_STEPS` bounds the run so benchmarks stay short.

## Known incident

Throughput regressed after `batch_size` was raised to 512 and `num_workers` was
set to 0. The loader now stalls the compute loop, so samples/sec drops even
though the model still trains.
