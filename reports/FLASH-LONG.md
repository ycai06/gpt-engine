# Extending the FlashAttention training sweep to 4,096 positions

The [December 14 results](FLASH.md) show median graph-replay throughput of 646k targets/s for custom Triton attention and 586k for PyTorch SDPA at 512 positions. The 1,024–4,096 results in that report measure attention in isolation. This extension measures the entire optimizer update, including the input pipeline, attention, MLP, loss, backward and fused AdamW.

## December 15 RTX 5080 results

The [measurement revision](https://github.com/ycai06/gpt-engine/commit/b71a9fe) predates integration with the BF16 and packed-attention branch. The study completed 36 matched pairs across both execution modes, all three lengths and seeds 5080–5085. Each trial trained for 10,000 updates. The table reports medians. Speed ratios and loss differences are calculated within each seed before taking the median. Loss deltas are Triton minus SDPA, in nats per byte.

| Mode | Length | Pairs | Flash targets/s | SDPA targets/s | Flash/SDPA ratio | Peak allocated MiB (Flash / SDPA) | Δ 128-position loss | Δ training-length loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| graph | 1,024 | 6 | 997,354 | 875,305 | 1.142× | 237.49 / 229.50 | 0.00000 | +0.00000 |
| graph | 2,048 | 6 | 681,284 | 560,988 | 1.215× | 237.50 / 229.50 | +0.00128 | +0.00091 |
| graph | 4,096 | 6 | 425,594 | 339,518 | 1.253× | 237.51 / 229.52 | +0.00051 | +0.00211 |
| eager | 1,024 | 6 | 736,814 | 740,161 | 1.003× | 237.43 / 229.43 | 0.00000 | +0.00000 |
| eager | 2,048 | 6 | 578,262 | 534,005 | 1.083× | 237.44 / 229.44 | +0.00091 | +0.00073 |
| eager | 4,096 | 6 | 407,501 | 330,674 | 1.232× | 237.45 / 229.45 | +0.00154 | -0.00061 |

With graph replay, Triton won all six pairs at each length. At 4,096 positions, the median paired gain was 25.3%. Under eager execution, Triton won four of six pairs at 1,024 positions and all six at both longer lengths. The largest individual training-length validation difference across the 36 pairs was 0.01554 nats per byte.

At the fixed 4,096-target update size, the median peak allocated training memory was about 237.5 MiB for Triton and 229.5 MiB for SDPA. The end-to-end result includes embeddings, activations, optimizer state and workspaces. At 4,096 positions, median reserved training memory was 394 vs 358 MiB in graph mode and 256 vs 256 MiB in eager mode. The isolated attention memory measurements in the earlier report use a different boundary.

The first multi-trial graph pilot retained 65 MiB of allocations across trials. Those measurements are excluded. After adding workspace cleanup, every selected trial began with zero bytes of live PyTorch allocations. The GPU guard also interrupted several sessions when sampled desktop load exceeded 25% SM utilization. For each seed, length and execution mode, the result uses the first complete pair in a single accepted session. Missing pairs were rerun with the same model, budget and backend order. Pairs came from multiple sessions on the same RTX 5080.

A fresh 512-position graph control with the 4,096-target update budget finished all six seed pairs. Triton reached 1,338,547 targets/s versus 1,217,169 for SDPA, a 10.0% paired median gain. The earlier 512-position experiment used batch 2 and a 512-entry position table. The new control uses batch 8 and a 4,096-entry table. The old and new absolute rates reflect different workloads and sessions. In the fresh eager control at 512 positions, Triton was slower, with a 0.875× median paired rate.

A separate 4,096-position graph repeat finished seeds 5080–5083 before the desktop load guard stopped seed 5084. Its median paired speedup was 25.3%, with ratios from 1.250× to 1.253×. Triton validation losses exactly repeated for those four seeds. SDPA's training-length validation losses changed by up to 0.00596 nats per byte between runs. The repeated observations are separate from the primary table.

**Verified on CUDA.** The eight-update graph smoke completed both backends at all three lengths. All five existing FlashAttention tests passed. The opt-in CUDA graph test passed all six backend and length subcases, comparing eight graph and eager updates at each shape. With CUDA hidden, 23 tests passed and 12 skipped. The long-context dense reference backend was outside these timed comparisons.

[Download the raw evidence bundle](flash-long-evidence.zip) for the source manifest, logs, checksums and replay instructions. GPU UUID and process identifiers are anonymized consistently across the bundle.

## Protocol

| Variable | Setting for the primary RTX 5080 sweep |
|---|---|
| Training length | 1,024, 2,048 and 4,096 |
| Batch size | 4, 2 and 1 respectively |
| Model | Four layers, width 128, four heads, the same 4,096-entry positional embedding table at every length |
| Update budget | 4,096 targets per update. Default 10,000 updates, or 40.96M targets per trial |
| Optimizer | Fused AdamW, learning rate 0.0003 |
| Precision | FP32, TF32 disabled for matmul |
| Backends | Custom Triton attention and PyTorch SDPA with default kernel dispatch |
| Seed matching | Same initialization and training batch RNG within each length and seed. Rotate length order across seeds and alternate backend order within each length |
| Validation | Fixed windows from the existing held-out split, scored by SDPA for both arms. Common 128-position loss plus optional training-length loss |

The December 14 table uses 1,024 targets per update and a smaller position table. To collect a comparable 512-position control, replace `--long-context` with `--lengths 512 1024 2048 4096`. At each length, only the positions used in that training window receive gradients from the data. Equal target counts still sample different numbers of training windows.

The full run scores each model on the same 16 batches of 128-byte windows, totaling 65,536 sampled next-byte targets per evaluation. Windows may overlap. The optional second evaluation averages loss over every position in windows of the training length. Both scores measure next-byte prediction in nats per byte. Demonstrating long-range recall would require a task that depends on distant context.

Training time includes sampling, host-to-device transfers, first-use compilation, three warmup updates in graph mode, graph capture and synchronized updates. It excludes model creation, validation and GPU telemetry. The report's default time-to-target metric uses the first logged common-window loss at or below 1.9. The full run checks every 500 updates. The reporter gives a median time only if every included seed reaches that threshold for the backend.

Before each trial the runner synchronizes, collects unreachable Python objects, clears PyTorch's per-stream cuBLAS workspaces and empties its allocator cache. This cleanup is outside timing. Trial start records include allocated and reserved bytes. A rise greater than 1 MiB in allocated bytes compared with the first trial stops the sweep. [PyTorch CUDA workspace documentation](https://docs.pytorch.org/docs/2.11/notes/cuda.html#cublas-workspaces)

The log records cumulative peaks for PyTorch allocated and reserved bytes separately for training and validation. Validation can leave memory reserved when training resumes. NVIDIA's GPU-wide readings are snapshots taken after each synchronized training interval and after validation. Brief activity between samples can escape detection.

Use `--exclusive-compute` to reject foreign compute PIDs. Add `--allow-pid PID` to permit a known idle client. The optional `--max-other-sm` limit also applies to allowed clients. It checks numeric per-process samples and skips unavailable readings marked `-`. The GPU-wide temperature, power, utilization and free-memory queries require numeric readings. Record any competing workloads.

The wall-time budget covers the entire sweep. The runner checks the deadline before admitting updates and trials. Compilation, CUDA work in flight and validation may finish after the deadline. It checks temperature and competing processes before trials and at logged intervals. Each run creates a fresh output file and flushes every row. Keep partial logs and choose a new path on retry.

## RTX 5080 commands

Set up the CUDA environment in [REPRODUCE.md](../REPRODUCE.md). Run the commands below from the repository root. Use a fresh output path each time. `--device 0` selects the first visible CUDA device and telemetry resolves that device by UUID.

```sh
mkdir -p runs
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv

# Exercise all six training combinations and graph replay.
.venv/bin/python -m engine.long_study runs/long-smoke.jsonl \
  --long-context --graph --seed 5080 --seeds 1 --steps 8 --minutes 15 \
  --eval-batches 2 --eval-at-training-length --log-every 4 \
  --memory-fraction 0.15 --min-free-mib 4500 --max-idle-util 25 \
  --idle-samples 3 --idle-wait 30 --exclusive-compute
```

A GPU guard or deadline can stop a run with a successful shell exit. Check the final record before starting the full sweep. The helper below expects one finished seed round for the smoke test and six for the full run. Run both blocks in the same shell.

```sh
check_sweep() {
  .venv/bin/python - "$1" "$2" <<'PY'
import json
import sys
from pathlib import Path

lines = Path(sys.argv[1]).read_text().splitlines()
last = json.loads(lines[-1]) if lines else {}
if last.get("event") != "finished" or last.get("seed_rounds") != int(sys.argv[2]):
    raise SystemExit(f"Incomplete sweep: {last.get('reason', 'missing or unexpected final record')}")
print(f"Finished {last['seed_rounds']} seed round(s)")
PY
}
check_sweep runs/long-smoke.jsonl 1
```

After a successful smoke check, collect the full trajectories.

```sh
# Collect matched training trajectories. Use an even seed count for backend order.
.venv/bin/python -m engine.long_study runs/long-graph.jsonl \
  --long-context --graph --seed 5080 --seeds 6 --targets 40960000 --minutes 240 \
  --eval-at-training-length --log-every 500 --memory-fraction 0.15 \
  --min-free-mib 4500 --max-idle-util 25 --idle-samples 3 --idle-wait 60 \
  --exclusive-compute

check_sweep runs/long-graph.jsonl 6
.venv/bin/python -m engine.study_report runs/long-graph.jsonl
```

To rerun only one matched pair, select its length with `--lengths`, set `--model-context 4096`, and use `--seed SEED --seeds 1`. Keep the original target budget and backend order.

For eager mode, omit `--graph`, keep the same seeds and other flags, and use a different file under similar background conditions. The smoke run checks execution and resource use. The reporter includes a length and seed only when every requested backend completes its update budget. After an interruption, lengths can have different seed sets and a file with no complete pairs produces no summary rows. Report the paired count per length and use shared seeds for cross-length comparisons.

## Tests

```sh
.venv/bin/python -m unittest discover -s tests -p test_long_study.py -v
.venv/bin/python -m unittest discover -s tests -p test_evidence.py -v
```

On an idle CUDA GPU, opt in to the eager-versus-graph parity test. It needs the CUDA PyTorch and Triton environment and uses synthetic batches.

```sh
RUN_LONG_CUDA=1 .venv/bin/python -m unittest discover -s tests -p test_long_study_cuda.py -v
```

The test compares eight updates per backend at each of the three lengths. It checks graph capture, step losses, AdamW step counters and final weights. Report skips separately from passes. These checks cover the training step. The timed corpus sweep measures throughput and validation loss.
