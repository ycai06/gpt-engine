# Extending the FlashAttention training sweep to 4,096 positions

The [December 14 results](FLASH.md) show median graph-replay throughput of 646k targets/s for custom Triton attention and 586k for PyTorch SDPA at 512 positions. The 1,024–4,096 results in that report measure attention in isolation. This extension measures the entire optimizer update, including the input pipeline, attention, MLP, loss, backward and fused AdamW.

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
