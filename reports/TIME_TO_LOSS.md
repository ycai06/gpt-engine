# How long does learning take?

The [exploratory sweep](PRECISION.md) suggested a gap between throughput and validation loss. It informed a target of 3.0 nats per byte. A second experiment used fresh training seeds 2030–2033, the same validation sample, and the first observed crossing at ten-step intervals. This is an exploratory follow-up with a fixed threshold, not a blind test set.

![Per-seed time to validation loss 3.0](time-to-loss.svg)

| Batch | Precision | Reached | Median updates | Median seconds including validation | Median training seconds |
|---:|---|---:|---:|---:|---:|
| 8 | FP32 | 4/4 | 90 | 0.727 | 0.531 |
| 8 | BF16 | 4/4 | 90 | 0.806 | 0.610 |
| 32 | FP32 | 4/4 | 80 | 0.942 | 0.759 |
| 32 | BF16 | 4/4 | 80 | 1.011 | 0.831 |

At the median step count, batch 8 consumed 92,160 targets and batch 32 consumed 327,680. Batch 8 in FP32 was first on each seed. The margin over BF16 was only about seven milliseconds on one seed. Avoid extrapolating these short, noisy trials to large training jobs.

## Measurement boundaries

- The [runner](../engine/time_to_loss.py) cycles the four configurations through each execution position across seeds. Five disposable warmup updates prime each configuration. Each measured trial initializes a new model and optimizer.
- Wall time starts after initialization and GPU synchronization. It includes sampling, transfers, training and 16 fixed validation batches per check. Training-only seconds exclude validation. Neither measure includes corpus download, model construction, compilation or saving checkpoints.
- The reference model uses the same AdamW settings and 128-byte windows throughout. BF16 uses autocast for the forward pass and loss. Validation always uses FP32. Sampling and validation differ from the preloaded throughput timer, so dividing tokens by that rate would misestimate end-to-end time.
- The first observation at or below the target ends a run. The true crossing could be earlier. The cap is 200 updates. All 16 runs reached the target. A missed target would be recorded and the verifier would flag it.

## Reproduce

```sh
python3 -m engine.time_to_loss reports/time-to-loss.jsonl
python3 -m engine.plot_runs
# Fresh collection on a compatible CUDA GPU with BF16 support
.venv/bin/python -m engine.time_to_loss runs-new.jsonl --collect
```

The [raw file](time-to-loss.jsonl) includes hardware metadata, every validation observation and cumulative elapsed time. The plot command regenerates the tracked SVG from those observations.
