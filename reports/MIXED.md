# When does BF16 help on the RTX 5080?

**BF16 finished all 81 matched custom-attention trials faster than FP32.** Across the nine model and sequence combinations, median speedups ranged from 1.61× to 2.72×. Validation loss moved in both directions. Three pairs had a regression larger than 0.01 nats per byte.

![Each dot represents a seed. The white bar is the median ratio of FP32 time to BF16 time.](mixed-speed.svg)

## Precision and training time

The [precision sweep](mixed-main.jsonl) includes 324 runs. Each of nine seeds trained three models at three sequence lengths with two precisions and two attention implementations. Every run trained for 12,000 updates of 2,048 byte targets, or 24,576,000 targets. Validation used the same FP32 reference implementation, even when training used BF16.

| Parameters | Length | FP32 seconds | BF16 seconds | Speedup | Median loss change | Largest absolute change |
|---:|---:|---:|---:|---:|---:|---:|
| 0.99M | 256 | 25.13 | 15.54 | 1.61× | +0.00029 | 0.00288 |
| 0.99M | 512 | 29.28 | 16.55 | 1.77× | −0.00023 | 0.00190 |
| 0.99M | 1,024 | 38.88 | 18.19 | 2.14× | −0.00049 | 0.00337 |
| 6.71M | 256 | 89.69 | 44.77 | 1.99× | +0.00058 | 0.00660 |
| 6.71M | 512 | 100.32 | 46.95 | 2.14× | −0.00111 | 0.01474 |
| 6.71M | 1,024 | 128.25 | 51.67 | 2.48× | −0.00099 | 0.00676 |
| 14.79M | 256 | 156.87 | 66.89 | 2.34× | +0.00065 | 0.01537 |
| 14.79M | 512 | 168.16 | 70.42 | 2.41× | +0.00071 | 0.00376 |
| 14.79M | 1,024 | 205.90 | 75.79 | 2.72× | −0.00050 | 0.02184 |

All table rows use the custom backend. Seconds are column medians. Speedup is the median of paired time ratios. Loss changes are BF16 minus FP32 at the final update, so lower is better. BF16 finished with lower validation loss in 39 pairs and higher loss in 42. These observations cannot establish equivalent quality.

Time to a particular loss can tell a different story. At 0.99M parameters and length 256, the first observed crossing of 1.8 took a median 9.0 seconds with BF16 and 14.7 with FP32. At length 1,024 only three of nine seeds reached it in each precision. The reporter withholds the median if any seed misses. This threshold was examined after collection.

## Did the largest regressions survive broader evaluation?

The [follow-up](mixed-audit.jsonl) replays the three custom pairs with a sampled regression above 0.01 and adds seed 6300 for the same three shapes. The [evaluator](../engine/validation_audit.py) predicts each of the 568,302 next bytes in the validation partition once, resetting context every 256 bytes. It weights the final short window by its target count. Values are BF16 minus FP32 loss.

| Width | Length | Selected seed | Sampled change | Full partition | Full partition at seed 6300 |
|---:|---:|---:|---:|---:|---:|
| 384 | 1,024 | 6103 | +0.021842 | +0.009042 | −0.009252 |
| 256 | 512 | 6104 | +0.014743 | +0.011784 | −0.000358 |
| 384 | 256 | 6107 | +0.015369 | +0.012338 | +0.002253 |

All three flagged regressions stayed positive on the full partition. At the fresh seed, two changed sign and the third shrank. These shapes were selected after inspecting the results, and the full partition contains the sampled data. This follow-up checks sensitivity to window selection and seed. It provides no independent test-set estimate.

## Does packing help?

The [layout sweep](mixed-packed.jsonl) uses five fresh seeds (6200–6204) and BF16 for all 180 runs. Packing won **45 of 45** custom-backend comparisons. At all 540 logged checkpoints the packed and conventional custom paths reported identical last-batch training loss and validation loss. This check does not cover every optimizer update or prove identical weights.

| Width | Length | Custom packed vs conventional custom | Custom packed vs packed SDPA | Wins vs packed SDPA |
|---:|---:|---:|---:|---:|
| 128 | 256 | +7.1% | −2.0% | 2/5 |
| 128 | 512 | +4.8% | −4.6% | 0/5 |
| 128 | 1,024 | +3.7% | −7.1% | 0/5 |
| 256 | 256 | +6.5% | +1.0% | 4/5 |
| 256 | 512 | +7.6% | +2.1% | 5/5 |
| 256 | 1,024 | +4.1% | −1.3% | 2/5 |
| 384 | 256 | +4.9% | +0.4% | 4/5 |
| 384 | 512 | +5.6% | +0.04% | 4/5 |
| 384 | 1,024 | +4.8% | −1.8% | 0/5 |

Percentages show median paired changes in throughput. Packing SDPA also improved training speed in 44 of 45 pairs. Only 15 of those SDPA pairs matched at every recorded loss checkpoint. PyTorch controls its own kernel dispatch, so a stride change can affect the comparison. Small differences near zero deserve particular caution on a shared desktop.

## What changed in the engine?

[TrainingStep](../engine/step.py) uses CUDA autocast for the forward pass and loss. Weights and optimizer state remain FP32. The [Triton implementation](../engine/flash.py) accepts BF16 inputs, keeps online normalization and reductions in FP32, and casts probabilities and score derivatives for BF16 dot products. The standalone training command records precision in checkpoints and rejects incompatible resume requests.

The packed custom path reads the projection directly as a batch × time × 3 × heads × head-width tensor. It emits output in projection order and writes all three gradients into one allocation. The packed SDPA path passes strided views into PyTorch. Both provide alternatives to copying each head-major input into contiguous storage.

See the [Triton attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) and [PyTorch autocast reference](https://docs.pytorch.org/docs/stable/amp.html) for background.

## Measurement boundaries

- The [runner](../engine/mixed_study.py) uses FP32 master weights, fused AdamW at 0.0003, CUDA graph replay, TF32 disabled and one shared RTX 5080. Widths 128, 256 and 384 use four, eight and eight blocks respectively. Head width is 32 and the learned position table contains 1,024 entries.
- Seeds 6100–6108 determine initialization and sampling. Configuration order rotates across seeds. Timing includes CPU sampling, transfers, actual warmup updates, graph capture, first-use compilation and the final synchronization every 1,000 steps. It excludes construction, validation, logging and telemetry. Excluding the first interval preserved all 81 custom BF16 wins.
- Every 1,000 updates, validation evaluates 16 fixed batches of eight 256-byte windows sampled with seed 350. These reused windows measure short-context prediction. Changing training length also changes batch size. The experiment cannot isolate a long-context quality effect.
- GPU load varied. The recorded peak is PyTorch allocation during training, including graph setup. Every precision trial peaked in its first interval. These peaks do not measure steady-state memory savings. BF16 changes the entire autocast path, including library dispatch and the custom tile size at length 256.
- The [earlier pilot](TIME_TO_LOSS.md) used smaller update budgets, a different timer, eager reference training and a different target. Its result applies to that setup. All comparisons here are within a sweep.

## Release replay

The precision sweep split the projection before reshaping the heads. The layout study and release reshape before unbinding. The release also saves the complete packed projection for backward so that autograd hooks can safely copy it. To check these changes, the [precision replay](mixed-replay-main.jsonl) and [layout replay](mixed-replay-packed.jsonl) reran the first seed in each study for 2,000 updates across all 36 configurations per study.

Every logged loss matched for the custom paths at both 1,000 and 2,000 steps. For SDPA, 98 of 144 logged scalar values differed across the two replays. The largest validation gap was 0.02360 at width 256 and length 1,024 in BF16 at seed 6100. The original studies did not force deterministic algorithms. The release replay checks sampled losses, not timing or exact weight equality.

A [targeted repeatability check](mixed-determinism.jsonl) ran that seed and shape four times per setting with a fixed cuBLAS workspace configuration. The table gives the range of final validation loss across four 2,000-update runs. The setting is PyTorch's deterministic algorithms switch.

| BF16 backend | Disabled | Enabled |
|---|---:|---:|
| Custom | 0 | 0 |
| SDPA | 0.013995 | 0 |
| Packed SDPA | 0.026351 | 0 |

Each SDPA layout produced four distinct final validation losses with the switch disabled. Enabling it removed the observed spread within each layout. This is one selected case on one software and hardware stack. The checkpointed training CLI already requests deterministic algorithms. The timing studies deliberately leave that setting at the PyTorch default.

## Reproduction

Use Python 3.11+ for offline summaries. For new measurements, use the [CUDA environment](../REPRODUCE.md) with BF16 support, Triton 3.6.0, PyTorch 2.11.0+cu130 and matching Python headers. The GPU runner assumes the first physical GPU for nvidia-smi telemetry.

```sh
python3 -m engine.verify_mixed
python3 -m engine.mixed_report reports/mixed-main.jsonl --expected-seeds 9 --target 1.8
python3 -m engine.mixed_report reports/mixed-packed.jsonl --expected-seeds 5
python3 -m engine.plot_mixed --output /tmp/mixed-speed.svg
```

For a new study, use fresh paths. The time limit is checked at boundaries of 1,000 updates. Add `--resume` to skip complete trials and restart a partially finished trial. The seed count is the desired total. Use one writer per file. The checkpointed `engine.train` command uses different timing and validation settings.

```sh
mkdir -p runs
python -m engine.mixed_study runs/precision.jsonl --minutes 480 --seeds 9
python -m engine.mixed_study runs/layout.jsonl --packed --start 6200 --minutes 180 --seeds 5
python -m engine.validation_audit runs/validation.jsonl --input runs/precision.jsonl --controls 1
python -m engine.mixed_study runs/replay-main.jsonl --minutes 15 --steps 2000 --seeds 1
python -m engine.mixed_study runs/replay-packed.jsonl --minutes 10 --steps 2000 --seeds 1 --packed --start 6200
python -m engine.repeatability runs/determinism.jsonl
```
