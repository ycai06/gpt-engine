# When does tiled attention help on an RTX 5080?

**With CUDA graph replay at 512 bytes, the custom kernel won all seven matched seeds against PyTorch SDPA.** At 256 bytes SDPA won six. With ordinary eager execution SDPA had the highest median throughput at every model size tested. The best configuration depends on both sequence length and how the training step is launched.

![Seven matched observations per row](flash-graph.svg)

## Fixed model, different sequence lengths

Median training targets per second, rounded to thousands. All columns use the same seven seeds (5080–5086), four layers, width 128 and 1,024 targets per update. Each row represents 10,000 updates per backend and seed.

| Training length | Batch | Eager reference | Eager custom | Eager SDPA | Graph reference | Graph custom | Graph SDPA | Graph custom wins vs SDPA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 8 | 155k | 171k | 203k | 794k | 813k | **816k** | 3/7 |
| 256 | 4 | 155k | 176k | 199k | 722k | 705k | **724k** | 1/7 |
| 512 | 2 | 155k | 173k | 198k | 604k | **646k** | 586k | 7/7 |

At 512 bytes the custom throughput advantage over SDPA ranged from 8.0% to 11.0% across paired seeds, with a median of 10.3%. At 128 bytes the custom path ranged from 3.5% slower to 17.9% faster. The short-length ranking is less consistent.

Graph capture and replay use the existing [training step](../engine/step.py) with capturable fused AdamW. The [graph log](flash-graph.jsonl) contains the seven complete rounds before a process termination during round eight. The [eager log](flash-lengths.jsonl) contains nine rounds. GPU availability changed between experiments. The graph comparison is descriptive, with execution modes collected in separate sessions.

The last graph round coincided with a jump in reported free memory from roughly 2 GiB to 12 GiB. Restricting the analysis to the first five seeds keeps the same winners at each length. At 512 bytes the custom path won all five comparisons with SDPA. The underlying change in GPU load was uncontrolled.

For the nine eager seeds, the custom model reached median validation losses of 1.760, 1.838 and 1.922 nats per byte after training at lengths 128, 256 and 512 respectively. All three evaluations used 128-byte windows. Shorter windows also increase the number of independently sampled windows per update. This test says little about long-context quality.

## Fixed training length, different model sizes

[Scaling records](flash-scaling.jsonl) use length 256, batch four for the rows below. Nine seeds per backend, 10.24 million targets per trial. Rates are medians in targets per second. Loss and time to loss use the custom backend.

| Width × layers | Parameters | Reference | Custom | SDPA | Final validation loss | Seconds to loss ≤1.9 |
|---|---:|---:|---:|---:|---:|---:|
| 128 × 4 | 924,416 | 155,387 | 167,485 | 197,520 | 1.8304 | 45.32 |
| 192 × 4 | 1,976,448 | 149,952 | 165,191 | 189,999 | 1.7266 | 31.01 |
| 256 × 4 | 3,421,696 | 151,507 | 166,739 | 192,823 | 1.6838 | **24.58** |
| 256 × 8 | 6,580,736 | 80,956 | 89,533 | 102,443 | **1.6211** | 34.54 |

The largest absolute difference in final validation loss between the custom and reference paths at training length 256 was 0.00190 nats per byte across the four sizes and nine seeds. Training trajectories can diverge as floating-point differences accumulate.

The four-layer 256-wide model reached 1.9 first by median training time. The eight-layer model achieved the lowest final loss. The target was selected after collection. Each seed crossed it, with 500-step observation intervals. Timing includes sampling, transfers, first-use compilation and optimizer updates. It excludes model initialization, validation and GPU telemetry.

The scaling file also contains 128- and 512-byte training runs evaluated on 256-byte windows. The 128-byte runs never trained the last 128 positional embeddings used in that evaluation. The reporter flags those observations. Use the separate common-window experiment above to compare lengths.

## Kernel design and profiling

The [Triton implementation](../engine/flash.py) partitions queries into tiles. It maintains a running row maximum, normalizer and weighted value sum as it visits causal key tiles. Backward reconstructs probabilities from saved log normalizers. Separate query and key/value traversals avoid atomic gradient accumulation. A reduction kernel computes the rowwise output-gradient inner product. No full sequence-by-sequence score matrix is stored. The design draws on [FlashAttention-2](https://arxiv.org/abs/2307.08691) and the [Triton fused attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html).

The [tile sweep](flash-tiles.jsonl) covers 180 configurations across five lengths, three passes, three tile sizes and four warp counts. Each sample averages 20 launches, with 15 shuffled rounds. At length 512, changing from 32 to 64 rows at four warps reduced median forward time from 39.12 to 25.75 µs, query backward from 63.95 to 41.06 µs and key/value backward from 73.83 to 55.91 µs. The tuned path uses 64 rows at head width 32 and lengths ≥512, otherwise 32. The sweep used eight batch-head pairs. Other shapes may favor different settings.

Three profiled updates at batch two, length 512 and width 128 produced these aggregate CUDA event durations.

| Profile | Forward ×12 | Backward ×24 | Fused row reduction ×12 | Peak allocated during timed updates |
|---|---:|---:|---:|---:|
| [Initial](flash-baseline.jsonl) | 468 µs | 1,660 µs | Separate PyTorch ops | 67.61 MiB |
| [Tuned](flash-tuned.jsonl) | 308 µs | 1,198 µs | 18 µs | 67.61 MiB |
| [Tuned repeat](flash-confirmed.jsonl) | 308 µs | 1,188 µs | 15 µs | 67.61 MiB |

The initial version used 32 rows everywhere and computed the reduction with a PyTorch product and sum. Their time is excluded from the initial kernel totals. During the same tuned sweep the reference peaked at 114.11 MiB and SDPA at 65.61 MiB. These figures measure PyTorch allocation, excluding driver and other processes. The short custom throughput sample fell from 305k to 187k targets/s across sessions despite lower kernel times. Short samples on a shared GPU are noisy. The longer trials above are a better guide to training throughput.

## How much memory does attention itself use?

[Isolated forward and backward measurements](flash-memory.jsonl) use one sequence, four heads of width 32 and FP32. The table gives peak incremental PyTorch allocation in MiB above the live inputs and upstream gradient after warmup. Outputs and query, key and value gradients count toward the peak.

| Length | Reference | Custom | SDPA |
|---:|---:|---:|---:|
| 512 | 16.75 | 1.02 | 1.77 |
| 1,024 | 66.00 | 2.03 | 3.53 |
| 2,048 | 262.00 | 4.06 | 7.06 |
| 4,096 | 1,044.00 | 8.13 | 14.13 |

The custom peak doubled with each doubling of sequence length. At 4,096 positions this is about 128× less incremental storage than the reference for this operation alone. The largest absolute difference between the custom path and the reference across all six lengths, outputs and input gradients was 0.00000215. The published GPT training runs used at most 512 positions. The [long-context extension](FLASH-LONG.md) specifies complete training sweeps at 1,024, 2,048 and 4,096 positions.

The memory experiment uses a separate allocator limit of 12.5%. The reference exceeded the 7.5% limit at length 4,096 on the first attempt. All three paths were rerun under the higher limit.

## Scope and reproduction

One shared RTX 5080, PyTorch 2.11.0+cu130, Triton 3.6.0, FP32 with TF32 disabled. The custom implementation supports contiguous CUDA tensors, causal self-attention, head widths 16/32/64/128 and first-order gradients. SDPA uses PyTorch's default dispatch. Comparing against SDPA does not identify which CUDA kernel it chose.

The split and SHA-256 come from [the corpus loader](../engine/data.py). Each trial resets the model and sampler seeds. Backend order rotates across seeds. Validation uses 16 fixed batches, 16,384 targets in total, on the reference model path. Samples are reused. The 512-position table explains the parameter count difference from the original 256-position GPT. The study measures a small byte model on one corpus.

Run these checks offline from the repository root with Python 3.11+.

```sh
python3 -m engine.verify
python3 -m engine.verify_flash
python3 -m engine.plot_flash --output /tmp/flash-graph.svg
python3 -m engine.study_report reports/flash-scaling.jsonl --target 1.9
python3 -m engine.study_report reports/flash-lengths.jsonl --first-seeds 7
python3 -m engine.study_report reports/flash-graph.jsonl
```

For new GPU measurements, activate the CUDA PyTorch environment described in [REPRODUCE.md](../REPRODUCE.md). Install matching Python development headers, Triton and a C compiler. The profiler requires CUDA activity collection through CUPTI. Use fresh output names. The long runner logs progress every 500 updates, checks GPU 0 with nvidia-smi and limits PyTorch's caching allocator to 7.5% of device memory. The minutes argument caps each experiment. Slow systems may finish fewer seeds.

```sh
mkdir -p runs
python -m unittest discover -s tests -p test_flash.py
python -m engine.attention_memory runs/memory.jsonl
python -m engine.scaling runs/profile.jsonl --traces runs/traces
for t in 128 256 512 1024 2048; do
  python -m engine.tune_flash "runs/tiles-$t.jsonl" --length "$t"
done
python -m engine.long_study runs/sizes.jsonl --eval-length 256 --seeds 9 --minutes 280
python -m engine.long_study runs/windows.jsonl --length-sweep --seeds 9 --minutes 96
python -m engine.long_study runs/replay.jsonl --length-sweep --graph --seeds 7 --minutes 30
```

The short profiling command runs five warmup updates, then five CUDA event measurements of five updates apiece on preloaded batches. Three additional updates generate each trace at length 512. Timings from that command and the long training loop use different boundaries.

## Repeatability checks

A separate run of the final graph runner reproduced all 27 validation measurements for seed 5080 through step 1,500 across the three lengths and three backends. A second complete memory sweep reproduced the recorded allocations and maximum errors exactly. The repeated short profile started with 13.88 GB free against 2.02 GB for the first tuned profile. Custom throughput moved from 187k to 257k targets/s while the isolated kernel totals and peak allocations changed little.
