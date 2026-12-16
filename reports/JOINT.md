# Can packed FlashAttention beat SDPA without a quality loss?

**The speed advantage held across all nine shape medians. A per-run quality guarantee did not.** On a shared RTX 5080 the new joint backward kernel won 194 of 216 paired training runs against packed PyTorch SDPA. Four runs ended more than 0.01 nats per byte worse and six more than 0.01 better. The previous custom kernel provides a tighter numerical control. Joint reproduced all 2,592 logged training and sampled validation loss pairs and all 216 final full-split losses exactly.

![Training speedups for all 216 pairs. Each row shows 24 seed comparisons.](joint.svg)

## Training results

Each row summarizes 24 same-seed comparisons. Speedup is baseline training seconds divided by joint training seconds, calculated within each pair before taking the median. Positive loss differences mean higher loss for joint. The final column compares joint against the earlier packed Triton kernel.

| Width × layers | Length | Wins vs SDPA | Speedup vs SDPA | Median loss difference vs SDPA | Speedup vs previous |
|---|---:|---:|---:|---:|---:|
| 128 × 4 | 256 | 15/24 | 1.0113× | +0.000215 | 1.0204× |
| 128 × 4 | 512 | 17/24 | 1.0192× | +0.000054 | 1.0437× |
| 128 × 4 | 1024 | 22/24 | 1.0265× | +0.000291 | 1.0927× |
| 256 × 8 | 256 | 24/24 | 1.0247× | -0.000681 | 1.0121× |
| 256 × 8 | 512 | 22/24 | 1.0175× | +0.001994 | 1.0206× |
| 256 × 8 | 1024 | 24/24 | 1.0407× | -0.000072 | 1.0513× |
| 384 × 8 | 256 | 22/24 | 1.0129× | +0.000474 | 1.0103× |
| 384 × 8 | 512 | 24/24 | 1.0184× | -0.000235 | 1.0202× |
| 384 × 8 | 1024 | 24/24 | 1.0245× | +0.000099 | 1.0376× |

The smallest model at 256 tokens won only 15/24 pairs. Across all shapes, removing the first 1,000 updates still gave nine positive median gains and 191/216 wins. Against the previous custom implementation, joint won 198/216 full runs. No trials were discarded for slow timing.

The geometric mean speedup over SDPA was **1.02083×** with a 95% bootstrap interval of 1.01860–1.02297×. The mean full-loss difference was −0.000094 nats per byte with an interval of −0.000796 to +0.000573. The [bootstrap](../engine/joint_uncertainty.py) draws 24 seeds with replacement 10,000 times, retaining all nine paired shapes together per seed. It uses the 2.5th and 97.5th percentiles of the mean log ratio and mean loss difference, exponentiating the timing result. These intervals describe seed variation on this workload. They cannot rule out machine drift, effects on other corpora or individual regressions. The 0.01 threshold is a diagnostic for large gaps. It was not a preregistered equivalence margin.

### How the runs were matched

The [648 trials](joint-main.jsonl) use seeds 7400–7423, three backends and nine shapes. Every ordering of the three backends occurs four times per shape. Each model trains for 12,000 AdamW updates with identical initialization and sampled windows per seed and shape. Each update has 2,048 next-byte targets, with batch sizes 8, 4 and 2. The model uses 32 channels per head and a fixed 1,024-position table. Training uses BF16 autocast, FP32 master weights, fused AdamW and CUDA graphs. The timed loop includes batch sampling, warmup and graph capture. It excludes validation, GPU telemetry and model construction. The highest sampled temperature was 72 °C. Other local workloads could affect timings.

Every 1,000 updates the runner records the last training loss and evaluates 16 fixed batches of 8 × 256 targets. Final validation uses the FP32 reference path and [all 568,302 targets](../engine/validation_audit.py) of the held-out Shakespeare split, weighting the short final window by its target count. Equality of the recorded scalar losses does not establish equality of all intermediate weights. All comparisons use the same training budget. This study does not measure time to a fixed loss.

### Quality follow-up

The [92 additional trials](joint-followup.jsonl) use a cuBLAS workspace setting of `:4096:8`. The ten original absolute gaps above 0.01 ranged from −0.018185 to +0.011986. Holding the original joint result fixed, we repeated SDPA once with deterministic algorithms disabled and once enabled. Seven gaps still crossed the threshold on the ordinary repeat and five on the deterministic repeat. At width 384, length 256, seed 7402 the +0.010394 regression persisted across both repeats. Selecting extremes makes this a diagnostic sample.

Separately, both backends used deterministic algorithms on fresh seeds 7500–7503, alternating run order. Joint won 36/36 pairs, with median speedup **1.05115×**. Full-loss differences ranged from −0.010585 to +0.007523 with a median of −0.000408. This is a different SDPA configuration and a smaller sample. We kept these results separate from the default-backend estimate.

## What changed in the kernel

[FlashAttention-2](https://arxiv.org/abs/2307.08691) and the [Triton fused attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) describe tiled attention and work partitioning. In [this implementation](../engine/flash.py), tile p of N scans N−p query tiles for the key/value gradients and p+1 key tiles for the query gradient. Putting both traversals in one program gives N+1 tile visits for every owner. The key/value pass computes scores in key-by-query order to avoid transposing two intermediate matrices. The kernel uses four warps and three stages. Delta remains a separate reduction. Only contiguous packed BF16 with 32 channels per head selects this path. The previous two-launch backward remains for other supported layouts and dtypes.

The [launch sweep](launch-sweep.jsonl) explored the separate forward, Delta, query and key/value kernels. Each candidate had to overwrite NaN-filled destinations and exactly reproduce its reference before timing. Of 468 configurations, 441 passed. All 27 rejections changed the Delta reduction numerically. Each accepted configuration has 21 shuffled samples of 128 launches. This sweep is exploratory and does not establish that the chosen joint schedule is optimal.

### Operator measurements

The [training shapes](attention-race.jsonl) and [18 additional tail shapes](attention-tails.jsonl) each use one fixed random BF16 input and upstream gradient per shape. Timings cover packed forward plus backward including output layout handling. CUDA events measure 128 warm graph replays per sample, across 101 shuffled rounds. Median graph time favored joint over both alternatives on all 27 shapes. The median of the nine per-shape SDPA/joint ratios was **1.194×** with a range of 1.154–1.362×. For tails it was 1.315×. Batch size is floor(2048 / length), so 1,025 uses batch one and 1,023 uses batch two. Compare backends within a shape. Operator speedups do not predict whole-model gains directly.

Joint and previous custom outputs and packed gradients matched exactly for these inputs. Maximum relative L2 differences from SDPA were 0.001584 for output and 0.002620 for gradient across the two sets. These BF16 comparisons are distinct from the FP32 stride test.

## From a wrong stride to a reproducible test

The [December 11 experiment](https://github.com/ycai06/tensor-layout-lab/blob/ec2be261e609f02112d609866519f6f7f7571eb8/research/attention_gradients.py) changes the key token stride from 3HD to HD. At four heads of width 32 the second key begins at element 512. The faulty view reads element 256, still in bounds. A one-token sequence hides the error.

The [CPU replay](stride-cpu.json) uses FP64 PyTorch. The [GPU replay](stride-gpu.json) compares the packed and separate custom FP32 paths with the same CPU reference across 12 lengths from 1 through 513. For the mutation it copies the safe, incorrectly strided key view into a contiguous tensor before calling separate attention. Autograd propagates through that view back to the projection. Every length above one exposed both output and gradient changes. At 17 tokens the faulty output error reached 2.436. Correct maximum absolute errors across all lengths were 6.90×10⁻⁷ for output and 3.48×10⁻⁸ for gradient, rounded upward. The one-token gradient residual exceeded our initial absolute tolerance of 10⁻⁸, so the replay uses 10⁻⁷ for gradients and retains the raw errors.

- [Tensor Layout Lab](LAYOUT_PROOF.md) proved 1,415 obligations on a suite including 56 launch configurations and found witnesses for all 18 negative controls. Replaying all 1,433 cases checked the saved queries independently. The signed offset bound now covers masked lanes on padded tiles.
- The [source audit](FLASH_SOURCE.md) rejected 94 targeted mutations and 994 generated variants. The [concrete traversal checker](FLASH_OWNERSHIP.md) checked 412 configurations for address agreement, causal coverage and exclusive gradient ownership.
- These checks relate source expressions to arithmetic models. They do not verify the compiler, emitted instructions or floating-point convergence.

## Reproduction and remaining work

[Commands and software pins](../REPRODUCE.md#joint-backward-and-tensor-layout-lab) cover local offline checks, solver replay and GPU runs. The study loads the original kernel and graph warmup from [02afaf2](https://github.com/ycai06/gpt-engine/commit/02afaf26fd34e36753cfeef7d41b23d91e97dcb6). The regular trainer retains the newer side-stream warmup.

Proposed experiments include an independent corpus, longer training, a dedicated GPU with controlled clocks and a prospective quality margin. The nine training shapes do not establish a speed advantage for eager execution, other head widths or longer contexts.

### Checking the updated graph warmup

While the main trials were running, the upstream trainer moved warmup to the CUDA graph capture stream. We kept the earlier warmup for the main study and follow-up. We then ran the current implementation on [seed 7400](joint-current.jsonl), the first study seed, and [seed 7402](joint-7402.jsonl), selected because of the persistent regression. Each replication starts at the first backend ordering in the schedule. The last legacy trial for seed 7400 ran after a restart when another process temporarily exhausted GPU memory. Only complete trials enter the logs.

These replications are separate from the 24-seed estimates. In particular, the +0.010394 loss gap at width 384 and length 256 persisted on seed 7402. Its final joint loss was unchanged by the warmup change. The earlier custom backward also had that loss in the main study. Switching back to it would not have resolved this case.

With the current warmup, joint beat SDPA in 7/9 pairs on each seed. Median ratios were 1.01852× and 1.02272× respectively. All 18 joint runs matched the original joint run and the corresponding new legacy run at every logged loss and full evaluation. The [CUDA tests](../tests/test_joint_cuda.py) also matched packed and separate BF16 outputs and gradients at 17 lengths and found zero gradients outside the active batch, head and causal prefix.
