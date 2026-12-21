# GPT Engine

**Which training setup reaches the same validation loss first?** This project follows an 891,648-parameter byte-level Transformer from a single prediction through backpropagation, custom CUDA kernels and a timed training experiment on one RTX 5080.

## Joint FlashAttention backward on the RTX 5080

[648 matched training runs](reports/JOINT.md) compared packed BF16 attention across three model sizes and three sequence lengths. The new kernel beat PyTorch SDPA in **194 of 216 pairs**, with median speedups of **1.011× to 1.041×** across the nine shapes. It reproduced every logged loss from the previous custom kernel. Against SDPA, four pairs finished more than 0.01 nats per byte worse and six finished that much better.

![Training speedups by shape and seed](reports/joint.svg)

[Tensor Layout Lab](reports/LAYOUT_PROOF.md) exposed an offset overflow in masked lanes. The new guard covers padded tiles. [Offline checks and RTX 5080 commands](REPRODUCE.md#joint-backward-and-tensor-layout-lab) cover addresses, causal masks, backward ownership and deliberate mutations.

## Earlier BF16 training and packed attention

In [504 training runs](reports/MIXED.md), the custom BF16 path finished faster than custom FP32 in all 81 matched precision pairs. Median speedups ranged from **1.61× to 2.72×** across model sizes and lengths. Three pairs finished more than 0.01 nats per byte worse with BF16.

![Matched BF16 speedups by model and training length](reports/mixed-speed.svg)

The packed kernel reads the projection in place. At the sampled checkpoints it preserved the custom BF16 losses while increasing median throughput by 4–8%. Packed SDPA won 24 of 45 head-to-head trials. Both backends are available with CUDA PyTorch, Triton and compatible hardware.

```sh
python -m engine.train --backend flash-packed --bf16 --fused-adamw --cuda-graph --checkpoint runs/packed.pt
python -m engine.train --backend sdpa-packed --bf16 --fused-adamw --cuda-graph --checkpoint runs/sdpa-packed.pt
```

## Custom FP32 FlashAttention on the RTX 5080

[Kernel profiles and scaling results](reports/FLASH.md) cover 306 complete training runs from 924K to 6.58M parameters. With CUDA graph replay at 512 bytes, the [custom Triton backend](engine/flash.py) reached **646k targets/s** versus **586k for PyTorch SDPA** by median throughput. SDPA led at shorter lengths and in eager training.

The [long-context extension](reports/FLASH-LONG.md) ran 36 matched pairs at 1,024, 2,048 and 4,096 positions. At 4,096, Triton reached **426k targets/s** versus **340k** for SDPA with CUDA graphs, a 25.3% paired median gain. The report includes eager results, memory, validation loss and raw evidence.

![Per-seed training throughput across backends and sequence lengths](reports/flash-graph.svg)

Run the custom training path with CUDA PyTorch, Triton and Python development headers installed. The first run downloads the corpus if needed.

```sh
python -m engine.train --backend flash --fused-adamw --cuda-graph --checkpoint runs/flash.pt
```

## Original time-to-loss study

In 16 short training runs, **batch 8 with FP32 reached the target first on all four seeds**. Batch 32 processed more bytes per second in a separate throughput test. Each optimizer update also consumed four times as much text. The choice depends on what you measure.

[Replay 11 loss targets](reports/TIME_TO_LOSS.md#does-the-target-change-who-wins) with `python3 -m engine.sensitivity reports/time-to-loss.jsonl`. At loss 3.8, the two FP32 batch sizes split the four seeds evenly.

![Each dot shows one run. Batch 8 FP32 had the lowest median at 0.727 seconds, followed by batch 8 BF16 at 0.806, batch 32 FP32 at 0.942 and batch 32 BF16 at 1.011.](reports/time-to-loss.svg)

[Walk through one update](WALKTHROUGH.md) · [Inspect the timed trials](reports/TIME_TO_LOSS.md) · [Compare CUDA kernels](reports/TRAINING.md) · [Run the experiments](REPRODUCE.md)

## Verify the evidence in a clean checkout

Python 3.11+ is enough for these checks. They read the committed measurements offline.

```sh
python3 -m engine.verify
python3 -m engine.verify_flash
python3 -m engine.verify_mixed
python3 -m unittest discover -s tests -p test_evidence.py
```

The [verifier](engine/verify.py) checks file digests, compares the 1,000-step loss curves with the logged validation checkpoints, recomputes throughput from five timings per configuration, and checks coverage and first crossings in the precision studies. These checks establish internal consistency. Independently measuring speed requires hardware.

## Try one step on a CPU

With PyTorch installed, run `python3 -m engine.walkthrough`. It uses the four bytes in **KING**, prints input and target IDs, and shows how one optimizer update changes loss. No downloads or GPU required after installation.

## Three questions, three experiments

| Question | Design | Observed result |
|---|---|---|
| [Can custom kernels follow the reference training trajectory?](reports/TRAINING.md) | Three 1,000-update runs on identical sampled data. Check forward values, parameter gradients and resumed training. | Final validation losses differed by less than 0.000005 nats per byte. |
| [Which implementation processes the most targets?](reports/benchmark/) | Twelve FP32 configurations, repeated updates on preloaded synthetic data. | Compiled PyTorch with graph replay led at 1.21M targets/s. The fastest custom configuration reached 854k. |
| [Does mixed precision help?](reports/PRECISION.md) | Four matched seeds at each of three batch and update budgets, plus the separate time-to-loss experiment. | BF16 reduced peak allocated memory. FP32 reached the chosen target sooner in this pilot. |

The training loop uses PyTorch embeddings, linear layers, loss and AdamW. The [CUDA forward](cuda/forward.cu) and [backward](cuda/backward.cu) implementations cover LayerNorm, causal attention and GELU. The [Python bridge](engine/ops.py) validates tensor storage and launches on the active CUDA stream. The original precision pilot used the reference PyTorch path.

## Scope

One desktop GPU, small byte-level Transformers, and one contiguous Shakespeare split. Validation windows are reused and the target was selected after exploratory runs. This is a systems exercise with AI-assisted development. It does not establish a universal batch size, text quality, or speedup. The corpus and model weights are excluded from this repository.

## License

MIT, see [LICENSE](LICENSE).
