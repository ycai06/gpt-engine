# Does lower precision help a small GPT?

Four matched pairs of Shakespeare training runs on one RTX 5080. The reference PyTorch path ran with FP32 or BF16 autocast around the forward pass and loss. Both used FP32 parameters, AdamW state and validation. No custom kernels or CUDA graph replay in this comparison.

| Mode | Median training targets/s | Peak allocated MiB | Median final validation loss |
|---|---:|---:|---:|
| FP32 | 141,761 | 124.73 | 2.69282 |
| BF16 autocast | 123,317 | 113.30 | 2.69279 |

BF16 saved 9.2% of peak allocated memory. It lost three of four speed comparisons. Within each seed the absolute validation loss difference stayed below 0.0001. This pilot measures a short run with small matrices and background desktop activity. It cannot establish long-run equivalence or explain the bottleneck. The follow-up below varies batch size. Profiling cast and matrix operations remains open.

## Learn from one update

1. In `engine/data.py`, a window of 129 bytes gives 128 input IDs and 128 targets shifted one byte ahead. Eight windows form a batch. The model sees the input prefix through the current position.
2. In `engine/model.py`, embeddings turn each ID into a vector. Causal attention prevents reading the answer ahead. The final layer returns 256 scores per position, giving logits shaped [8, 128, 256].
3. In `engine/precision_study.py`, follow `update`. Clear gradients, predict, compute cross-entropy on 1,024 targets, backpropagate, then use AdamW to update the weights. Predicting all bytes equally would give a loss of ln(256), about 5.55.
4. Validation averages 16 fixed batches from the final tenth of the book without gradients. A lower loss means assigning more probability to the correct next bytes. This is a single-corpus validation set.
5. With AI assistance, ask for a prediction before changing a variable. For example, will doubling batch size improve BF16 throughput? Decide whether to hold total tokens or steps fixed and explain why. Review the actual diff and independently check one row in the JSON.

## Protocol

Seeds 2026–2029, alternating execution order. Paired runs share initial weights and all 200 preloaded batches. The first ten real updates warm up the GPU. The timer synchronizes CUDA at both boundaries and excludes data generation, validation and checkpoint I/O. Memory includes preloaded batches, parameters and optimizer state. The separate batch-8 restart test saves at step four, recreates the model, optimizer and sampler, and checks exact losses and weights after another four updates. Both precisions passed.

Run from the project root with the existing PyTorch environment.

```sh
.venv/bin/python -m engine.precision_study reports/precision-pairs.json --summary
.venv/bin/python -m engine.precision_study reports/new-run.json
```

The [raw measurements](precision-pairs.json) include every training loss and hardware metadata. The [CPU smoke test](precision-cpu-smoke.json) exercises the FP32 path only. All original checkpoints remain separate.

## Follow-up — does a larger batch learn faster?

A second experiment increases the batch from 8 to 32 windows of 128 bytes. All rows use four seeds and the same validation windows. The new rows were collected later, so desktop load and run order can affect the timing comparison across batch sizes.

| Batch | Updates | Targets | Precision | Median targets/s | Peak MiB | Validation loss |
|---:|---:|---:|---|---:|---:|---:|
| 8 | 200 | 204,800 | FP32 | 141,761 | 124.73 | 2.69282 |
| 8 | 200 | 204,800 | BF16 | 123,317 | 113.30 | 2.69279 |
| 32 | 50 | 204,800 | FP32 | 595,956 | 263.29 | 3.17375 |
| 32 | 50 | 204,800 | BF16 | 550,828 | 221.87 | 3.17375 |
| 32 | 200 | 819,200 | FP32 | 552,291 | 268.13 | 2.62756 |
| 32 | 200 | 819,200 | BF16 | 499,733 | 226.70 | 2.62760 |

**Equal training text budget.** With the larger batch, 204,800 next-byte targets gave the optimizer only 50 opportunities to adjust the weights. FP32 throughput was about 4.2 times higher but validation loss was worse. The learning rate was fixed, so this comparison cannot isolate the cause.

**Equal update count.** After 200 updates the larger batch reached lower loss, at the cost of four times the training targets. No run here establishes time to a fixed loss. To test that, record validation at regular intervals and time the first crossing of a prespecified threshold. Include runs that never cross.

**Reproducibility.** All 24 GPU trials use the reference model and AdamW. Timings exclude ten warmup steps per run, leaving just 40 measured updates in the shortest arm. Memory includes all preloaded pairs. The separate restart check uses batch 8 in every arm. The first command below verifies trial coverage, matching starts, loss finiteness, recorded resume checks and throughput arithmetic without PyTorch.

```sh
python3 -m engine.precision_report
.venv/bin/python -m engine.precision_study reports/new-b32-short.json --batch-size 32 --steps 50
.venv/bin/python -m engine.precision_study reports/new-b32-long.json --batch-size 32 --steps 200
```

[Fixed target budget](precision-batch32.json) · [Fixed update count](precision-batch32-200.json)
