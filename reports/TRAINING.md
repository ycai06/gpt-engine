# RTX 5080 training results

Four pre-norm blocks, width 128, FP32 with TF32 disabled, PyTorch 2.11.0+cu130.

## Training and gradients

All three runs started from seed 2026 and consumed the same 2,048,000 next-byte targets. Each update averaged two 8 × 128 microbatches. Validation reused four fixed batches. The original streaming CUDA and reference paths used standard AdamW. The optimized run used cached attention, fused AdamW and full-update CUDA graph replay.

| Training path | Final validation loss | First unequal training loss (update) | Largest training loss gap | Largest validation gap |
|---|---:|---:|---:|---:|
| reference | 2.251859903 | — | 0 | 0 |
| cuda | 2.251859963 | 4 | 4.77e-07 | 1.79e-07 |
| optimized | 2.251864135 | 3 | 6.44e-06 | 4.23e-06 |

All 53 parameter gradients passed at five batch/sequence shapes on the step-500 checkpoint. Seven independent FP64 central-difference probes covered the attention, affine LayerNorm and GELU inputs. Both checks used absolute and relative tolerances of 2e-5.

![Validation curves](validation.png)

## Complete training-step timings

Inputs were preloaded on the GPU. Each trial measured 30 full forward, loss, backward and AdamW updates after eight warmups. Every row used 1,024 byte targets per update. Values use the median of five synchronized wall-clock trials in one process per configuration. Compilation, checkpoint I/O, sampling and validation were outside timed regions. Compiled mode uses Inductor on the model forward and generated backward. The optimizer is selected separately. Memory is PyTorch peak allocated memory after warmup. Desktop load and run order can affect timings.

| Backend | Update mode | Tokens/s | Peak MiB | Max logits error¹ | Max gradient error¹ |
|---|---|---:|---:|---:|---:|
| cuda | standard | 139,707 | 113.4 | 8.34e-07 | 1.86e-09 |
| cuda | fused | 169,758 | 113.4 | 8.34e-07 | 1.86e-09 |
| cuda | graph | 678,916 | 143.7 | 8.34e-07 | 1.86e-09 |
| cuda-cached | standard | 140,889 | 121.2 | 8.34e-07 | 2.33e-09 |
| cuda-cached | fused | 173,919 | 121.2 | 8.34e-07 | 2.33e-09 |
| cuda-cached | graph | 854,370 | 143.7 | 8.34e-07 | 2.33e-09 |
| reference | standard | 183,286 | 122.9 | 0 | 0 |
| reference | fused | 244,961 | 122.9 | 0 | 0 |
| reference | graph | 882,398 | 143.7 | 0 | 0 |
| compiled | standard | 218,527 | 120.9 | 1.07e-06 | 1.86e-09 |
| compiled | fused | 276,168 | 120.9 | 1.07e-06 | 1.86e-09 |
| compiled | graph | 1,212,902 | 143.7 | 1.07e-06 | 1.86e-09 |

¹ Identical input and initial weights, before the optimizer update. Error entries are per model backend. Graph/eager update equivalence and interrupted resume are checked separately.

The initial profile recorded 671 cudaLaunchKernel calls plus 63 driver launches in one update. Streaming attention accounted for about 314 µs of device time. Fusing AdamW reduced the number of optimizer operations. Capturing the fixed-shape update removed repeated host dispatch from subsequent replays. Cached attention exchanged a quadratic probability buffer for fewer calculations in backward. The timing table isolates these changes by backend and update mode.

The strongest custom configuration used cached attention and graph replay. Compiled PyTorch with graph replay achieved the highest throughput on this batch. These measurements cover a small FP32 model and one sequence length.

[Full per-update data](curves.csv) · [Gradient checks](gradients.json) · [Original profile](profile-initial.json)
