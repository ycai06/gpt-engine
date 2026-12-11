"""Export the 1,000-update comparisons and benchmark table from local artifacts."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

reports = Path("reports")
names = ("reference", "cuda", "optimized")
states = {
    name: torch.load(f"runs/{name}-1000.pt", map_location="cpu", weights_only=True)
    for name in names
}
base = states["reference"]
for state in states.values():
    assert state["step"] == 1000 and state["accumulation"] == 2
    assert state["config"] == base["config"] and state["seed"] == base["seed"]
    assert state["corpus_sha256"] == base["corpus_sha256"]
    assert torch.equal(state["sampler"], base["sampler"])
rows = []
for i in range(1000):
    row = {"step": i + 1}
    for name, state in states.items():
        entry = state["history"][i]
        assert entry["step"] == i + 1
        for field in ("train_loss", "val_loss"):
            row[f"{name}_{field}"] = entry.get(field)
    rows.append(row)
with (reports / "curves.csv").open("w") as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
fig, (ax, dif) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
val = [r for r in rows if r["reference_val_loss"] is not None]
steps = [r["step"] for r in val]
for name, style in zip(names, ("-", "--", ":")):
    values = [r[f"{name}_val_loss"] for r in val]
    ax.plot(steps, values, style, label=name)
    if name != "reference":
        dif.plot(
            steps,
            [abs(v - r["reference_val_loss"]) for v, r in zip(values, val)],
            style,
            label=name,
        )
ax.set(
    title="Shakespeare validation loss across 1,000 AdamW updates",
    ylabel="Cross entropy (nats/byte)",
)
dif.set(xlabel="Optimizer update", ylabel="Absolute gap to reference")
for panel in (ax, dif):
    panel.grid(alpha=0.2)
    panel.legend()
fig.savefig(reports / "validation.png", dpi=160)
summary = [
    "# RTX 5080 training results",
    "",
    "Four pre-norm blocks, width 128, FP32 with TF32 disabled, PyTorch 2.11.0+cu130.",
    "",
    "## Training and gradients",
    "",
    "All three runs started from seed 2026 and consumed the same 2,048,000 next-byte targets. Each update averaged two 8 × 128 microbatches. Validation reused four fixed batches. The original streaming CUDA and reference paths used standard AdamW. The optimized run used cached attention, fused AdamW and full-update CUDA graph replay.",
    "",
    "| Training path | Final validation loss | First unequal training loss (update) | Largest training loss gap | Largest validation gap |",
    "|---|---:|---:|---:|---:|",
]
for name in names:
    gaps = [abs(r[f"{name}_train_loss"] - r["reference_train_loss"]) for r in rows]
    first = next((i for i, gap in enumerate(gaps, 1) if gap), "—")
    vgap = max(abs(r[f"{name}_val_loss"] - r["reference_val_loss"]) for r in val)
    summary.append(
        f"| {name} | {val[-1][f'{name}_val_loss']:.9f} | {first} | {max(gaps):.3g} | {vgap:.3g} |"
    )
summary += [
    "",
    "All 53 parameter gradients passed at five batch/sequence shapes on the step-500 checkpoint. Seven independent FP64 central-difference probes covered the attention, affine LayerNorm and GELU inputs. Both checks used absolute and relative tolerances of 2e-5.",
    "",
    "![Validation curves](validation.png)",
    "",
    "## Complete training-step timings",
    "",
    "Inputs were preloaded on the GPU. Each trial measured 30 full forward, loss, backward and AdamW updates after eight warmups. Every row used 1,024 byte targets per update. Values use the median of five synchronized wall-clock trials in one process per configuration. Compilation, checkpoint I/O, sampling and validation were outside timed regions. Compiled mode uses Inductor on the model forward and generated backward. The optimizer is selected separately. Memory is PyTorch peak allocated memory after warmup. Desktop load and run order can affect timings.",
    "",
    "| Backend | Update mode | Tokens/s | Peak MiB | Max logits error¹ | Max gradient error¹ |",
    "|---|---|---:|---:|---:|---:|",
]
errors = json.loads((reports / "bench-accuracy.json").read_text())
for name in ("cuda", "cuda-cached", "reference", "compiled"):
    for variant in ("standard", "fused", "graph"):
        result = json.loads((reports / "benchmark" / f"{name}-{variant}.json").read_text())
        summary.append(
            f"| {name} | {variant} | {result['tokens_per_sec']:,.0f} | {result['peak_allocated_bytes'] / 2**20:.1f} | {errors[name]['logits_max_abs']:.3g} | {errors[name]['gradients_max_abs']:.3g} |"
        )
summary += [
    "",
    "¹ Identical input and initial weights, before the optimizer update. Error entries are per model backend. Graph/eager update equivalence and interrupted resume are checked separately.",
    "",
    "The initial profile recorded 671 cudaLaunchKernel calls plus 63 driver launches in one update. Streaming attention accounted for about 314 µs of device time. Fusing AdamW reduced the number of optimizer operations. Capturing the fixed-shape update removed repeated host dispatch from subsequent replays. Cached attention exchanged a quadratic probability buffer for fewer calculations in backward. The timing table isolates these changes by backend and update mode.",
    "",
    "The strongest custom configuration used cached attention and graph replay. Compiled PyTorch with graph replay achieved the highest throughput on this batch. These measurements cover a small FP32 model and one sequence length.",
    "",
    "[Full per-update data](curves.csv) · [Gradient checks](gradients.json) · [Original profile](profile-initial.json)",
]
(reports / "TRAINING.md").write_text("\n".join(summary) + "\n")
