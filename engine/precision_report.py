"""Recompute the paired results without CUDA or PyTorch."""

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def summarize():
    rows = []
    for name, size, steps in [
        ("pairs", 8, 200),
        ("batch32", 32, 50),
        ("batch32-200", 32, 200),
    ]:
        data = json.loads((ROOT / f"precision-{name}.json").read_text())
        if (data["targets_per_step"], data["steps"], data["warmup"]) != (
            size * 128,
            steps,
            10,
        ):
            raise ValueError("Unexpected workload")
        if data["resume"] != {"fp32": True, "bf16": True}:
            raise ValueError("Resume check failed")
        pairs = {}
        for t in data["trials"]:
            key = t["seed"], t["precision"]
            if key in pairs or len(t["train_losses"]) != steps:
                raise ValueError("Duplicate or incomplete trial")
            if not all(math.isfinite(v) for v in [*t["train_losses"], t["final_validation"]]):
                raise ValueError("Nonfinite loss")
            if not math.isclose(t["bytes_per_second"], size * 128 * (steps - 10) / t["seconds"]):
                raise ValueError("Bad throughput")
            pairs[key] = t
        seeds = range(2026, 2030)
        if len(pairs) != 8 or any(
            pairs[s, "fp32"]["initial_validation"] != pairs[s, "bf16"]["initial_validation"]
            for s in seeds
        ):
            raise ValueError("Unequal starts")
        for mode in ("fp32", "bf16"):
            group = [pairs[s, mode] for s in seeds]

            def median(field):
                return statistics.median(t[field] for t in group)

            rows.append(
                (
                    size,
                    steps,
                    size * steps * 128,
                    mode,
                    median("bytes_per_second"),
                    median("peak_allocated_bytes") / 2**20,
                    median("final_validation"),
                )
            )
    return rows


if __name__ == "__main__":
    print("batch steps targets mode targets/s peak_MiB validation")
    for row in summarize():
        print(*row[:4], round(row[4]), round(row[5], 2), round(row[6], 5))
