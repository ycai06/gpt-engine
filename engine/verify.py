"""Recompute published metrics from the bundled records with standard Python."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from .precision_report import summarize
from .time_to_loss import report

ROOT = Path(__file__).resolve().parents[1] / "reports"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_files():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Changed file: {name}")


def training():
    with (ROOT / "curves.csv").open() as f:
        rows = list(csv.DictReader(f))
    require([int(r["step"]) for r in rows] == list(range(1, 1001)), "Missing training updates")
    for name in ("reference", "cuda", "optimized"):
        log = [json.loads(line) for line in (ROOT / f"{name}-1000.jsonl").read_text().splitlines()]
        require([r["step"] for r in log] == [1, *range(25, 1001, 25)], "Validation coverage")
        for r in rows:
            require(math.isfinite(float(r[f"{name}_train_loss"])), "Non-finite training loss")
        for record in log:
            row = rows[record["step"] - 1]
            for field in ("val_loss", "train_loss"):
                require(
                    float(row[f"{name}_{field}"]) == record[field], "CSV differs from training log"
                )
        print(f"{name:12} final validation loss {log[-1]['val_loss']:.9f}")
    grad = json.loads((ROOT / "gradients.json").read_text())
    errors = grad["parameter_errors"]
    require(set(errors) == {"2x1", "2x17", "3x127", "2x128", "1x256"}, "Missing shapes")
    for values in errors.values():
        require(
            len(values) == 53 and all(0 <= x <= grad["atol"] for x in values.values()),
            "Gradient count or absolute error",
        )
    print("53 parameter gradients x 5 shapes checked")


def speed(row):
    samples = row["step_sec"]
    require(
        len(samples) == 5 and all(math.isfinite(t) and t > 0 for t in samples), "Invalid step times"
    )
    throughput = row["batch"] * row["tokens_per_sequence"] / median(samples)
    require(math.isclose(throughput, row["tokens_per_sec"], rel_tol=1e-9), "Throughput mismatch")
    return throughput


def main():
    verify_files()
    training()
    for mode in ("reference", "cuda", "cuda-cached", "compiled"):
        for variant in ("standard", "fused", "graph"):
            row = json.loads((ROOT / "benchmark" / f"{mode}-{variant}.json").read_text())
            require(
                (row["mode"], row["fused_adamw"], row["cuda_graph"])
                == (mode, variant != "standard", variant == "graph"),
                "Wrong backend",
            )
            print(f"{mode:12} {variant:8} {speed(row):12,.0f} targets/s")
    for b, steps, _, mode, rate, memory, loss in summarize():
        print(
            f"Batch {b:2} x {steps:3} {mode}: {rate:,.0f} targets/s, {memory:.2f} MiB, loss {loss:.5f}"
        )
    for row in report(ROOT / "time-to-loss.jsonl"):
        require(row["reached"] == 4, "Missing target crossing")
        print(
            f"Batch {row['batch']:2} {row['precision']} median time to loss 3.0: {row['seconds']:.3f} s"
        )


if __name__ == "__main__":
    main()
