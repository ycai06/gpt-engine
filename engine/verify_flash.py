"""Offline consistency checks for the RTX 5080 attention experiments."""

import json
import math
from itertools import product
from statistics import median

from .plot_flash import render
from .study_report import BACKENDS, summarize
from .verify import ROOT, require


def records(name):
    return list(map(json.loads, (ROOT / f"flash-{name}.jsonl").read_text().splitlines()))


def check():
    require(
        render(ROOT / "flash-graph.jsonl") == (ROOT / "flash-graph.svg").read_text(),
        "Graph chart differs from training records",
    )
    memory = set(product((128, 256, 512, 1024, 2048, 4096), BACKENDS))
    for row in records("memory"):
        key = row["length"], row["backend"]
        require(key in memory and row["peak_increment_bytes"] > 0, "Invalid memory trial")
        memory.remove(key)
        errors = row["max_abs_output_dq_dk_dv"]
        require(len(errors) == 4 and all(0 <= e < 2e-5 for e in errors), "Attention parity")
    require(not memory, "Missing memory measurements")

    for name in ("baseline", "tuned", "confirmed"):
        header, *runs = records(name)
        shapes = {
            (128, 4, 128),
            (192, 4, 128),
            (256, 4, 128),
            (256, 8, 128),
            (128, 4, 256),
            (128, 4, 512),
        }
        expected = set(product(shapes, BACKENDS))
        for row in runs:
            shape = row["width"], row["layers"], row["length"]
            key = shape, row["backend"]
            require(key in expected, "Duplicate or unknown timing")
            expected.remove(key)
            samples = row["ms_per_update"]
            require(len(samples) == 5 and all(0 < x < math.inf for x in samples), "Timing")
            rate = header["batch"] * row["length"] * 1000 / median(samples)
            require(math.isclose(rate, row["targets_per_second"]), "Flash throughput")
            if row["length"] == 512:
                require(
                    all(e["calls"] > 0 and e["total_us"] > 0 for e in row["profile"])
                    and bool(row["profile"]),
                    "Empty GPU profile",
                )
                if row["backend"] == "flash":
                    counts = {e["name"]: e["calls"] for e in row["profile"]}
                    require(
                        counts["_forward"] == 12 and counts["_backward"] == 24,
                        "Kernel launch counts",
                    )
        require(not expected, "Missing timings")

    configs = set(
        product((128, 256, 512, 1024, 2048), ("forward", "query", "kv"), (16, 32, 64), (1, 2, 4, 8))
    )
    for row in records("tiles"):
        key = row["length"], row["part"], row["block"], row["warps"]
        require(key in configs, "Duplicate or unknown tile configuration")
        configs.remove(key)
        times = row["samples_us"]
        require(
            len(times) == 15
            and all(0 < t < math.inf for t in times)
            and median(times) == row["median_us"],
            "Tile timings",
        )
    require(not configs, "Missing tile configuration")

    for name in ("scaling", "lengths", "graph"):
        header, *rows = records(name)
        shapes = {(128, 4, length) for length in (128, 256, 512)}
        if name == "scaling":
            shapes.update({(192, 4, 256), (256, 4, 256), (256, 8, 256)})
        require(
            header["steps"] == 10000 and header.get("graph", False) == (name == "graph"),
            "Study protocol",
        )
        results = list(summarize(ROOT / f"flash-{name}.jsonl"))
        require(len(results) == 3 * len(shapes), "Missing study configurations")
        for row in rows:
            cfg = row["config"]
            require((cfg["width"], cfg["layers"], row["length"]) in shapes, "Unexpected shape")
            require(cfg["width"] == cfg["heads"] * 32 and cfg["context"] == 512, "Head shape")
        seeds = 7 if name == "graph" else 9
        require(
            len(rows) == seeds * len(shapes) * 3 * 20
            and {r["seed"] for r in rows} == set(range(5080, 5080 + seeds))
            and all(r["seeds"] == seeds for r in results)
            and header.get("eval_length", 256) == (256 if name == "scaling" else 128),
            "Incomplete matched study or unexpected validation window",
        )
        print(name, sum(r["seeds"] for r in results), "matched training runs")


if __name__ == "__main__":
    check()
