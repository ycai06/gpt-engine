"""Summarize complete, paired runs of engine.long_study without a GPU."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

BACKENDS = ("reference", "flash", "sdpa")


def summarize(path, seed_limit=None, target=1.9):
    if not math.isfinite(target):
        raise ValueError("Expected a finite loss target")
    with path.open() as stream:
        header = json.loads(next(stream))
        trials = defaultdict(dict)
        for row in map(json.loads, stream):
            cfg = row["config"]
            shape = cfg["width"], cfg["layers"], row["length"]
            key = shape, row["seed"]
            mode = row["backend"]
            previous = trials[key].get(mode, {"step": 0, "seconds": 0})
            if not (
                mode in BACKENDS
                and row["batch"] * row["length"] == 1024
                and row["step"] == min(header["steps"], previous["step"] + 500)
                and row["step"] > previous["step"]
                and previous["seconds"] < row["seconds"] < math.inf
                and math.isfinite(row["validation"])
                and math.isfinite(row["loss"])
            ):
                raise ValueError(f"Invalid trajectory {key} {mode}")
            crossing = previous.get("first_seconds")
            if crossing is None and row["validation"] <= target:
                crossing = row["seconds"]
            row["first_seconds"] = crossing
            trials[key][mode] = row

    groups = defaultdict(list)
    for (shape, seed), modes in trials.items():
        if all(modes.get(mode, {}).get("step") == header["steps"] for mode in BACKENDS):
            groups[shape].append(modes)
    for shape, pairs in sorted(groups.items()):
        pairs = sorted(pairs, key=lambda p: p["flash"]["seed"])[:seed_limit]
        for mode in BACKENDS:
            runs = [pair[mode] for pair in pairs]
            hits = [r["first_seconds"] for r in runs if r["first_seconds"] is not None]
            ratios = [pair["sdpa"]["seconds"] / pair[mode]["seconds"] for pair in pairs]
            yield {
                "speed_ratio_vs_sdpa_min_median_max": [min(ratios), median(ratios), max(ratios)],
                "max_abs_validation_delta_vs_reference": max(
                    abs(pair[mode]["validation"] - pair["reference"]["validation"])
                    for pair in pairs
                ),
                "target": target,
                "reached": len(hits),
                "median_seconds_to_target": median(hits) if len(hits) == len(runs) else None,
                "faster_than_sdpa": sum(
                    pair[mode]["seconds"] < pair["sdpa"]["seconds"] for pair in pairs
                ),
                "width": shape[0],
                "layers": shape[1],
                "length": shape[2],
                "backend": mode,
                "parameters": runs[0]["parameters"],
                "seeds": len(runs),
                "steps": header["steps"],
                "eval_length": header.get("eval_length", 256),
                "unseen_positions": shape[2] < header.get("eval_length", 256),
                "median_targets_s": median(1024 * r["step"] / r["seconds"] for r in runs),
                "median_validation": median(r["validation"] for r in runs),
                "median_delta": median(
                    pair[mode]["validation"] - pair["reference"]["validation"] for pair in pairs
                ),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--first-seeds", type=int, help="Use only the first N complete seeds")
    parser.add_argument("--target", type=float, default=1.9)
    args = parser.parse_args()
    if args.first_seeds is not None and args.first_seeds < 1:
        parser.error("Expected at least one seed")
    for result in summarize(args.path, args.first_seeds, args.target):
        print(json.dumps(result))
