"""Verify the RTX 5080 precision and packed-layout studies using standard Python."""

import json
import math
from statistics import median

from .mixed_report import LENGTHS, MAIN, PACKED, SIZES, load_trials, summarize
from .plot_mixed import render
from .verify import ROOT, require


def _study(path, modes, start, seeds):
    header, trials = load_trials(path, expected_seeds=seeds)
    require(
        header["device"] == "NVIDIA GeForce RTX 5080"
        and header["steps"] == 12000
        and header["start"] == start
        and header["modes"] == list(modes),
        f"Unexpected protocol in {path.name}",
    )
    # The recorded order should rotate the first backend for each shape across seeds.
    order = {}
    for seed, width, layers, length, mode in trials:
        order.setdefault((seed, width, layers, length), []).append(mode)
    for i, (w, layers) in enumerate(SIZES):
        for j, length in enumerate(LENGTHS):
            for n in range(seeds):
                pos = (n + i + j) % len(modes)
                key = start + n, w, layers, length
                require(
                    order.get(key) == list(modes[pos:] + modes[:pos]),
                    f"Missing or misordered trial {key}",
                )

    results = list(summarize(path, expected_seeds=seeds))
    shapes = {(w, l, t) for w, l in SIZES for t in LENGTHS}
    comparisons = {}
    for r in results:
        shape = r["width"], r["layers"], r["length"]
        pair = r["mode"], r["baseline"]
        seen = comparisons.setdefault(pair, set())
        require(shape not in seen, f"Duplicate summary {shape} {pair}")
        seen.add(shape)
        # Recompute paired statistics from raw checkpoints, independent of summary grouping.
        final = [
            tuple(trials[seed, *shape, mode]["observations"][-1] for mode in pair)
            for seed in range(start, start + seeds)
        ]
        require(
            r["seeds"] == seeds
            and r["wins"] == sum(a[1] < b[1] for a, b in final)
            and r["median_speedup"] == median(b[1] / a[1] for a, b in final)
            and r["median_validation_delta"] == median(a[3] - b[3] for a, b in final),
            f"Incorrect paired statistics for {shape} {pair}",
        )
    require(
        len(comparisons) == 4 and all(rows == shapes for rows in comparisons.values()),
        f"Incomplete summary coverage in {path.name}",
    )
    print(f"{path.name}  {len(trials)} trials, {seeds} seeds, {len(shapes)} shapes")
    return results, trials


def _describe(rows, mode, baseline):
    subset = [r for r in rows if r["mode"] == mode and r["baseline"] == baseline]
    require(bool(subset), f"Missing comparison {mode} vs {baseline}")
    ratios = [r["median_speedup"] for r in subset]
    wins = sum(r["wins"] for r in subset)
    count = sum(r["seeds"] for r in subset)
    low, high = round(min(ratios), 2), round(max(ratios), 2)
    print(f"  {mode} vs {baseline}  {wins}/{count} wins, median speedups {low:.2f}–{high:.2f}×")
    return wins, low, high


def paired_losses(trials, mode, baseline):
    """Compare observed loss samples, without implying equality between checkpoints."""
    deltas = []
    exact_trajectories = exact_points = points = 0
    for (*key, name), row in trials.items():
        if name != mode:
            continue
        other = trials[(*key, baseline)]
        observations = row["observations"]
        reference = other["observations"]
        deltas.append(observations[-1][3] - reference[-1][3])
        matches = sum(a[2:4] == b[2:4] for a, b in zip(observations, reference, strict=True))
        exact_points += matches
        points += len(observations)
        exact_trajectories += matches == len(observations)
    require(bool(deltas), f"Missing loss comparison {mode} vs {baseline}")
    stats = {
        "pairs": len(deltas),
        "min_delta": min(deltas),
        "median_delta": median(deltas),
        "max_delta": max(deltas),
        "regressions": sum(d > 0.01 for d in deltas),
        "improved": sum(d < 0 for d in deltas),
        "worsened": sum(d > 0 for d in deltas),
        "exact_trajectories": exact_trajectories,
        "exact_points": exact_points,
        "points": points,
    }
    print(
        f"  {mode} − {baseline} final validation loss "
        f"min {stats['min_delta']:+.7f}, median {stats['median_delta']:+.7f}, max {stats['max_delta']:+.7f}, "
        f"{stats['improved']} lower, {stats['worsened']} higher, {stats['regressions']} higher by >0.01"
    )
    print(
        f"  Exact training and validation losses at {exact_points}/{points} checkpoints "
        f"and across {exact_trajectories}/{len(deltas)} entire sampled trajectories"
    )
    return stats


def check_replay(original, replay):
    """Check the first seed of a shorter release rerun, excluding timing and telemetry."""
    header, trials = load_trials(original)
    repeated, subset = load_trials(replay, expected_seeds=1)
    require(
        repeated["steps"] == 2000 and repeated == {**header, "steps": repeated["steps"]},
        f"Unexpected replay protocol in {replay.name}",
    )
    differences = []
    points = 0
    for key, row in subset.items():
        require(key in trials, f"Missing original trial {key}")
        reference = trials[key]["observations"]
        for i, point in enumerate(row["observations"]):
            points += 1
            for column in (2, 3):
                expected, actual = reference[i][column], point[column]
                if expected != actual:
                    differences.append((key, point[0], header["columns"][column], expected, actual))
    print(
        f"{replay.name}  {points} checkpoints, {len(differences)}/{points * 2} loss values differ"
    )
    for mode in header["modes"]:
        mismatches = [d for d in differences if d[0][-1] == mode]
        max_delta = max(
            (abs(a - b) for _, _, metric, a, b in mismatches if metric == "validation"), default=0
        )
        print(
            f"  {mode} differing loss values {len(mismatches)}, maximum validation gap {max_delta:.7f}"
        )
        if mode.startswith("flash"):
            require(not mismatches, "Custom attention replay mismatch")
    return differences


def check_main():
    path = ROOT / "mixed-main.jsonl"
    rows, trials = _study(path, MAIN, 6100, 9)
    paired_losses(trials, "flash-bf16", "flash-fp32")
    require(
        _describe(rows, "flash-bf16", "flash-fp32") == (81, 1.61, 2.72),
        "The precision study no longer supports the reported BF16 speedups",
    )
    require(
        render(path) == (ROOT / "mixed-speed.svg").read_text(),
        "Precision chart differs from the recorded training times",
    )


def check_packed():
    rows, trials = _study(ROOT / "mixed-packed.jsonl", PACKED, 6200, 5)
    paired_losses(trials, "flash-packed-bf16", "flash-bf16")
    paired_losses(trials, "sdpa-packed-bf16", "sdpa-bf16")
    _describe(rows, "flash-packed-bf16", "flash-bf16")
    _describe(rows, "sdpa-packed-bf16", "sdpa-bf16")
    _describe(rows, "flash-packed-bf16", "sdpa-packed-bf16")


def check_audit():
    header, original = load_trials(ROOT / "mixed-main.jsonl", expected_seeds=9)
    meta, audit = load_trials(ROOT / "mixed-audit.jsonl")
    require(meta == dict(header, controls=1, window=256), "Unexpected full-split protocol")
    pairs = set()
    for key, row in original.items():
        if key[-1] != "flash-bf16":
            continue
        fp = original[(*key[:-1], "flash-fp32")]
        if row["observations"][-1][3] - fp["observations"][-1][3] > 0.01:
            pairs.add(key[:-1])
            pairs.add((6300, *key[1:-1]))
    expected = {(*key, mode) for key in pairs for mode in ("flash-fp32", "flash-bf16")}
    require(len(pairs) == 6 and set(audit) == expected, "Missing validation pairs")
    for key, row in audit.items():
        result = row["evaluation"]
        require(
            result["targets"] == 568302 and 0 < result["loss"] < math.inf,
            "Incorrect full-split evaluation",
        )
        if key in original:
            for sample, reference in zip(row["observations"], original[key]["observations"]):
                require(sample[2:4] == reference[2:4], "Validation rerun changed sampled losses")
    for key in sorted(pairs):
        fp = audit[(*key, "flash-fp32")]["evaluation"]["loss"]
        bf = audit[(*key, "flash-bf16")]["evaluation"]["loss"]
        print(f"Full split {key} BF16 minus FP32 {bf - fp:+.6f}")


def check_repeats():
    header, *rows = map(json.loads, (ROOT / "mixed-determinism.jsonl").read_text().splitlines())
    modes = ("flash-bf16", "sdpa-bf16", "sdpa-packed-bf16")
    require(len(rows) == 24 and header["workspace"] == ":4096:8", "Repeatability protocol")
    for mode in modes:
        for deterministic in (False, True):
            runs = [r for r in rows if r["mode"] == mode and r["deterministic"] is deterministic]
            require({r["repeat"] for r in runs} == set(range(4)), "Missing repeat")
            for r in runs:
                require(
                    (r["seed"], r["width"], r["layers"], r["length"]) == (6100, 256, 8, 1024)
                    and [p[0] for p in r["observations"]] == [1000, 2000],
                    "Wrong repeated shape",
                )
            losses = [r["observations"][-1][3] for r in runs]
            require(all(math.isfinite(v) for v in losses), "Nonfinite repeated loss")
            print(
                f"{mode} deterministic={deterministic} distinct final validation losses {len(set(losses))}, range {max(losses) - min(losses):.7f}"
            )


def check():
    check_main()
    check_packed()
    check_audit()
    check_repeats()
    for name in ("main", "packed"):
        check_replay(ROOT / f"mixed-{name}.jsonl", ROOT / f"mixed-replay-{name}.jsonl")


if __name__ == "__main__":
    check()
