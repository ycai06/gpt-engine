"""Replay first observed loss crossings on the four matched training seeds."""

import argparse
import math
from pathlib import Path
from statistics import median

from .time_to_loss import MODES, TARGET, load_trials


def compare(trials, target, clock="seconds"):
    if not math.isfinite(target) or target < TARGET:
        raise ValueError(f"Trials stop at {TARGET}. Choose a finite target >= {TARGET}.")
    by_seed = {}
    for trial in trials:
        mode = trial["batch_size"], trial["bf16"]
        crossing = next(
            (o[clock] for o in trial["observations"] if o["validation"] <= target),
            None,
        )
        by_seed.setdefault(trial["seed"], {})[mode] = crossing

    # Exclude an entire seed if any mode missed, keeping comparisons paired.
    complete = [row for row in by_seed.values() if None not in row.values()]
    results = {}
    for mode in sorted(MODES):
        times = [row[mode] for row in complete]
        wins = sum(
            row[mode] < min(t for other, t in row.items() if other != mode) for row in complete
        )
        results[mode] = (median(times) if times else None, wins)
    return len(complete), results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--targets", nargs="+", type=float, default=[i / 10 for i in range(40, 29, -1)]
    )
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    clock = "training_seconds" if args.training_only else "seconds"
    try:
        trials = load_trials(args.file)
        rows = [compare(trials, target, clock) for target in args.targets]
    except ValueError as error:
        parser.error(str(error))

    label = "training seconds" if args.training_only else "wall seconds"
    print(f"Median {label} (outright wins on matched seeds)")
    labels = [f"{b} {'BF16' if mixed else 'FP32'}" for b, mixed in sorted(MODES)]
    print("Target  Seeds", *(f"{label:>12}" for label in labels))
    for target, (count, results) in zip(args.targets, rows):
        cells = [
            f"{t:8.3f} ({wins})" if t is not None else f"{'—':>12}" for t, wins in results.values()
        ]
        print(f"{target:6g}  {count:5}", *cells)


if __name__ == "__main__":
    main()
