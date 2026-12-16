"""Check joint backward logs and compare complete same-seed triplets without a GPU."""

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from itertools import permutations
from pathlib import Path
from statistics import median

from .mixed_report import LENGTHS, PACKED, SIZES, _header, _trial_key
from .previous_flash import REVISION

VARIANTS = ("joint", "legacy", "sdpa")
ORDERS = tuple(permutations(VARIANTS))
JOBS_PER_SEED = len(SIZES) * len(LENGTHS) * len(VARIANTS)
FULL_TARGETS = 568302


def expected_job(start, ordinal):
    """Invert the zero-based record number independently of the runner's nested loops."""
    n, within_seed = divmod(ordinal, JOBS_PER_SEED)
    shape, slot = divmod(within_seed, len(VARIANTS))
    size_slot, length_slot = divmod(shape, len(LENGTHS))
    size = (size_slot + n) % len(SIZES)
    length = (length_slot + size_slot + n) % len(LENGTHS)
    order = ORDERS[(n + size * len(LENGTHS) + length) % len(ORDERS)]
    return start + n, *SIZES[size], LENGTHS[length], order[slot]


def _validate_header(header):
    # The observations follow the packed mixed study protocol. Preserve the raw
    # header so the runner can compare it verbatim when resuming.
    _header({**header, "modes": list(PACKED)})
    if (
        header["start"] < 0
        or header["baseline"] != REVISION
        or not re.fullmatch(r"[0-9a-f]{64}", header["flash_sha256"])
    ):
        raise ValueError("invalid joint study header")


def _key(header, row):
    seed, w, layers, t, mode = _trial_key({**header, "modes": PACKED}, row)
    variant = row["variant"]
    backend = "sdpa-packed-bf16" if variant == "sdpa" else "flash-packed-bf16"
    if variant not in VARIANTS or mode != backend:
        raise ValueError("inconsistent joint variant and backend")
    evaluation = row["evaluation"]
    if (
        type(evaluation["targets"]) is not int
        or evaluation["targets"] != FULL_TARGETS
        or type(evaluation["loss"]) not in (float, int)
        or not math.isfinite(evaluation["loss"])
        or evaluation["loss"] <= 0
    ):
        raise ValueError("invalid full-split evaluation")
    return seed, w, layers, t, variant


def load_trials(path, expected_seeds=None):
    """Read a valid schedule prefix. With expected_seeds, require exactly that many rounds."""
    if expected_seeds is not None and (type(expected_seeds) is not int or expected_seeds < 1):
        raise ValueError("expected_seeds must be a positive integer")
    trials = {}
    header = None
    with Path(path).open() as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError("expected JSON object")
                if line_number == 1:
                    _validate_header(row)
                    header = row
                    continue
                key = _key(header, row)
                expected = expected_job(header["start"], line_number - 2)
                if key != expected:
                    raise ValueError(f"out of order: expected {expected}, got {key}")
                trials[key] = row
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    if header is None:
        raise ValueError(f"{path}: empty joint study log")
    if expected_seeds is not None and len(trials) != expected_seeds * JOBS_PER_SEED:
        raise ValueError(f"expected {expected_seeds} complete seeds, got {len(trials)} trials")
    return header, trials


def _compare(header, shape, pairs, baseline):
    times = []
    base_times = []
    after = []
    losses = []
    base_losses = []
    exact_points = exact_sampled = exact_full = exact_both = 0
    for joint, other in pairs:
        a, b = joint["observations"], other["observations"]
        times.append(a[-1][1])
        base_times.append(b[-1][1])
        if len(a) > 1:
            after.append((b[-1][1] - b[0][1]) / (a[-1][1] - a[0][1]))
        losses.append(joint["evaluation"]["loss"])
        base_losses.append(other["evaluation"]["loss"])
        equal = sum(x[2:4] == y[2:4] for x, y in zip(a, b, strict=True))
        exact_points += equal
        exact_sampled += equal == len(a)
        exact_full += losses[-1] == base_losses[-1]
        exact_both += equal == len(a) and losses[-1] == base_losses[-1]

    n = len(pairs)
    seeds = [joint["seed"] for joint, _ in pairs]
    ratios = [b / a for a, b in zip(times, base_times)]
    deltas = [a - b for a, b in zip(losses, base_losses)]
    total = header["targets"] * header["steps"]
    return {
        "width": shape[0],
        "layers": shape[1],
        "length": shape[2],
        "parameters": pairs[0][0]["parameters"],
        "baseline": baseline,
        "seeds": n,
        "seed_ids": seeds,
        "steps": header["steps"],
        "median_seconds": median(times),
        "baseline_median_seconds": median(base_times),
        "median_targets_s": median(total / t for t in times),
        "baseline_median_targets_s": median(total / t for t in base_times),
        "min_speedup": min(ratios),
        "median_speedup": median(ratios),
        "max_speedup": max(ratios),
        "wins": sum(a < b for a, b in zip(times, base_times)),
        "ties": sum(a == b for a, b in zip(times, base_times)),
        "median_speedup_after_1000": median(after) if after else None,
        "wins_after_1000": sum(r > 1 for r in after) if after else None,
        "median_full_loss": median(losses),
        "baseline_median_full_loss": median(base_losses),
        "min_full_loss_delta": min(deltas),
        "median_full_loss_delta": median(deltas),
        "max_full_loss_delta": max(deltas),
        "outliers": [
            {"seed": seed, "delta": delta}
            for seed, delta in zip(seeds, deltas)
            if abs(delta) > 0.01
        ],
        "exact_points": exact_points,
        "sampled_points": n * (header["steps"] // 1000),
        "exact_sampled": exact_sampled,
        "exact_full": exact_full,
        "exact_both": exact_both,
    }


def comparisons(header, trials):
    """Compare joint against each alternative using only complete triplets.

    A speedup above one favors joint. A positive loss delta means joint had higher loss.
    Exact sampled equality includes training and validation loss at every recorded step.
    """
    grouped = defaultdict(lambda: defaultdict(dict))
    for (seed, w, layers, t, variant), row in trials.items():
        grouped[w, layers, t][seed][variant] = row
    for shape, by_seed in sorted(grouped.items()):
        complete = [r for _, r in sorted(by_seed.items()) if len(r) == len(VARIANTS)]
        if complete:
            for baseline in ("legacy", "sdpa"):
                pairs = [(r["joint"], r[baseline]) for r in complete]
                yield _compare(header, shape, pairs, baseline)


def summarize(path, expected_seeds=None):
    yield from comparisons(*load_trials(path, expected_seeds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--expected-seeds", type=int, help="Require exactly N complete rounds")
    args = parser.parse_args()
    try:
        header, trials = load_trials(args.path, args.expected_seeds)
        for result in comparisons(header, trials):
            print(json.dumps(result, allow_nan=False))
        complete, pending = divmod(len(trials), len(VARIANTS))
        if pending or not complete:
            print(
                f"{complete} complete triplets, {pending} unpaired trials excluded", file=sys.stderr
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
