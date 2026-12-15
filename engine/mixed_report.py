"""Compare matched training runs in engine.mixed_study logs without PyTorch."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

# Keep the protocol readable on a machine without the CUDA training dependencies.
MAIN = ("flash-bf16", "sdpa-fp32", "sdpa-bf16", "flash-fp32")
PACKED = ("flash-bf16", "sdpa-packed-bf16", "sdpa-bf16", "flash-packed-bf16")
SIZES = ((128, 4), (256, 8), (384, 8))
LENGTHS = (256, 512, 1024)
COLUMNS = [
    "step",
    "training_seconds",
    "train_loss",
    "validation",
    "peak_bytes",
    "celsius",
    "watts",
    "free_mib",
]
CORPUS = "17d47ae375676f7576feb3d931784223865403a18537707f9a567247015d6781"


def _header(record):
    # The original precision sweep predates the modes field.
    record.setdefault("modes", list(MAIN))
    if not (
        record["modes"] in (list(MAIN), list(PACKED))
        and record["columns"] == COLUMNS
        and record["corpus"] == CORPUS
        and all(isinstance(record[k], str) and record[k] for k in ("device", "torch", "triton"))
        and type(record["start"]) is int
        and type(record["steps"]) is int
        and record["steps"] > 0
        and record["steps"] % 1000 == 0
        and record["targets"] == 2048
        and record["validation_length"] == 256
    ):
        raise ValueError("incompatible mixed study header")
    return record


def _trial_key(header, row):
    seed, width, layers, length, mode = (
        row[k] for k in ("seed", "width", "layers", "length", "mode")
    )
    if not (
        all(type(v) is int for v in (seed, width, layers, length, row["parameters"]))
        and seed >= header["start"]
        and (width, layers) in SIZES
        and length in LENGTHS
        and mode in header["modes"]
    ):
        raise ValueError("invalid seed, model shape or mode")
    # Byte embeddings, 1024 learned positions, output head, final norm and transformer blocks.
    parameters = (256 + 1024 + 256 + 2) * width + layers * (12 * width**2 + 13 * width)
    if row["parameters"] != parameters:
        raise ValueError("incorrect parameter count")
    observations = row["observations"]
    if not isinstance(observations, list) or len(observations) != header["steps"] // 1000:
        raise ValueError("incomplete trajectory")
    previous = 0
    for i, point in enumerate(observations, 1):
        if not (
            isinstance(point, list)
            and len(point) == len(COLUMNS)
            and all(type(x) in (int, float) and math.isfinite(x) for x in point)
        ):
            raise ValueError(f"invalid observation {i}")
        step, seconds, train, val, peak, temp, watts, free = point
        if not (
            type(step) is int
            and step == i * 1000
            and seconds > previous
            and train >= 0
            and val >= 0
            and type(peak) is int
            and peak > 0
            and 0 <= temp < 83
            and watts >= 0
            and free >= 0
        ):
            raise ValueError(f"invalid timing, loss or telemetry at observation {i}")
        previous = seconds
    return seed, width, layers, length, mode


def load_trials(path, expected_seeds=None):
    """Validate even partial logs. Return normalized header and trial rows keyed by job."""
    header = None
    trials = {}
    with Path(path).open() as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError("expected a JSON object")
                if number == 1:
                    header = _header(row)
                    continue
                key = _trial_key(header, row)
                if key in trials:
                    raise ValueError(f"duplicate trial {key}")
                trials[key] = row
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
        if header is None:
            raise ValueError("empty mixed study log")
    if expected_seeds is not None:
        if type(expected_seeds) is not int or expected_seeds < 1:
            raise ValueError("expected_seeds must be a positive integer")
        count = expected_seeds * len(SIZES) * len(LENGTHS) * len(header["modes"])
        if len(trials) != count or any(
            key[0] >= header["start"] + expected_seeds for key in trials
        ):
            raise ValueError(f"expected {expected_seeds} complete seeds ({count} trials)")
    return header, trials


def _metrics(runs, targets, target):
    times = [obs[-1][1] for obs in runs]
    crossings = [next((p[1] for p in obs if p[3] <= target), None) for obs in runs]
    return {
        "median_seconds": median(times),
        "median_targets_s": median(targets / seconds for seconds in times),
        "median_peak_bytes": median(max(p[4] for p in obs) for obs in runs),
        "median_validation": median(obs[-1][3] for obs in runs),
        "reached": sum(t is not None for t in crossings),
        "median_seconds_to_target": None if None in crossings else median(crossings),
    }


def summarize(path, target=1.8, expected_seeds=None):
    """Yield comparisons for complete quartets. Speedup >1 favors mode over baseline."""
    if not math.isfinite(target) or target < 0:
        raise ValueError("expected a finite nonnegative loss target")
    header, trials = load_trials(path, expected_seeds)
    groups = defaultdict(lambda: defaultdict(dict))
    for (seed, w, l, t, mode), row in trials.items():
        groups[w, l, t][seed][mode] = row
    comparisons = [("flash-bf16", "sdpa-bf16")]
    if header["modes"] == list(MAIN):
        comparisons += [
            ("flash-bf16", "flash-fp32"),
            ("sdpa-bf16", "sdpa-fp32"),
            ("flash-fp32", "sdpa-fp32"),
        ]
    else:
        comparisons += [
            ("flash-packed-bf16", "flash-bf16"),
            ("sdpa-packed-bf16", "sdpa-bf16"),
            ("flash-packed-bf16", "sdpa-packed-bf16"),
        ]
    for (w, l, t), seeds in sorted(groups.items()):
        ids = sorted(seed for seed, rows in seeds.items() if len(rows) == len(header["modes"]))
        if not ids:
            continue
        runs = {m: [seeds[s][m]["observations"] for s in ids] for m in header["modes"]}
        total = header["steps"] * header["targets"]
        metrics = {m: _metrics(obs, total, target) for m, obs in runs.items()}
        for mode, baseline in comparisons:
            pairs = [(a[-1], b[-1]) for a, b in zip(runs[mode], runs[baseline])]
            ratios = [b[1] / a[1] for a, b in pairs]
            deltas = [a[3] - b[3] for a, b in pairs]
            yield {
                "width": w,
                "layers": l,
                "length": t,
                "parameters": seeds[ids[0]][mode]["parameters"],
                "steps": header["steps"],
                "target": target,
                "seeds": len(ids),
                "seed_ids": ids,
                "mode": mode,
                "baseline": baseline,
                **metrics[mode],
                **{f"baseline_{k}": v for k, v in metrics[baseline].items()},
                "min_speedup": min(ratios),
                "median_speedup": median(ratios),
                "max_speedup": max(ratios),
                "wins": sum(a[1] < b[1] for a, b in pairs),
                "ties": sum(a[1] == b[1] for a, b in pairs),
                "median_validation_delta": median(deltas),
                "max_abs_validation_delta": max(map(abs, deltas)),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--target", type=float, default=1.8)
    parser.add_argument(
        "--expected-seeds", type=int, help="Require N complete rounds starting at the recorded seed"
    )
    args = parser.parse_args()
    try:
        rows = list(summarize(args.path, args.target, args.expected_seeds))
        if not rows:
            parser.error("no complete training quartets yet")
        for row in rows:
            print(json.dumps(row, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
