"""Summarize complete, paired runs of engine.long_study without a GPU."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

BACKENDS = ("reference", "flash", "sdpa")
PEAKS = ("peak_bytes", "peak_reserved_bytes", "eval_peak_bytes", "eval_peak_reserved_bytes")
STOP_REASONS = {"temperature", "external_compute", "external_load", "deadline",
                "gpu_not_quiet", "out_of_memory", "runtime_error", "retained_allocations", "interrupted"}


def positive(value):
    return type(value) is int and value > 0


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def check_header(header):
    # Historical collectors used a fixed backend list, update budget and log interval.
    modern = "backends" in header
    if not modern and any(key in header for key in ("targets_per_update", "log_every", "gpu_uuid")):
        raise ValueError("Missing backend plan")
    backends = header.get("backends", list(BACKENDS))
    if (not isinstance(backends, list) or not backends or any(b not in BACKENDS for b in backends)
            or len(set(backends)) != len(backends)):
        raise ValueError("Expected unique, supported backends")
    if modern and not all(key in header for key in ("targets_per_update", "log_every")):
        raise ValueError("Missing update or logging budget")
    for name in ("steps", "targets_per_update", "log_every", "eval_length", "eval_batches", "context"):
        if (name == "steps" or name in header) and not positive(header.get(name)):
            raise ValueError(f"Invalid {name}")
    if "minutes" in header and not (finite(header["minutes"]) and 0 < header["minutes"] <= 600):
        raise ValueError("Invalid time budget")
    if "seed" in header and (type(header["seed"]) is not int or header["seed"] < 0):
        raise ValueError("Invalid initial seed")
    if header.get("seeds") is not None and (not positive(header["seeds"]) or "seed" not in header):
        raise ValueError("Invalid seed count")
    for name in ("graph", "eval_at_training_length"):
        if name in header and type(header[name]) is not bool:
            raise ValueError(f"Invalid {name}")
    if header.get("graph") and header["steps"] < 4:
        raise ValueError("No graph replay in requested step budget")
    if "eval_backend" in header and header["eval_backend"] not in BACKENDS:
        raise ValueError("Invalid evaluation backend")
    if "shapes" in header:
        shapes = header["shapes"]
        if not isinstance(shapes, list) or not shapes:
            raise ValueError("Expected a nonempty shape plan")
        for shape in shapes:
            if (not isinstance(shape, list) or len(shape) != 3 or not all(map(positive, shape))
                    or header.get("targets_per_update", 1024) % shape[2]):
                raise ValueError("Invalid shape or target count")
        if len(set(map(tuple, shapes))) != len(shapes):
            raise ValueError("Duplicate shape")
    # Short fixtures can describe partial studies. A collector log always carries the full plan.
    full = modern and any(key in header for key in ("shapes", "gpu_uuid"))
    if full:
        required = ("shapes", "context", "seed", "seeds", "eval_length", "eval_at_training_length")
        if any(key not in header for key in required):
            raise ValueError("Incomplete collector plan")
        if header["context"] < max(header["eval_length"], *(s[2] for s in header["shapes"])):
            raise ValueError("Position table cannot cover the declared lengths")
    return full


def identity(header, seed, shape, backend):
    first = header.get("seed", 0)
    count = header.get("seeds")
    if type(seed) is not int or seed < first or (count is not None and seed >= first + count):
        raise ValueError("Trial seed outside plan")
    if backend not in header.get("backends", BACKENDS):
        raise ValueError("Unexpected training backend")
    if len(shape) != 3 or not all(map(positive, shape)) or (
        "shapes" in header and list(shape) not in header["shapes"]
    ):
        raise ValueError("Trial shape outside plan")
    return tuple(shape), seed, backend


def check_measurement(header, row, previous, full):
    step, seconds = row["step"], row["seconds"]
    prior = previous.get("step", 0)
    targets = header.get("targets_per_update", 1024)
    if not (positive(step) and prior < step == min(header["steps"], prior + header.get("log_every", 500))
            and positive(row["batch"]) and row["batch"] * row["length"] == targets
            and positive(row["parameters"]) and finite(seconds) and seconds > previous.get("seconds", 0)
            and finite(row["loss"]) and finite(row["validation"])):
        raise ValueError("Invalid trajectory, batch or timing")
    if "backends" in header or "targets" in row:
        if not positive(row.get("targets")) or row["targets"] != step * targets:
            raise ValueError("Target count disagrees with step")
    config = row["config"]
    if full or "heads" in config:
        if not positive(config["heads"]) or config["heads"] * 32 != config["width"]:
            raise ValueError("Inconsistent attention head count")
    if full or "context" in config:
        context = config["context"]
        if not positive(context) or context != header.get("context", context) or context < row["length"]:
            raise ValueError("Inconsistent position table")
    loss = row.get("validation_at_training_length")
    if loss is not None and not finite(loss):
        raise ValueError("Nonfinite training-length evaluation")
    if "eval_at_training_length" in header and (loss is not None) != header["eval_at_training_length"]:
        raise ValueError("Training-length evaluation disagrees with plan")
    for key in PEAKS:
        # Legacy logs reset their peak counters after each interval.
        floor = previous.get(key, 0) if "backends" in header else 0
        if (full or key in row) and (type(row.get(key)) is not int or row[key] < floor):
            raise ValueError(f"Invalid {key}")
    for prefix in ("", "eval_"):
        if row.get(prefix + "peak_bytes", 0) > row.get(prefix + "peak_reserved_bytes", math.inf):
            raise ValueError("Allocated peak exceeds reserved peak")


def read_trials(stream, target):
    header = json.loads(next(stream, ""))
    if not isinstance(header, dict):
        raise ValueError("Expected a study header")
    full = check_header(header)
    trials = defaultdict(dict)
    configurations = {}
    active = terminal = None
    for row in map(json.loads, stream):
        if not isinstance(row, dict) or terminal is not None:
            raise ValueError("Unexpected record or data after terminal event")
        if "event" in row:
            if "backends" not in header or "step" in row:
                raise ValueError("Unexpected event in trajectory")
            event = row["event"]
            if event == "trial_start":
                if active is not None:
                    raise ValueError("Overlapping trial starts")
                if full or "shape" in row or "backend" in row:
                    active = identity(header, row["seed"], row["shape"], row["backend"])
                else:
                    active = (None, row["seed"], None)
            elif event == "stopped":
                if row["reason"] not in STOP_REASONS:
                    raise ValueError("Unknown stop reason")
                if full and "shape" in row:
                    stopped = identity(header, row["seed"], row["shape"], row["backend"])
                    if active and active != stopped:
                        raise ValueError("Stopped trial differs from active trial")
                terminal = row
            elif event == "finished":
                rounds = row["seed_rounds"]
                expected = header.get("seeds")
                if active or not positive(rounds) or (expected is not None and rounds != expected):
                    raise ValueError("Invalid finished event")
                if full and (len(trials) != rounds * len(header["shapes"])
                             or any(seed >= header["seed"] + rounds for _, seed in trials)):
                    raise ValueError("Missing trials from finished study")
                if not trials or any(
                    any(modes.get(b, {}).get("step") != header["steps"] for b in header["backends"])
                    for modes in trials.values()
                ):
                    raise ValueError("Incomplete backend pair in finished study")
                terminal = row
            else:
                raise ValueError(f"Unknown study event {event!r}")
            continue

        cfg = row["config"]
        shape, seed, mode = identity(header, row["seed"], (cfg["width"], cfg["layers"], row["length"]),
                                     row["backend"])
        if (full or active) and active not in ((shape, seed, mode), (None, seed, None)):
            raise ValueError("Measurement does not match active trial")
        model = cfg, row["parameters"]
        if configurations.setdefault(shape, model) != model:
            raise ValueError("Model config or parameter count changed within a shape")
        modes = trials[shape, seed]
        previous = modes.get(mode, {})
        check_measurement(header, row, previous, full)
        crossing = previous.get("first_seconds")
        if crossing is None and row["validation"] <= target:
            crossing = row["seconds"]
        row["first_seconds"] = crossing
        modes[mode] = row
        if row["step"] == header["steps"]:
            active = None
    if full and not terminal:
        raise ValueError("Interrupted collector log has no terminal event")
    return header, trials, terminal


def summarize(path, seed_limit=None, target=1.9):
    if not finite(target) or (seed_limit is not None and not positive(seed_limit)):
        raise ValueError("Expected a finite loss target and a positive seed limit")
    with path.open() as stream:
        try:
            header, trials, terminal = read_trials(stream, target)
        except (TypeError, KeyError, OverflowError) as error:
            raise ValueError(f"Malformed study record: {error}") from error
    backends = header.get("backends", BACKENDS)
    targets_per_update = header.get("targets_per_update", 1024)
    baseline = "sdpa" if "sdpa" in backends else backends[0]
    reference = "reference" if "reference" in backends else baseline

    groups = defaultdict(list)
    for (shape, seed), modes in trials.items():
        if all(modes.get(mode, {}).get("step") == header["steps"] for mode in backends):
            groups[shape].append(modes)
    for shape, pairs in sorted(groups.items()):
        pairs = sorted(pairs, key=lambda p: p[baseline]["seed"])[:seed_limit]
        for mode in backends:
            runs = [pair[mode] for pair in pairs]
            hits = [r["first_seconds"] for r in runs if r["first_seconds"] is not None]
            summary = {
                "target": target,
                "reached": len(hits),
                "median_seconds_to_target": median(hits) if len(hits) == len(runs) else None,
                "width": shape[0],
                "layers": shape[1],
                "length": shape[2],
                "backend": mode,
                "parameters": runs[0]["parameters"],
                "seeds": len(runs),
                "steps": header["steps"],
                "eval_length": header.get("eval_length", 256),
                "unseen_positions": shape[2] < header.get("eval_length", 256),
                "median_targets_s": median(targets_per_update * r["step"] / r["seconds"] for r in runs),
                "median_validation": median(r["validation"] for r in runs),
            }
            if len(backends) > 1:
                speed_label = "sdpa" if baseline == "sdpa" else "baseline"
                loss_label = "reference" if reference == "reference" else "baseline"
                ratios = [p[baseline]["seconds"] / p[mode]["seconds"] for p in pairs]
                deltas = [p[mode]["validation"] - p[reference]["validation"] for p in pairs]
                summary[f"speed_ratio_vs_{speed_label}_min_median_max"] = [min(ratios), median(ratios), max(ratios)]
                summary[f"faster_than_{speed_label}"] = sum(ratio > 1 for ratio in ratios)
                summary[f"max_abs_validation_delta_vs_{loss_label}"] = max(map(abs, deltas))
                summary["median_delta"] = median(deltas)
            if "backends" in header:
                summary["seed_ids"] = [r["seed"] for r in runs]
                summary["study_status"] = terminal["event"] if terminal else "unterminated"
                if terminal and terminal["event"] == "stopped":
                    summary["stop_reason"] = terminal["reason"]
                summary["baseline_backend"] = baseline
                summary["validation_reference_backend"] = reference
                summary["targets_per_update"] = targets_per_update
                for key in (*PEAKS, "validation_at_training_length"):
                    values = [row.get(key) for row in runs]
                    if all(value is not None for value in values):
                        summary["median_" + key] = median(values)
            yield summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--first-seeds", type=int, help="Use only the first N complete seeds")
    parser.add_argument("--target", type=float, default=1.9)
    args = parser.parse_args()
    if args.first_seeds is not None and args.first_seeds < 1:
        parser.error("Expected at least one seed")
    for result in summarize(args.path, args.first_seeds, args.target):
        print(json.dumps(result, allow_nan=False))
