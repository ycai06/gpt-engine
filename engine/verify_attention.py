"""Audit released attention measurements and layout proof summary with standard Python."""

import json
import math
from itertools import product
from statistics import median

from .flash_source import verify_source
from .layout_proof import PIN, QUICK, STUDY
from .verify import ROOT, require

GPU = "NVIDIA GeForce RTX 5080"
TORCH = "2.11.0+cu130"
HEADS = (4, 8, 12)
LENGTHS = (256, 512, 1024)
TAILS = (255, 257, 511, 513, 1023, 1025)
STRIDES = (1, 2, 17, 31, 32, 33, 63, 64, 65, 127, 129, 513)
PARTS = ("forward", "delta", "query", "kv")


def _unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON field")
    return result


def _read(text):
    return json.loads(text, object_pairs_hook=_unique)


def _records(path, seed, rounds):
    records = [_read(line) for line in path.read_text().splitlines()]
    expected = {
        "seed": seed,
        "rounds": rounds,
        "device": GPU,
        "torch": TORCH,
        "triton": "3.6.0",
    }
    require(records and records[0] == expected, f"Unexpected protocol in {path.name}")
    return records[1:]


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _timing(result, rounds):
    times = result["samples_us"]
    require(
        isinstance(times, list)
        and len(times) == rounds
        and all(_number(t) and t > 0 for t in times),
        "Missing or invalid timing samples",
    )
    require(
        _number(result["median_us"]) and result["median_us"] == median(times),
        "Reported median differs from samples",
    )
    return result["median_us"]


def _shape(row):
    shape = row["heads"], row["length"]
    require(all(type(x) is int for x in shape), "Invalid attention shape")
    return shape


def check_race(path, seed, lengths):
    rows = _records(path, seed, 101)
    expected = set(product(HEADS, lengths))
    errors = []
    ratios = {"sdpa": [], "legacy": []}
    for row in rows:
        shape = _shape(row)
        require(shape in expected, f"Unknown or repeated attention shape {shape}")
        expected.remove(shape)
        results = row["results"]
        require(
            set(results) == {"flash", "legacy", "sdpa"}, "Unexpected attention methods"
        )
        times = {}
        for method, result in results.items():
            times[method] = _timing(result, 101)
            pair = result["relative_l2"]
            # Release envelope for the two recorded errors, independent of timing.
            require(
                isinstance(pair, list)
                and len(pair) == 2
                and all(_number(x) and 0 <= x <= 0.01 for x in pair),
                f"Invalid relative L2 for {method} at {shape}",
            )
            require(
                result["matches_flash"] is (method != "sdpa"),
                f"Unexpected equality flag for {method} at {shape}",
            )
        current = results["flash"]["relative_l2"]
        require(
            results["sdpa"]["relative_l2"] == [0, 0]
            and current == results["legacy"]["relative_l2"]
            and any(current),
            f"Inconsistent reference errors at {shape}",
        )
        errors.append(current)
        for method, samples in ratios.items():
            samples.append(times[method] / times["flash"])
    require(not expected, f"Missing attention shapes {expected}")
    return {
        "shapes": len(rows),
        "max_relative_l2": [max(axis) for axis in zip(*errors)],
        "median_time_ratio_to_flash": {k: median(v) for k, v in ratios.items()},
        "flash_wins": {k: sum(x > 1 for x in v) for k, v in ratios.items()},
    }


def check_sweep(path):
    rows = _records(path, 7100, 21)
    expected = set(product(HEADS, LENGTHS, PARTS))
    timed = rejected = 0
    for row in rows:
        part = row["part"]
        key = (*_shape(row), part)
        require(key in expected, f"Unknown or repeated sweep entry {key}")
        expected.remove(key)
        stages = (1,) if part == "delta" else (1, 2, 3, 4)
        remaining = set(product((1, 2, 4, 8), stages))
        times = []
        for result in row["results"]:
            config = result["warps"], result["stages"]
            require(
                all(type(x) is int for x in config) and config in remaining,
                f"Unexpected launch configuration {key} {config}",
            )
            remaining.remove(config)
            times.append(_timing(result, 21))
        require(times == sorted(times), f"Unsorted launch timings {key}")
        # The only observed rejections were Delta reductions with a different warp count.
        failures = {(1, 1), (2, 1), (8, 1)} if part == "delta" else set()
        require(
            remaining == failures and len(row["rejected"]) == len(failures),
            f"Missing or unexpected launch results {key}",
        )
        for w, s, reason in row["rejected"]:
            require(
                type(w) is int
                and type(s) is int
                and (w, s) in remaining
                and reason == "numerical",
                f"Incorrect launch rejection {key}",
            )
            remaining.remove((w, s))
        timed += len(times)
        rejected += len(failures)
    require(not expected, f"Missing sweep entries {expected}")
    return {"timed": timed, "rejected": rejected}


def check_stride(path, device):
    data = _read(path.read_text())
    require(
        data["device"] == device and data["torch"] == TORCH and data["seed"] == 47,
        "Unexpected stride replay protocol",
    )
    expected = set(product(STRIDES, ("packed", "correct", "missing-three")))
    limits = (0, 0) if device == "cpu" else (1e-5, 1e-7)
    controls = []
    faults = []
    single = set()
    for row in data["rows"]:
        length, view = key = row["length"], row["view"]
        require(type(length) is int and key in expected, f"Unexpected stride row {key}")
        expected.remove(key)
        errors = row["max_output_error"], row["max_gradient_error"]
        require(all(_number(x) and x >= 0 for x in errors), "Invalid stride errors")
        if length == 1:
            single.add(errors)
        if view == "missing-three" and length > 1:
            require(
                all(x > lim for x, lim in zip(errors, limits)),
                "Undetected stride fault",
            )
            faults.append(errors)
        else:
            require(
                all(x <= lim for x, lim in zip(errors, limits)),
                "Stride control mismatch",
            )
            controls.append(errors)
    require(
        not expected and len(single) == 1,
        "Missing stride rows or single-token mismatch",
    )
    return {
        "max_control_error": [max(axis) for axis in zip(*controls)],
        "max_fault_error": [max(axis) for axis in zip(*faults)],
    }


def check_layout(path):
    data = _read(path.read_text())
    require(
        data["source_sha256"] == verify_source()["source_sha256"], "Stale kernel digest"
    )
    shapes = sorted(set(QUICK).union(STUDY))
    require(
        data["extended"] is True
        and data["lab_revision"] == PIN
        and data["shapes_bhtd"] == list(map(list, shapes)),
        "Unexpected layout study",
    )
    counts = {"cases": 56, "proved": 1415, "refuted": 18, "queries": 4348}
    require(
        all(type(data[k]) is int and data[k] == value for k, value in counts.items()),
        "Layout proof counts differ",
    )
    controls = data["negative_controls"]
    require(
        len(controls) == counts["refuted"]
        and all(entry["reason"] and entry["witness"] for entry in controls.values())
        and controls["qkv-missing-three"]["reason"] == "address mismatch"
        and data["dec11"]
        == {"index_bhtd": [0, 0, 1, 0], "expected": 512, "actual": 256},
        "Missing layout counterexamples",
    )
    return counts


def check(root=ROOT):
    return {
        "race": check_race(root / "attention-race.jsonl", 7300, LENGTHS),
        "tails": check_race(root / "attention-tails.jsonl", 7350, TAILS),
        "sweep": check_sweep(root / "launch-sweep.jsonl"),
        "stride_cpu": check_stride(root / "stride-cpu.json", "cpu"),
        "stride_gpu": check_stride(root / "stride-gpu.json", GPU),
        "layout": check_layout(root / "layout-proof.json"),
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, allow_nan=False))
