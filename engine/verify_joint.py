"""Verify the released joint backward training trials and their validation follow-up."""

import json
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
from statistics import median

from .joint_report import _key, load_trials
from .mixed_report import LENGTHS, SIZES
from .verify import ROOT, require

MAIN = ROOT / "joint-main.jsonl"
FOLLOWUP = ROOT / "joint-followup.jsonl"
KERNEL = Path(__file__).with_name("flash.py")
THRESHOLD = 0.01
CONTROL_SEEDS = range(7500, 7504)


def _loss(row):
    return row["evaluation"]["loss"]


def check_main(path):
    """Require the full 24-seed protocol and loss equality with the pinned baseline."""
    header, rows = load_trials(path, expected_seeds=24)
    require(
        header["device"] == "NVIDIA GeForce RTX 5080"
        and header["torch"] == "2.11.0+cu130"
        and header["triton"] == "3.6.0"
        and header["start"] == 7400
        and header["steps"] == 12000,
        "Unexpected joint study protocol",
    )
    require(
        header["flash_sha256"] == sha256(KERNEL.read_bytes()).hexdigest(),
        "Kernel SHA-256 differs from joint trial source",
    )
    # Verify position balance independently of the per-record schedule check.
    orders = set(permutations(("joint", "legacy", "sdpa")))
    for (width, layers), length in product(SIZES, LENGTHS):
        shape = width, layers, length
        sequence = [k[-1] for k in rows if k[1:4] == shape]
        observed = [tuple(sequence[i : i + 3]) for i in range(0, len(sequence), 3)]
        require(all(observed.count(order) == 4 for order in orders), f"Unbalanced {shape}")
    for key, row in rows.items():
        require("deterministic" not in row, f"Unexpected follow-up record in main study {key}")
        if key[-1] == "joint":
            old = rows[(*key[:-1], "legacy")]
            for point, prior in zip(row["observations"], old["observations"], strict=True):
                require(
                    point[2:4] == prior[2:4], f"Legacy sampled loss mismatch {key}, step {point[0]}"
                )
            require(_loss(row) == _loss(old), f"Legacy full loss mismatch {key}")
    return header, rows


def selected(rows):
    """Return original outlier keys in collection order using unrounded losses."""
    return [
        key[:-1]
        for key, row in rows.items()
        if key[-1] == "joint" and abs(_loss(row) - _loss(rows[(*key[:-1], "sdpa")])) > THRESHOLD
    ]


def _followup_jobs(keys):
    for key in keys:
        yield *key, "sdpa", False
        yield *key, "sdpa", True
    for seed in CONTROL_SEEDS:
        for i, (w, layers) in enumerate(SIZES):
            for j, length in enumerate(LENGTHS):
                # Seed 7500 starts with joint on even shape indices.
                first = (seed + i + j) % 2
                for slot in range(2):
                    yield seed, w, layers, length, ("joint", "sdpa")[first ^ slot], True


def check_followup(path, main_header, main_rows, input_sha256):
    expected_header = {
        "workspace": ":4096:8",
        "threshold": THRESHOLD,
        "input_sha256": input_sha256,
        **{k: main_header[k] for k in ("device", "torch", "triton", "steps", "flash_sha256")},
    }
    jobs = list(_followup_jobs(selected(main_rows)))
    results = {}
    with Path(path).open() as stream:
        require(
            json.loads(next(stream, "null")) == expected_header,
            "Follow-up metadata or SHA-256 mismatch",
        )
        for index, line in enumerate(stream):
            try:
                require(index < len(jobs), "Extra follow-up record")
                row = json.loads(line)
                key = (*_key(main_header, row), row["deterministic"])
                require(
                    type(key[-1]) is bool and key == jobs[index],
                    f"Expected follow-up {jobs[index]}, got {key}",
                )
                results[key] = row
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{path}:{index + 2}: {exc}") from exc
    require(len(results) == len(jobs), f"Incomplete follow-up: {len(results)} of {len(jobs)}")
    return results


def fresh_pairs(followup):
    for seed, (w, layers), length in product(CONTROL_SEEDS, SIZES, LENGTHS):
        shape = seed, w, layers, length
        yield shape, followup[(*shape, "joint", True)], followup[(*shape, "sdpa", True)]


def _describe(label, pairs):
    pairs = list(pairs)
    if not pairs:
        print(f"{label}  no pairs")
        return
    ratios = [b["observations"][-1][1] / a["observations"][-1][1] for _, a, b in pairs]
    deltas = [_loss(a) - _loss(b) for _, a, b in pairs]
    print(
        f"{label}  {len(pairs)} pairs, joint faster {sum(r > 1 for r in ratios)}, "
        f"median SDPA seconds / joint seconds {median(ratios):.5f}x"
    )
    print(
        f"  Full loss joint minus SDPA (nats/byte)  min {min(deltas):+.7f}, "
        f"median {median(deltas):+.7f}, max {max(deltas):+.7f}, "
        f"above +0.01 {sum(d > THRESHOLD for d in deltas)}, below -0.01 {sum(d < -THRESHOLD for d in deltas)}"
    )


def report(rows, followup):
    main = [
        (key[:-1], row, rows[(*key[:-1], "sdpa")])
        for key, row in rows.items()
        if key[-1] == "joint"
    ]
    exact = sum(len(row["observations"]) for _, row, _ in main)
    print(
        f"Legacy matches joint at {exact} training and sampled validation checkpoints and {len(main)} full evaluations"
    )
    _describe("Main training", main)
    keys = selected(rows)
    print(f"Selected {len(keys)} absolute full loss gaps above 0.01 nats/byte")
    print("Seed  width  layers  length    original   SDPA repeat   deterministic SDPA")
    print("Each column compares the original joint full loss minus the indicated SDPA full loss")
    gaps = []
    for key in keys:
        joint = _loss(rows[(*key, "joint")])
        original = joint - _loss(rows[(*key, "sdpa")])
        repeat = joint - _loss(followup[(*key, "sdpa", False)])
        deterministic = joint - _loss(followup[(*key, "sdpa", True)])
        print(
            f"{key[0]:4} {key[1]:6} {key[2]:7} {key[3]:7} {original:+12.7f} {repeat:+13.7f} {deterministic:+19.7f}"
        )
        gaps.append((repeat, deterministic))
    for index, label in enumerate(("Default SDPA repeat", "Deterministic SDPA repeat")):
        remaining = sum(abs(pair[index]) > THRESHOLD for pair in gaps)
        print(f"{label}  {remaining}/{len(gaps)} selected gaps still exceed 0.01 in magnitude")
    fresh = list(fresh_pairs(followup))
    _describe("Fresh deterministic training", fresh)
    for (w, layers), t in product(SIZES, LENGTHS):
        _describe(f"  {w} x {layers}, length {t}", (p for p in fresh if p[0][1:] == (w, layers, t)))


def check(main=MAIN, followup=FOLLOWUP):
    header, rows = check_main(main)
    repeated = check_followup(followup, header, rows, sha256(Path(main).read_bytes()).hexdigest())
    report(rows, repeated)


def check_current(path=ROOT / "joint-current.jsonl", seed=7400):
    """Check the single-seed replication using the updated TrainingStep."""
    header, rows = load_trials(path, expected_seeds=1)
    original, main = check_main(MAIN)
    step = KERNEL.with_name("step.py")
    require(
        header == {**original, "start": seed, "step_sha256": sha256(step.read_bytes()).hexdigest()},
        "Replication changes more than the graph warmup or uses a stale step",
    )
    pairs = []
    for key, row in rows.items():
        if key[-1] != "joint":
            continue
        pairs.append((key[:-1], row, rows[(*key[:-1], "sdpa")]))
        for ref in (main[key], rows[(*key[:-1], "legacy")]):
            require(
                _loss(row) == _loss(ref)
                and all(
                    a[2:4] == b[2:4]
                    for a, b in zip(row["observations"], ref["observations"], strict=True)
                ),
                f"Replication loss mismatch at {key}",
            )
    _describe(f"Current graph warmup seed {seed}", pairs)


if __name__ == "__main__":
    check()
    check_current()
    check_current(ROOT / "joint-7402.jsonl", 7402)
