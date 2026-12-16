"""Matched packed BF16 training trials for legacy, joint and SDPA kernels."""

import argparse
import hashlib
import itertools
import json
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import triton

from . import flash
from .data import SHA, batch, corpus
from .joint_report import load_trials
from .mixed_report import COLUMNS, LENGTHS, SIZES
from .mixed_study import trial
from .previous_flash import REVISION, previous, study_step
from .validation_audit import full_split

ORDERS = tuple(itertools.permutations(("joint", "legacy", "sdpa")))


def schedule(start, seeds):
    for n in range(seeds):
        for i in range(len(SIZES)):
            w, l = SIZES[(i + n) % len(SIZES)]
            for j in range(len(LENGTHS)):
                t = LENGTHS[(j + i + n) % len(LENGTHS)]
                offset = SIZES.index((w, l)) * len(LENGTHS) + LENGTHS.index(t)
                for mode in ORDERS[(n + offset) % len(ORDERS)]:
                    yield start + n, w, l, t, mode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--start", type=int, default=7400)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--current-step",
        action="store_true",
        help="Use this checkout's CUDA graph warmup for a separate replication",
    )
    args = parser.parse_args()
    if (
        args.start < 0
        or args.steps < 1000
        or args.steps % 1000
        or args.seeds < 1
        or not 0 < args.minutes <= 600
    ):
        parser.error(
            "Use nonnegative seed, positive steps divisible by 1000, and 0 < minutes <= 600"
        )
    deadline = time.monotonic() + 60 * args.minutes
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.25)
    header = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "corpus": SHA,
        "steps": args.steps,
        "start": args.start,
        "targets": 2048,
        "validation_length": 256,
        "columns": COLUMNS,
        "baseline": REVISION,
        "flash_sha256": hashlib.sha256(Path(flash.__file__).read_bytes()).hexdigest(),
    }
    if args.current_step:
        header["step_sha256"] = hashlib.sha256(
            Path(__file__).with_name("step.py").read_bytes()
        ).hexdigest()
    jobs = list(schedule(args.start, args.seeds))
    existing = 0
    if args.resume:
        previous_header, completed = load_trials(args.output)
        if previous_header != header or len(completed) > len(jobs):
            raise ValueError("Study metadata or requested seed count mismatch")
        existing = len(completed)
    data, val = corpus()
    gen = torch.Generator().manual_seed(350)
    validation = [batch(val, gen, 8, 256, "cuda") for _ in range(16)]
    evaluate = partial(full_split, tokens=val.to("cuda", torch.long))
    with (
        nullcontext() if args.current_step else study_step(),
        previous() as old,
        args.output.open("a" if args.resume else "x") as stream,
    ):
        if not args.resume:
            print(json.dumps(header), file=stream, flush=True)
        elif not args.output.read_bytes().endswith(b"\n"):
            stream.write("\n")
        for seed, w, l, t, variant in jobs[existing:]:
            if time.monotonic() >= deadline:
                return
            print(seed, w, l, t, variant, flush=True)
            mode = "sdpa-packed-bf16" if variant == "sdpa" else "flash-packed-bf16"
            fn = old if variant == "legacy" else flash.packed_attention
            with patch.object(flash, "packed_attention", fn):
                row = trial(
                    data, validation, seed, w, l, t, mode, args.steps, deadline, evaluate=evaluate
                )
            if row is None:
                return
            row["variant"] = variant
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    main()
