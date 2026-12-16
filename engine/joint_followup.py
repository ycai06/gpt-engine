"""Fresh deterministic training pairs and SDPA repeats selected by full loss gaps."""

import argparse
import hashlib
import json
import os
import time
from functools import partial
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import triton

from .data import batch, corpus
from .joint_report import load_trials
from .mixed_report import LENGTHS, SIZES
from .mixed_study import trial
from .previous_flash import study_step
from .validation_audit import full_split


def plan(rows):
    for (seed, w, l, t, m), r in rows.items():
        if m != "joint":
            continue
        peer = rows[seed, w, l, t, "sdpa"]
        if abs(r["evaluation"]["loss"] - peer["evaluation"]["loss"]) > 0.01:
            for flag in (False, True):
                yield seed, w, l, t, "sdpa", flag
    for n in range(4):
        for i, (w, l) in enumerate(SIZES):
            for j, t in enumerate(LENGTHS):
                for variant in ("joint", "sdpa") if (i + j + n) % 2 == 0 else ("sdpa", "joint"):
                    yield 7500 + n, w, l, t, variant, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "reports/joint-main.jsonl",
    )
    parser.add_argument("--minutes", type=float, required=True)
    args = parser.parse_args()
    if not 0 < args.minutes <= 180:
        parser.error("Specify up to 180 minutes")
    deadline = time.monotonic() + args.minutes * 60
    header, rows = load_trials(args.input, expected_seeds=24)
    digest = hashlib.sha256(Path(__file__).with_name("flash.py").read_bytes()).hexdigest()
    if header["start"] != 7400 or header["steps"] != 12000 or header["flash_sha256"] != digest:
        raise ValueError("Use the matched 24-seed joint study and corresponding kernel")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.25)
    train, val = corpus()
    gen = torch.Generator().manual_seed(350)
    validation = [batch(val, gen, 8, 256, "cuda") for _ in range(16)]
    evaluate = partial(full_split, tokens=val.to("cuda", torch.long))
    with study_step(), args.output.open("x") as f:
        print(
            json.dumps(
                {
                    "workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                    "torch": torch.__version__,
                    "device": torch.cuda.get_device_name(),
                    "steps": header["steps"],
                    "threshold": 0.01,
                    "triton": triton.__version__,
                    "flash_sha256": digest,
                    "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
                }
            ),
            file=f,
            flush=True,
        )
        for seed, w, l, t, variant, flag in plan(rows):
            if time.monotonic() >= deadline:
                return
            torch.use_deterministic_algorithms(flag)
            mode = "flash-packed-bf16" if variant == "joint" else "sdpa-packed-bf16"
            print(seed, w, l, t, variant, flag, flush=True)
            result = trial(
                train, validation, seed, w, l, t, mode, header["steps"], deadline, evaluate=evaluate
            )
            if result is None:
                return
            result.update(variant=variant, deterministic=flag)
            print(json.dumps(result, allow_nan=False), file=f, flush=True)


if __name__ == "__main__":
    main()
