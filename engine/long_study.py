"""Time-bounded, matched-seed training on a shared GPU. Append-only trial logs."""

import argparse
import json
import math
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch
import triton

from .data import SHA, batch, corpus
from .model import GPT, Config
from .step import TrainingStep
from .train import loss_on

MODES = ("flash", "sdpa", "reference")
# Hold the number of targets per update fixed at 1024.
SHAPES = ((128, 4, 256), (256, 4, 256), (256, 8, 256), (128, 4, 512), (128, 4, 128), (192, 4, 256))


def telemetry():
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return dict(zip(("celsius", "watts", "gpu_percent", "free_mib"), map(float, result.split(","))))


def trial(train, validation, seed, shape, backend, steps, stop, emit, graph):
    width, layers, length = shape
    size = 1024 // length
    cfg = Config(width, width // 32, layers, 512)
    torch.manual_seed(seed)
    model = GPT(cfg).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True, capturable=graph)
    update = TrainingStep(model, optimizer, backend, graph)
    rng = torch.Generator().manual_seed(seed + 1)
    info = {
        "seed": seed,
        "backend": backend,
        "config": asdict(cfg),
        "length": length,
        "batch": size,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    torch.cuda.reset_peak_memory_stats()
    elapsed = 0
    for first in range(0, steps, 500):
        if time.monotonic() >= stop:
            return False
        last = min(first + 500, steps)
        started = time.monotonic()
        for index in range(first, last):
            loss = update([batch(train, rng, size, length, "cuda")])
            if index % 50 == 49 and time.monotonic() >= stop:
                return False
        value = loss.item()
        elapsed += time.monotonic() - started
        peak = torch.cuda.max_memory_allocated()
        with torch.no_grad():
            model.eval()
            val = torch.stack([loss_on(model, pair) for pair in validation]).mean().item()
            model.train()
        if not math.isfinite(value + val):
            raise RuntimeError("Nonfinite loss")
        status = telemetry()
        emit(
            dict(
                **info,
                step=last,
                loss=value,
                validation=val,
                seconds=elapsed,
                peak_bytes=peak,
                gpu=status,
            )
        )
        if status["celsius"] >= 83:
            raise RuntimeError("GPU temperature guard")
        torch.cuda.reset_peak_memory_stats()
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=5080)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument(
        "--length-sweep",
        action="store_true",
        help="Hold model size fixed and vary training length only",
    )
    parser.add_argument("--eval-length", choices=(128, 256), type=int, default=128)
    parser.add_argument("--seeds", type=int, help="Stop after this many full rounds")
    args = parser.parse_args()
    shapes = tuple(s for s in SHAPES if not args.length_sweep or s[0] == 128)
    if args.steps < 1 or not 0 < args.minutes <= 300:
        parser.error("Choose positive steps and a duration up to 300 minutes")
    stop = time.monotonic() + 60 * args.minutes
    torch.cuda.set_per_process_memory_fraction(0.075)
    torch.backends.cuda.matmul.allow_tf32 = False
    train, val = corpus()
    generator = torch.Generator().manual_seed(100)
    validation = [
        batch(val, generator, 1024 // args.eval_length, args.eval_length, "cuda") for _ in range(16)
    ]
    with args.path.open("x") as stream:

        def emit(record):
            print(
                json.dumps(dict(timestamp=time.time(), **record), allow_nan=False),
                file=stream,
                flush=True,
            )

        emit(
            {
                "device": torch.cuda.get_device_name(),
                "gpu": telemetry(),
                "torch": torch.__version__,
                "triton": triton.__version__,
                "corpus": SHA,
                "steps": args.steps,
                "minutes": args.minutes,
                "eval_length": args.eval_length,
                "shapes": shapes,
                "graph": args.graph,
            }
        )
        seed = args.seed
        while time.monotonic() < stop:
            if args.seeds is not None and seed >= args.seed + args.seeds:
                return
            for i, shape in enumerate(shapes):
                offset = (seed - args.seed + i) % len(MODES)
                for backend in MODES[offset:] + MODES[:offset]:
                    if not trial(
                        train, validation, seed, shape, backend, args.steps, stop, emit, args.graph
                    ):
                        return
            seed += 1


if __name__ == "__main__":
    main()
