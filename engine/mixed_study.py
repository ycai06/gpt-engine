"""Compare FP32 and BF16 training with identical batches and FP32 validation."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import triton

from .data import SHA, batch, corpus
from .long_study import telemetry as gpu_telemetry
from .mixed_report import COLUMNS, LENGTHS, MAIN, PACKED, SIZES, load_trials
from .model import GPT, Config
from .step import TrainingStep
from .train import loss_on


def telemetry():
    uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
    return gpu_telemetry(uuid if uuid.startswith("GPU-") else "GPU-" + uuid)


def trial(data, validation, seed, width, layers, length, mode, steps, deadline, *, evaluate=None):
    backend, precision = mode.rsplit("-", 1)
    torch.manual_seed(seed)
    model = GPT(Config(width, width // 32, layers, 1024)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True, capturable=True)
    update = TrainingStep(model, opt, backend, graph=True, bf16=precision == "bf16")
    gen = torch.Generator().manual_seed(seed + 1)
    observations = []
    elapsed = 0.0
    for end in range(1000, steps + 1, 1000):
        if time.monotonic() >= deadline:
            return None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        for _ in range(1000):
            loss = update([batch(data, gen, 2048 // length, length, "cuda")])
        training = loss.item()
        elapsed += time.monotonic() - start
        peak = torch.cuda.max_memory_allocated()
        with torch.no_grad():
            model.eval()
            val = torch.stack([loss_on(model, pair) for pair in validation]).mean().item()
            model.train()
        if not math.isfinite(training + val):
            raise ValueError("Nonfinite loss")
        gpu = telemetry()
        if gpu["celsius"] >= 83:
            raise RuntimeError("GPU temperature guard")
        observations.append(
            [end, elapsed, training, val, peak, gpu["celsius"], gpu["watts"], gpu["free_mib"]]
        )
    result = {
        "seed": seed,
        "width": width,
        "layers": layers,
        "length": length,
        "mode": mode,
        "parameters": sum(p.numel() for p in model.parameters()),
        "observations": observations,
    }
    if evaluate is not None:
        result["evaluation"] = evaluate(model)
    return result


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--seeds", type=int, default=9)
    parser.add_argument("--start", type=int, default=6100)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--packed", action="store_true")
    args = parser.parse_args()
    modes = PACKED if args.packed else MAIN
    if (
        args.start < 0
        or args.steps < 1000
        or args.steps % 1000
        or args.seeds < 1
        or not 0 < args.minutes <= 600
    ):
        parser.error("Use multiples of 1000 steps, positive seeds and up to 600 minutes")
    deadline = time.monotonic() + 60 * args.minutes
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.25)
    data, val = corpus()
    gen = torch.Generator().manual_seed(350)
    validation = [batch(val, gen, 8, 256, "cuda") for _ in range(16)]
    header = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "corpus": SHA,
        "steps": args.steps,
        "start": args.start,
        "targets": 2048,
        "validation_length": 256,
        "modes": list(modes),
        "columns": COLUMNS,
    }
    done = set()
    if args.resume:
        existing, trials = load_trials(args.output)
        if existing != header:
            raise ValueError("Study metadata mismatch")
        done.update(trials)
    with args.output.open("a" if args.resume else "x") as stream:
        if args.resume:
            with args.output.open("rb") as previous:
                previous.seek(-1, 2)
                if previous.read(1) != b"\n":
                    stream.write("\n")
        else:
            print(json.dumps(header), file=stream, flush=True)
        for n in range(args.seeds):
            seed = args.start + n
            for i, (w, l) in enumerate(SIZES):
                for j in range(len(LENGTHS)):
                    length = LENGTHS[(j + n + i) % len(LENGTHS)]
                    pos = (n + i + LENGTHS.index(length)) % len(modes)
                    for mode in modes[pos:] + modes[:pos]:
                        if (seed, w, l, length, mode) in done:
                            continue
                        if time.monotonic() >= deadline:
                            return
                        print(seed, w, l, length, mode, flush=True)
                        result = trial(
                            data, validation, seed, w, l, length, mode, args.steps, deadline
                        )
                        if result is None:
                            return
                        print(json.dumps(result, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    main()
