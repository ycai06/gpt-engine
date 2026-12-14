"""Matched FP32 training updates and CUDA kernel profiles on one GPU."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import torch
import triton

from .data import SHA, batch, corpus
from .model import GPT, Config
from .step import TrainingStep


def profile(update, trace):
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        for _ in range(3):
            update()
        torch.cuda.synchronize()
    if trace:
        prof.export_chrome_trace(str(trace))
    times = defaultdict(list)
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            times[event.name].append(event.device_time_total)
    if not times:
        raise RuntimeError("No CUDA events. Check CUPTI availability.")
    return sorted(
        (
            {"name": name, "calls": len(values), "total_us": sum(values)}
            for name, values in times.items()
        ),
        key=lambda row: -row["total_us"],
    )


def measure(cfg, length, backend, pairs, traces):
    torch.manual_seed(2026)
    model = GPT(cfg).cuda()
    step = TrainingStep(model, torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True), backend)
    for pair in pairs[:5]:
        step([pair])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    losses = []
    for i in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for pair in pairs[5 + i * 5 : 10 + i * 5]:
            loss = step([pair])
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 5)
        losses.append(loss.item())
    row = {
        "backend": backend,
        "width": cfg.width,
        "layers": cfg.layers,
        "heads": cfg.heads,
        "length": length,
        "parameters": sum(p.numel() for p in model.parameters()),
        "ms_per_update": samples,
        "losses": losses,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "targets_per_second": 2000 * length / median(samples),
    }
    if cfg.width == 128 and length == 512:
        trace = traces / f"{backend}.json" if traces else None
        row["profile"] = profile(lambda: step([pairs[-1]]), trace)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--traces", type=Path)
    args = parser.parse_args()
    if args.traces:
        args.traces.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(0.075)
    torch.backends.cuda.matmul.allow_tf32 = False
    train, _ = corpus()
    header = {
        "device": torch.cuda.get_device_name(),
        "free_bytes": torch.cuda.mem_get_info()[0],
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "corpus": SHA,
        "batch": 2,
        "seed": 2026,
        "dtype": "float32",
        "context": 512,
    }
    modes = ["reference", "flash", "sdpa"]
    with args.output.open("x") as stream:
        print(json.dumps(header), file=stream, flush=True)
        for index, (width, layers, length) in enumerate(
            [
                (128, 4, 128),
                (192, 4, 128),
                (256, 4, 128),
                (256, 8, 128),
                (128, 4, 256),
                (128, 4, 512),
            ]
        ):
            cfg = Config(width, width // 32, layers, 512)
            rng = torch.Generator().manual_seed(2026)
            pairs = [batch(train, rng, 2, length, "cuda") for _ in range(30)]
            shift = index % len(modes)
            for backend in modes[shift:] + modes[:shift]:
                row = measure(cfg, length, backend, pairs, args.traces)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                print(width, layers, length, backend, round(row["targets_per_second"]), flush=True)


if __name__ == "__main__":
    main()
