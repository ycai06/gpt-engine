"""Time complete training updates on preloaded batches, in a fresh process per backend."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from .model import GPT
from .step import TrainingStep
from .train import deterministic


def run(mode, output, profile=False, fused=False, graph=False, repeats=5, steps=30):
    deterministic()
    torch.manual_seed(291)
    net = GPT().cuda()
    backend = mode if mode.startswith("cuda") else "reference"
    optim = torch.optim.AdamW(
        net.parameters(), lr=3e-4, fused=fused, foreach=False, capturable=graph
    )
    model = torch.compile(net, fullgraph=True) if mode == "compiled" else net
    ids = torch.randint(256, (8, 129), device="cuda")
    x, y = ids[:, :-1], ids[:, 1:].reshape(-1)
    pairs = [(x, y)]
    training_step = TrainingStep(model, optim, backend, graph)

    def update():
        return training_step(pairs)

    start = time.perf_counter()
    for _ in range(8):
        update()
    torch.cuda.synchronize()
    warmup = time.perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(steps):
            loss = update()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) / steps)
    assert torch.isfinite(loss)
    result = {
        "cuda_graph": graph,
        "fused_adamw": fused,
        "mode": mode,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "fp32": True,
        "batch": 8,
        "tokens_per_sequence": 128,
        "steps_per_trial": steps,
        "warmup_sec": warmup,
        "step_sec": times,
        "tokens_per_sec": 1024 / statistics.median(times),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "last_loss": loss.item(),
    }
    if profile:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            update()
            torch.cuda.synchronize()
        result["profile_cuda"] = prof.key_averages().table(
            sort_by="self_cuda_time_total", row_limit=18
        )
        result["profile_host"] = prof.key_averages().table(
            sort_by="self_cpu_time_total", row_limit=18
        )
        print(result["profile_host"])
        print(result["profile_cuda"])
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(mode, result["tokens_per_sec"], result["peak_allocated_bytes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cuda", "cuda-cached", "reference", "compiled"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--fused-adamw", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true")
    args = parser.parse_args()
    if args.cuda_graph and not args.fused_adamw:
        parser.error("--cuda-graph requires --fused-adamw")
    run(args.mode, args.output, args.profile, args.fused_adamw, args.cuda_graph)
