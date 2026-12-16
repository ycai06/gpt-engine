"""Matched forward+backward CUDA graph timing for packed causal attention."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch
import triton
from torch.nn import functional as F

from .flash import packed_attention
from .previous_flash import previous


def sdpa(x):
    q, k, v = (p.transpose(1, 2) for p in x.unbind(2))
    return F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous()


def capture(fn, x, grad):
    def update():
        out = fn(x)
        return out.detach(), torch.autograd.grad(out, x, grad)[0]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            update()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        buffers = update()
    graph.replay()
    torch.cuda.synchronize()
    return graph, buffers


def elapsed(graph, repeats):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    graph.replay()
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / repeats


def compare(t, h, seed, rounds, methods):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    x = torch.randn(2048 // t, t, 3, h, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(x[:, :, 0])
    graphs = {name: capture(fn, x, grad) for name, fn in methods.items()}
    reference = graphs["sdpa"][1]
    stats = {}
    for name, (_, buffers) in graphs.items():
        errors = [
            ((a.float() - b.float()).norm() / b.float().norm()).item()
            for a, b in zip(buffers, reference)
        ]
        same = all(torch.equal(a, b) for a, b in zip(buffers, graphs["flash"][1]))
        if name == "legacy" and not same:
            raise ValueError("Tuning altered outputs or gradients")
        stats[name] = {"relative_l2": errors, "matches_flash": same, "samples_us": []}
    for _ in range(rounds):
        order = list(graphs)
        rng.shuffle(order)
        for name in order:
            stats[name]["samples_us"].append(elapsed(graphs[name][0], 128))
    for result in stats.values():
        result["median_us"] = median(result["samples_us"])
    return {"length": t, "heads": h, "results": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=7200)
    parser.add_argument("--rounds", type=int, default=51)
    parser.add_argument(
        "--tails", action="store_true", help="Test lengths one away from each training length"
    )
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Provide at least one round")
    torch.cuda.set_per_process_memory_fraction(0.25)
    with previous() as baseline, args.output.open("x") as stream:
        print(
            json.dumps(
                {
                    "seed": args.seed,
                    "rounds": args.rounds,
                    "torch": torch.__version__,
                    "triton": triton.__version__,
                    "device": torch.cuda.get_device_name(),
                }
            ),
            file=stream,
        )
        for h in (4, 8, 12):
            for t in (255, 257, 511, 513, 1023, 1025) if args.tails else (256, 512, 1024):
                row = compare(
                    t,
                    h,
                    args.seed,
                    args.rounds,
                    {"sdpa": sdpa, "flash": packed_attention, "legacy": baseline},
                )
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                print(
                    h,
                    t,
                    {m: round(v["median_us"], 2) for m, v in row["results"].items()},
                    flush=True,
                )


if __name__ == "__main__":
    main()
