"""Compare exact-value-matching launch policies on packed BF16 attention tiles."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch
import triton

from .flash import _backward, _delta, _forward


def measure(fn, count):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn()
    start.record()
    for _ in range(count):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / count


def sweep(t, h, rounds, seed):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    b, d = 2048 // t, 32
    x = torch.randn(b, t, 3, h, d, device="cuda", dtype=torch.bfloat16)
    q, k, v = x.unbind(2)
    o = x.new_empty((b, t, h, d))
    do = torch.randn_like(o)
    lse = torch.empty(b, h, t, device="cuda")
    delta = torch.empty(b, t, h, device="cuda")
    grads = torch.empty_like(x)
    dq, dk, dv = grads.unbind(2)
    grid = (t // 64, b * h)
    for part, outputs, default in (
        ("forward", (o, lse), (4, 3)),
        ("delta", (delta,), (4, 1)),
        ("query", (dq,), (4, 1)),
        ("kv", (dk, dv), (4, 1)),
    ):

        def launch(warps, stages, part=part):
            if part == "forward":
                _forward[grid](q, k, v, o, lse, t, d, 64, h, num_warps=warps, num_stages=stages)
            elif part == "delta":
                _delta[(b * t * h // 16,)](
                    o, do, delta, b * t * h, d, num_warps=warps, num_stages=stages
                )
            else:
                _backward[grid](
                    q,
                    k,
                    v,
                    lse,
                    delta,
                    do,
                    dq,
                    dk,
                    dv,
                    t,
                    d,
                    64,
                    part == "kv",
                    h,
                    num_warps=warps,
                    num_stages=stages,
                )

        launch(*default)
        refs = [a.clone() for a in outputs]
        configs = {}
        rejected = []
        for warps in (1, 2, 4, 8):
            for stages in (1,) if part == "delta" else (1, 2, 3, 4):
                # A stale result must never count as a successful store.
                for output in outputs:
                    output.fill_(float("nan"))
                try:
                    launch(warps, stages)
                except triton.runtime.errors.OutOfResources:
                    rejected.append([warps, stages, "resources"])
                    continue
                if not all(torch.equal(a, r) for a, r in zip(outputs, refs)):
                    rejected.append([warps, stages, "numerical"])
                    continue
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(32):
                        launch(warps, stages)
                configs[warps, stages] = (graph, [])
        for _ in range(rounds):
            keys = list(configs)
            rng.shuffle(keys)
            for key in keys:
                graph, times = configs[key]
                times.append(measure(graph.replay, 4) / 32)
        launch(*default)
        results = sorted(
            [
                {"warps": w, "stages": s, "median_us": median(a), "samples_us": a}
                for (w, s), (_, a) in configs.items()
            ],
            key=lambda r: r["median_us"],
        )
        yield {"length": t, "heads": h, "part": part, "rejected": rejected, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--seed", type=int, default=7100)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Provide at least one round")
    torch.cuda.set_per_process_memory_fraction(0.2)
    with args.output.open("x") as stream:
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
            for t in (256, 512, 1024):
                for row in sweep(t, h, args.rounds, args.seed):
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    print(h, t, row["part"], len(row["results"]), flush=True)


if __name__ == "__main__":
    main()
