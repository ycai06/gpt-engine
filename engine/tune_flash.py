"""Compare tile sizes and warp counts with identical inputs and CUDA events."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch
import triton

from .flash import _backward, _forward


def sweep(t, repeats):
    torch.manual_seed(5080)
    q, k, v, do = [torch.randn(2, 4, t, 32, device="cuda") for _ in range(4)]
    out, dq, dk, dv = [torch.empty_like(q) for _ in range(4)]
    lse = q.new_empty(q.shape[:-1])
    _forward[(triton.cdiv(t, 32), 8)](q, k, v, out, lse, t, 32, 32)
    delta = (out * do).sum(-1)

    def launch(part, block, warps):
        grid = (triton.cdiv(t, block), 8)
        if part == "forward":
            _forward[grid](q, k, v, out, lse, t, 32, block, num_warps=warps)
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
                32,
                block,
                part == "kv",
                num_warps=warps,
                num_stages=1,
            )

    rng = random.Random(5080)
    for part, outputs in [("query", (dq,)), ("kv", (dk, dv)), ("forward", (out, lse))]:
        launch(part, 32, 4)
        expected = [x.clone() for x in outputs]
        timings = {}
        for block in (16, 32, 64):
            for warps in (1, 2, 4, 8):
                try:
                    launch(part, block, warps)
                except triton.runtime.errors.OutOfResources:
                    continue
                for x, y in zip(outputs, expected):
                    torch.testing.assert_close(x, y, atol=2e-5, rtol=1e-4)
                timings[block, warps] = []
        for _ in range(repeats):
            order = list(timings)
            rng.shuffle(order)
            for key in order:
                launch(part, *key)
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                for _ in range(20):
                    launch(part, *key)
                end.record()
                end.synchronize()
                timings[key].append(start.elapsed_time(end) * 50)
        for (block, warps), samples in timings.items():
            yield {
                "length": t,
                "part": part,
                "block": block,
                "warps": warps,
                "samples_us": samples,
                "median_us": median(samples),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--length", type=int, choices=(128, 256, 512, 1024, 2048), required=True)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        for row in sweep(args.length, 15):
            print(json.dumps(row), file=stream, flush=True)
