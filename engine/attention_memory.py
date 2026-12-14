"""Peak incremental PyTorch allocation for isolated attention and its gradients."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .flash import attention


def reference(q, k, v):
    t = q.shape[-2]
    scores = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    mask = torch.ones(t, t, device=q.device, dtype=torch.bool).triu(1)
    return scores.masked_fill(mask, -torch.inf).softmax(-1) @ v


def measure(length):
    torch.manual_seed(5080)
    inputs = [torch.randn(1, 4, length, 32, device="cuda", requires_grad=True) for _ in range(3)]
    grad = torch.randn_like(inputs[0])
    for name, fn in [
        ("reference", reference),
        ("flash", attention),
        ("sdpa", lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True)),
    ]:

        def run(fn=fn):
            out = fn(*inputs)
            return out.detach(), *torch.autograd.grad(out, inputs, grad)

        run()
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = run()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        if name == "reference":
            expected = [x.cpu() for x in result]
        errors = []
        for x, y in zip(result, expected):
            value = x.cpu()
            torch.testing.assert_close(value, y, atol=2e-5, rtol=1e-4)
            errors.append((value - y).abs().max().item())
        del result, x
        yield {
            "backend": name,
            "length": length,
            "peak_increment_bytes": peak,
            "max_abs_output_dq_dk_dv": errors,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.125)
    torch.backends.cuda.matmul.allow_tf32 = False
    with args.output.open("x") as stream:
        for length in (128, 256, 512, 1024, 2048, 4096):
            for record in measure(length):
                print(json.dumps(record), file=stream, flush=True)
