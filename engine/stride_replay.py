"""Replay Tensor Layout Lab's packed key error through the custom attention path."""

import argparse
import json

import torch
from torch.nn import functional as F


def evaluate(x, view, custom):
    data = x.detach().clone().requires_grad_(True)
    b, t, _, h, d = data.shape
    if custom and view == "packed":
        from .flash import packed_attention

        out = packed_attention(data).transpose(1, 2)
    else:
        q, k, v = [p.transpose(1, 2) for p in data.unbind(2)]
        if view == "missing-three":
            # The wrong key stays inside the backing allocation. Never launch
            # an out-of-bounds mutant. Autograd scatters through the faulty view.
            k = data.as_strided((b, h, t, d), (t * 3 * h * d, d, h * d, 1), h * d)
        if custom:
            from .flash import attention

            out = attention(q.contiguous(), k.contiguous(), v.contiguous())
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    (grad,) = torch.autograd.grad(out.square().mean(), data)
    return out.detach(), grad


def run(device):
    gen = torch.Generator().manual_seed(47)
    rows = []
    for t in (1, 2, 17, 31, 32, 33, 63, 64, 65, 127, 129, 513):
        data = torch.randn(2, t, 3, 4, 32, generator=gen, dtype=torch.float64)
        ref = evaluate(data, "correct", False)
        custom = device == "cuda"
        x = data.to(device=device, dtype=torch.float32 if custom else torch.float64)
        control = evaluate(x, "correct", custom)
        for view in ("packed", "correct", "missing-three"):
            actual = control if view == "correct" else evaluate(x, view, custom)
            errors = []
            for index, (a, b) in enumerate(zip(actual, ref)):
                a = a.cpu().double()
                errors.append((a - b).abs().max().item())
                if view != "missing-three" or t == 1:
                    torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5 if index == 0 else 1e-7)
            if view == "missing-three":
                changed = [(a - b).abs().max().item() for a, b in zip(actual, control)]
                if t == 1 and any(changed):
                    raise ValueError("A one-token case cannot distinguish token strides")
                if t > 1 and min(changed) <= 1e-9:
                    raise ValueError("Missing expected output and gradient mismatch")
            rows.append(
                {
                    "length": t,
                    "view": view,
                    "max_output_error": errors[0],
                    "max_gradient_error": errors[1],
                }
            )
    return {
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "torch": torch.__version__,
        "seed": 47,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(json.dumps(run(args.device), indent=2, allow_nan=False))
