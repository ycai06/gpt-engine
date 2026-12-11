"""Check every model gradient and the local derivative of each CUDA operation."""

import argparse
import copy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from . import ops
from .debug import compare
from .model import GPT, Config
from .train import deterministic


def numerical_checks():
    # Central differences use FP64 PyTorch forward only. Each input gets its
    # own direction, so errors in e.g. key and query cannot cancel each other.
    qkv = [torch.randn(1, 2, 5, 7, device="cuda") for _ in range(3)]

    def exact_attention(q, k, v):
        upper = torch.ones(5, 5, device=q.device, dtype=torch.bool).triu(1)
        return ((q @ k.transpose(-1, -2)) / 7**0.5).masked_fill(upper, -torch.inf).softmax(-1) @ v

    x = torch.randn(3, 7, device="cuda")
    checks = [
        ("attention", ops.attention, exact_attention, qkv),
        (
            "norm",
            lambda x, w, b: ops.Norm.apply(x, w, b, 1e-5),
            lambda x, w, b: F.layer_norm(x, (7,), w, b, 1e-5),
            [x, torch.randn(7, device="cuda"), torch.randn(7, device="cuda")],
        ),
        ("gelu", ops.gelu, F.gelu, [x]),
    ]
    result = {}
    for name, custom, oracle, inputs in checks:
        xs = [s.detach().requires_grad_() for s in inputs]
        out = custom(*xs)
        upstream = torch.randn_like(out)
        grads = torch.autograd.grad(out, xs, upstream)
        for i, grad in enumerate(grads):
            direction = torch.randn_like(grad).double()
            args = [a.detach().double() for a in xs]
            step = 1e-4

            def objective(sign):
                offset = args.copy()
                offset[i] = args[i] + sign * step * direction
                return (oracle(*offset) * upstream.double()).sum()

            numerical = (objective(1) - objective(-1)) / (2 * step)
            analytic = (grad.double() * direction).sum()
            key = f"{name}.input{i}"
            result[key] = compare(key, analytic, numerical, atol=2e-5, rtol=2e-5)
    return result


def check_model(model, batch, length, custom_backend="cuda"):
    reference = copy.deepcopy(model)
    tokens = torch.randint(256, (batch, length), device="cuda")
    targets = torch.randint(256, (batch * length,), device="cuda")
    for net, backend in [(reference, "reference"), (model, custom_backend)]:
        net.zero_grad(set_to_none=True)
        F.cross_entropy(net(tokens, backend=backend).flatten(0, 1), targets).backward()
    gradients = dict(reference.named_parameters())
    return {
        name: compare(name, param.grad, gradients[name].grad, atol=2e-5, rtol=2e-5)
        for name, param in model.named_parameters()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    deterministic()
    torch.manual_seed(9361)
    state = (
        torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if args.checkpoint
        else None
    )
    model = GPT(Config(**state["config"]) if state else Config()).cuda()
    if state:
        model.load_state_dict(state["weights"])
    report = {
        "atol": 2e-5,
        "rtol": 2e-5,
        "directional_errors": numerical_checks(),
        "parameter_errors": {},
    }
    for b, t in [(2, 1), (2, 17), (3, 127), (2, 128), (1, model.cfg.context)]:
        errors = check_model(model, b, t)
        report["parameter_errors"][f"{b}x{t}"] = errors
        print(b, t, len(errors), max(errors.values()))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
