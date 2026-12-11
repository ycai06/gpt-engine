"""One identical-weight training-step comparison for the benchmark backends."""

import copy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .debug import compare
from .model import GPT
from .train import deterministic


def main():
    deterministic()
    torch.manual_seed(291)
    initial = GPT().cuda()
    batch = torch.randint(256, (8, 129), device="cuda")
    targets = batch[:, 1:].reshape(-1)
    results = {}
    for mode in ("reference", "cuda", "cuda-cached", "compiled"):
        model = copy.deepcopy(initial)
        compute = torch.compile(model, fullgraph=True) if mode == "compiled" else model
        logits = compute(batch[:, :-1], backend=mode if mode.startswith("cuda") else "reference")
        loss = F.cross_entropy(logits.flatten(0, 1), targets)
        loss.backward()
        if mode == "reference":
            reference_logits = logits.detach().clone()
            reference_grads = {k: p.grad.clone() for k, p in model.named_parameters()}
        results[mode] = {
            "loss": loss.item(),
            "logits_max_abs": compare("logits", logits.detach(), reference_logits),
            "gradients_max_abs": max(
                compare(k, p.grad, reference_grads[k]) for k, p in model.named_parameters()
            ),
        }
    print(json.dumps(results, indent=2))
    Path("reports/bench-accuracy.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
