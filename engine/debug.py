"""Compare named model intermediates in execution order on the same inputs and weights."""

import argparse
import json
from pathlib import Path

import torch

from .data import batch, corpus
from .model import GPT, Config
from .train import deterministic


class Divergence(AssertionError):
    pass


def compare(name, actual, expected, *, atol=2e-5, rtol=2e-5):
    close = (
        torch.isfinite(actual)
        & torch.isfinite(expected)
        & torch.isclose(actual, expected, atol=atol, rtol=rtol)
    )
    delta = (actual - expected).abs()
    if not close.all():
        index = tuple((~close).nonzero()[0].tolist())
        raise Divergence(
            f"{name} at {index}: CUDA={actual[index].item():.9g} "
            f"reference={expected[index].item():.9g} max_abs={delta.max().item():.4g} "
            f"atol={atol:g} rtol={rtol:g}"
        )
    return delta.max().item()


@torch.inference_mode()
def check(model, ids, atol=2e-5, rtol=2e-5):
    reference, errors = {}, {}
    model(ids, trace=lambda name, value: reference.__setitem__(name, value))

    def compare_layer(name, value):
        errors[name] = compare(name, value, reference.pop(name), atol=atol, rtol=rtol)

    model(ids, backend="cuda", trace=compare_layer)
    if reference:
        raise Divergence(f"Missing CUDA intermediates: {list(reference)}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    deterministic()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = GPT(Config(**state["config"])).cuda().eval()
    model.load_state_dict(state["weights"])
    _, validation = corpus()
    result = {
        "step": state["step"],
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "atol": 2e-5,
        "rtol": 2e-5,
        "cases": [],
    }
    for b, t in ((1, 1), (2, 17), (3, 127), (2, 128), (1, model.cfg.context)):
        ids, _ = batch(validation, torch.Generator().manual_seed(321), b, t, "cuda")
        errors = check(model, ids)
        worst = max(errors, key=errors.get)
        result["cases"].append({"batch": b, "length": t, "max_absolute_errors": errors})
        print(
            f"B={b} T={t} passed {len(errors)} intermediates, largest error {errors[worst]:.4g} at {worst}"
        )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
