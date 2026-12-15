"""Replay selected precision pairs and evaluate each next byte in the validation split."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from .data import batch, corpus
from .mixed_report import load_trials
from .train import loss_on


@torch.no_grad()
def full_split(model, tokens):
    """Give each target equal weight, including a final short window."""
    if len(tokens) < 2:
        raise ValueError("Expected at least two tokens")
    model.eval()
    count = len(tokens) - 1
    windows, tail = divmod(count, 256)
    values = []
    for start in range(0, windows, 8):
        n = min(8, windows - start)
        chunk = tokens[start * 256 : (start + n) * 256 + 1]
        pair = chunk[:-1].view(n, 256), chunk[1:].view(n, 256)
        values.append(loss_on(model, pair).double() * (n * 256))
    if tail:
        chunk = tokens[windows * 256 :]
        pair = chunk[:-1].view(1, tail), chunk[1:].view(1, tail)
        values.append(loss_on(model, pair).double() * tail)
    return {"targets": count, "loss": (torch.stack(values).sum() / count).item()}


def selected(trials):
    for key, bf in sorted(trials.items()):
        if key[-1] == "flash-bf16":
            fp = trials[(*key[:-1], "flash-fp32")]
            if bf["observations"][-1][3] - fp["observations"][-1][3] > 0.01:
                yield key[:-1]


def main():
    from .mixed_study import trial

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "reports/mixed-main.jsonl",
    )
    parser.add_argument(
        "--controls", type=int, default=1, help="Additional fresh seeds per selected shape"
    )
    args = parser.parse_args()
    if args.controls < 0:
        parser.error("Use a nonnegative control count")
    header, trials = load_trials(args.input, expected_seeds=9)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.25)
    data, val = corpus()
    gen = torch.Generator().manual_seed(350)
    validation = [batch(val, gen, 8, 256, "cuda") for _ in range(16)]
    evaluate = partial(full_split, tokens=val.to("cuda", torch.long))
    with args.output.open("x") as stream:
        print(json.dumps(dict(header, controls=args.controls, window=256)), file=stream, flush=True)
        for group in range(args.controls + 1):
            for index, (original, w, l, t) in enumerate(selected(trials)):
                seed = original if group == 0 else 6300 + group - 1
                modes = ["flash-fp32", "flash-bf16"]
                if (index + group) % 2:
                    modes.reverse()
                for mode in modes:
                    print(seed, w, t, mode, flush=True)
                    row = trial(
                        data,
                        validation,
                        seed,
                        w,
                        l,
                        t,
                        mode,
                        header["steps"],
                        float("inf"),
                        evaluate=evaluate,
                    )
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    main()
