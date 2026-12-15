"""Repeat a selected BF16 case with and without deterministic PyTorch algorithms."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
from pathlib import Path

import torch

from .data import SHA, batch, corpus
from .mixed_study import trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.25)
    data, val = corpus()
    gen = torch.Generator().manual_seed(350)
    validation = [batch(val, gen, 8, 256, "cuda") for _ in range(16)]
    with args.output.open("x") as stream:
        print(
            json.dumps(
                {
                    "device": torch.cuda.get_device_name(),
                    "torch": torch.__version__,
                    "corpus": SHA,
                    "workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                }
            ),
            file=stream,
        )
        modes = ["sdpa-bf16", "flash-bf16", "sdpa-packed-bf16"]
        for repeat in range(4):
            for flag in (False, True) if repeat % 2 == 0 else (True, False):
                torch.use_deterministic_algorithms(flag)
                for mode in modes:
                    print(repeat, flag, mode, flush=True)
                    row = trial(data, validation, 6100, 256, 8, 1024, mode, 2000, float("inf"))
                    row.update(deterministic=flag, repeat=repeat)
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            modes = modes[1:] + modes[:1]


if __name__ == "__main__":
    main()
