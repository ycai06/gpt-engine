"""Reference training, checkpoint resume, and fixed validation batches."""

import argparse
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn import functional as F

from .data import SHA, batch, corpus
from .model import GPT, Config
from .step import BF16_BACKENDS, TrainingStep, check_bf16

DEFAULT_CONFIG = Config()


def deterministic():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def save(state, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = f.name
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def loss_on(model, pair, backend="reference"):
    inputs, targets = pair
    return F.cross_entropy(model(inputs, backend=backend).flatten(0, 1), targets.reshape(-1))


def train(
    path,
    target,
    resume=False,
    device="cuda",
    seed=2026,
    cfg=DEFAULT_CONFIG,
    size=8,
    length=128,
    backend=None,
    accumulation=None,
    fused=None,
    graph=None,
    bf16=None,
):
    deterministic()
    if target < 1:
        raise ValueError("steps must be a positive total")
    state = None
    if resume:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["corpus_sha256"] != SHA or state["version"] != 1:
            raise ValueError("Checkpoint format or corpus mismatch")
        cfg = Config(**state["config"])
        seed, size, length = (state[key] for key in ("seed", "batch_size", "length"))
    elif path.exists():
        raise FileExistsError(f"{path} already exists. Resume it or choose a new path.")
    if state and backend and backend != state.get("backend", "reference"):
        raise ValueError("Checkpoint backend differs from requested backend")
    if state and accumulation is not None and accumulation != state.get("accumulation", 1):
        raise ValueError("Checkpoint accumulation differs from requested accumulation")
    backend = backend or (state or {}).get("backend", "reference")
    accumulation = (state or {}).get("accumulation", 1) if accumulation is None else accumulation
    device = torch.device(device)
    # Older version-1 checkpoints always trained in FP32.
    saved_bf16 = (state or {}).get("bf16", False)
    if type(saved_bf16) is not bool:
        raise ValueError("Invalid checkpoint precision flag")
    if state and bf16 is not None and bf16 != saved_bf16:
        raise ValueError("Checkpoint precision differs from requested precision")
    bf16 = saved_bf16 if bf16 is None else bf16
    if bf16:
        check_bf16(backend, device)
    if accumulation < 1:
        raise ValueError("Positive accumulation required")
    if backend.startswith(("cuda", "flash")) and device.type != "cuda":
        raise ValueError("Custom backend requires CUDA")
    if state and fused is not None and fused != state.get("fused_adamw", False):
        raise ValueError("Checkpoint uses a different AdamW implementation")
    fused = (state or {}).get("fused_adamw", False) if fused is None else fused
    if state and graph is not None and graph != state.get("cuda_graph", False):
        raise ValueError("Checkpoint uses a different graph setting")
    graph = (state or {}).get("cuda_graph", False) if graph is None else graph
    if graph and (not fused or device.type != "cuda"):
        raise ValueError("CUDA graph training requires --fused-adamw and a CUDA device")
    torch.manual_seed(seed)
    model = GPT(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, fused=fused, foreach=False, capturable=graph
    )
    rng = torch.Generator().manual_seed(seed + 1)
    training, validation = corpus()
    start, history = 0, []
    if state:
        model.load_state_dict(state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["sampler"])
        start, history = state["step"], state["history"]
    if target < start:
        raise ValueError("Total steps precede checkpoint")
    update = TrainingStep(model, optimizer, backend, graph=graph, bf16=bf16)
    for step in range(start + 1, target + 1):
        model.train()
        pairs = [batch(training, rng, size, length, device) for _ in range(accumulation)]
        loss = update(pairs)
        entry = {"step": step, "train_loss": loss.item()}
        if step == 1 or step % 25 == 0 or step == target:
            model.eval()
            val_rng = torch.Generator().manual_seed(seed + 2)
            with torch.no_grad():
                entry["val_loss"] = (
                    sum(
                        loss_on(
                            model, batch(validation, val_rng, size, length, device), backend
                        ).item()
                        for _ in range(4)
                    )
                    / 4
                )
            print(json.dumps(entry), flush=True)
        history.append(entry)
        if step % 25 == 0 or step == target:
            save(
                {
                    "cuda_graph": graph,
                    "bf16": bf16,
                    "fused_adamw": fused,
                    "backend": backend,
                    "accumulation": accumulation,
                    "version": 1,
                    "config": asdict(cfg),
                    "seed": seed,
                    "batch_size": size,
                    "length": length,
                    "corpus_sha256": SHA,
                    "step": step,
                    "weights": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "sampler": rng.get_state(),
                    "history": history,
                },
                path,
            )
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/reference.pt"))
    parser.add_argument(
        "--steps", type=int, default=100, help="Total update count, including completed updates"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--backend", choices=(*BF16_BACKENDS, "cuda", "cuda-cached"), default=None)
    parser.add_argument(
        "--accumulation", type=int, default=None, help="Microbatches per AdamW update"
    )
    parser.add_argument("--fused-adamw", action="store_true", default=None)
    parser.add_argument("--cuda-graph", action="store_true", default=None)
    parser.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use CUDA BF16 autocast during training. Resume inherits the checkpoint precision.",
    )
    args = parser.parse_args()
    train(
        args.checkpoint,
        args.steps,
        args.resume,
        args.device,
        backend=args.backend,
        accumulation=args.accumulation,
        fused=args.fused_adamw,
        graph=args.cuda_graph,
        bf16=args.bf16,
    )
