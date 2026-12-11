"""Paired next-byte training study. Original checkpoints are never opened."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .data import SHA, batch, corpus
from .model import GPT
from .train import deterministic, loss_on, save


def make(seed, device):
    torch.manual_seed(seed)
    model = GPT().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False, fused=False)
    return model, opt


def update(model, opt, pair, mixed):
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=mixed):
        loss = loss_on(model, pair)
    loss.backward()
    opt.step()
    return loss.detach()


@torch.no_grad()
def evaluate(model, pairs):
    model.eval()
    value = torch.stack([loss_on(model, pair) for pair in pairs]).mean().item()
    model.train()
    return value


def check_resume(seed, mixed, train, device):
    """Restore model, optimizer and sample order, then replay four updates."""
    model, opt = make(seed, device)
    sampler = torch.Generator().manual_seed(seed + 1)

    def advance():
        return [
            update(model, opt, batch(train, sampler, 8, 128, device), mixed).item()
            for _ in range(4)
        ]

    advance()
    with TemporaryDirectory() as directory:
        path = Path(directory) / "step4.pt"
        save(
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                sampler=sampler.get_state(),
                step=4,
                sha=SHA,
                mixed=mixed,
            ),
            path,
        )
        expected = advance()
        weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model, opt = make(seed + 123, device)
        state = torch.load(path, weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sampler.set_state(state["sampler"])
        if expected != advance() or any(
            not torch.equal(weights[k], v.cpu()) for k, v in model.state_dict().items()
        ):
            raise RuntimeError("Resume mismatch")
    return True


def trial(seed, mixed, pairs, validation, device):
    model, opt = make(seed, device)
    first = evaluate(model, validation)
    losses = []
    for pair in pairs[:10]:
        losses.append(update(model, opt, pair, mixed))
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for pair in pairs[10:]:
        losses.append(update(model, opt, pair, mixed))
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    final = evaluate(model, validation)
    values = torch.stack(losses).tolist()
    if not all(map(math.isfinite, [first, final, *values])):
        raise ValueError("Non-finite loss")
    return dict(
        seed=seed,
        precision="bf16" if mixed else "fp32",
        seconds=elapsed,
        bytes_per_second=sum(y.numel() for _, y in pairs[10:]) / elapsed,
        peak_allocated_bytes=peak,
        initial_validation=first,
        final_validation=final,
        train_losses=values,
    )


def run(device, steps, seeds, batch_size=8):
    if steps <= 10 or seeds < 1 or batch_size < 1:
        raise ValueError("Need more than ten updates and positive seed and batch counts")
    deterministic()
    if device == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA device required")
    train, valid = corpus()
    modes = [False, True] if device == "cuda" else [False]
    checks = {"bf16" if m else "fp32": check_resume(2026, m, train, device) for m in modes}
    validation_rng = torch.Generator().manual_seed(7001)
    validation = [batch(valid, validation_rng, 8, 128, device) for _ in range(16)]
    trials = []
    for i in range(seeds):
        seed = 2026 + i
        rng = torch.Generator().manual_seed(seed + 1)
        pairs = [batch(train, rng, batch_size, 128, device) for _ in range(steps)]
        for mixed in modes[:: (-1 if i % 2 else 1)]:
            result = trial(seed, mixed, pairs, validation, device)
            trials.append(result)
            print({k: v for k, v in result.items() if k != "train_losses"}, flush=True)
        del pairs
    return dict(
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        steps=steps,
        warmup=10,
        targets_per_step=batch_size * 128,
        validation_targets=16384,
        sha256=SHA,
        resume=checks,
        trials=trials,
    )


def summary(data):
    for mode in data["resume"]:
        rows = [t for t in data["trials"] if t["precision"] == mode]

        def med(k):
            return statistics.median(t[k] for t in rows)

        peak = med("peak_allocated_bytes") / 2**20 if rows[0]["peak_allocated_bytes"] else None
        print(
            mode,
            "median targets/s",
            round(med("bytes_per_second")),
            "peak MiB",
            peak,
            "validation",
            med("initial_validation"),
            "to",
            med("final_validation"),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summary(json.loads(args.output.read_text()))
    else:
        if args.output.exists():
            parser.error("Choose a new output path")
        result = run(args.device, args.steps, args.seeds, args.batch_size)
        with args.output.open("x") as f:
            print(json.dumps(result, indent=2, allow_nan=False), file=f)
        summary(result)
