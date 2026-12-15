"""Time-bounded, matched-seed training with append-only JSONL records."""

import argparse
import gc
import json
import math
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .data import SHA, batch, corpus
from .model import GPT, Config
from .step import TrainingStep
from .train import loss_on

MODES = ("flash", "sdpa", "reference")
LONG_LENGTHS = (1024, 2048, 4096)
SHAPES = ((128, 4, 256), (256, 4, 256), (256, 8, 256), (128, 4, 512), (128, 4, 128), (192, 4, 256))


class StudyStopped(Exception):
    """An early stop with optional diagnostic fields."""

    def __init__(self, reason, **diagnostics):
        super().__init__(reason)
        self.diagnostics = diagnostics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--minutes", type=float, required=True, help="Whole-study wall-time budget")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, help="Updates per trial (default 10000)")
    budget.add_argument("--targets", type=int, help="Targets per trial, divisible by targets/update")
    parser.add_argument("--targets-per-update", type=int)
    parser.add_argument("--seed", type=int, default=5080, help="First seed")
    parser.add_argument("--seeds", type=int, help="Number of matched seed rounds")
    parser.add_argument("--graph", action="store_true")
    sweep = parser.add_mutually_exclusive_group()
    sweep.add_argument("--length-sweep", action="store_true", help="Historical 128/256/512 sweep")
    sweep.add_argument("--lengths", nargs="+", type=int, help="Explicit lengths for width 128, four layers")
    sweep.add_argument("--long-context", action="store_true", help="Sweep 1024, 2048 and 4096")
    parser.add_argument("--model-context", type=int, help="Position table size for matching a separate sweep")
    parser.add_argument("--backends", nargs="+", choices=MODES, help="Long sweeps default to flash and sdpa")
    parser.add_argument("--eval-length", type=int, default=128)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--eval-at-training-length", action="store_true")
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--memory-fraction", type=float, help="PyTorch allocator cap as a device fraction")
    parser.add_argument("--device", type=int, default=0, help="CUDA ordinal within visible devices")
    parser.add_argument("--min-free-mib", type=int, help="Minimum free VRAM before each trial")
    parser.add_argument("--max-idle-util", type=int, help="Maximum GPU utilization before each trial, in percent")
    parser.add_argument("--idle-samples", type=int, default=3, help="Consecutive quiet samples, one second apart")
    parser.add_argument("--idle-wait", type=float, default=0, help="Additional seconds to wait for a quiet GPU")
    parser.add_argument("--max-temperature", type=float, default=83)
    parser.add_argument("--max-other-sm", type=int, help="Maximum sampled SM utilization for any other process")
    parser.add_argument("--exclusive-compute", action="store_true", help="Reject unapproved CUDA PIDs")
    parser.add_argument("--allow-pid", action="append", type=int, default=[], help="Allow a known idle CUDA client")
    args = parser.parse_args(argv)
    explicit = args.long_context or args.lengths is not None
    lengths = LONG_LENGTHS if args.long_context else args.lengths
    args.shapes = (
        [(128, 4, length) for length in lengths]
        if explicit
        else [shape for shape in SHAPES if not args.length_sweep or shape[0] == 128]
    )
    lengths = [shape[2] for shape in args.shapes]
    if explicit and len(set(lengths)) != len(lengths):
        parser.error("Training lengths must be unique")
    args.backends = args.backends or (("flash", "sdpa") if explicit else MODES)
    if len(set(args.backends)) != len(args.backends):
        parser.error("Backends must be unique")
    if args.targets_per_update is None:
        args.targets_per_update = 4096 if explicit else 1024
    if any(length < 1 or args.targets_per_update < 1 or args.targets_per_update % length for length in lengths):
        parser.error("Each length must divide the positive targets per update")
    if args.targets is not None and (args.targets < 1 or args.targets % args.targets_per_update):
        parser.error("--targets must be a positive multiple of targets per update")
    if args.targets is not None:
        args.steps = args.targets // args.targets_per_update
    elif args.steps is None:
        args.steps = 10000
    if args.memory_fraction is None:
        args.memory_fraction = 0.15 if explicit else 0.075
    if not (
        0 < args.minutes <= 600 and 0 < args.memory_fraction <= 1 and
        0 < args.max_temperature <= 100 and 0 <= args.idle_wait < math.inf and
        min(args.steps, args.eval_length, args.eval_batches, args.log_every, args.idle_samples) >= 1 and
        0 <= args.seed < 2**63 - (args.seeds or 1) and
        args.device >= 0 and (args.seeds is None or args.seeds > 0) and
        (args.min_free_mib is None or args.min_free_mib >= 0) and
        (args.max_idle_util is None or 0 <= args.max_idle_util <= 100) and
        (args.max_other_sm is None or 0 <= args.max_other_sm <= 100) and
        all(pid > 0 for pid in args.allow_pid) and (args.exclusive_compute or not args.allow_pid)
    ):
        parser.error("Invalid budget, evaluation dimensions or GPU controls")
    if args.graph and args.steps < 4:
        parser.error("Graph mode needs at least four steps to exercise replay")
    if explicit and args.eval_length > min(lengths):
        parser.error("Common evaluation must fit every training length")
    required_context = max(args.eval_length, *lengths)
    if args.model_context is not None and args.model_context < required_context:
        parser.error("Position table must fit training and evaluation lengths")
    args.context = args.model_context if args.model_context is not None else max(512, required_context)
    args.eval_backend = "sdpa" if explicit else "reference"
    return args


def smi(*flags):
    return subprocess.check_output(
        ["nvidia-smi", *flags, "--format=csv,noheader,nounits"], text=True, timeout=10
    ).strip()


def telemetry(uuid):
    readings = smi("-i", uuid, "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.free")
    pids = smi("-i", uuid, "--query-compute-apps=pid")
    status = dict(zip(("celsius", "watts", "gpu_percent", "free_mib"), map(float, readings.split(",")), strict=True))
    return {**status, "other_compute_pids": sorted(int(pid) for pid in pids.splitlines() if int(pid) != os.getpid())}


def other_sm(index):
    result = subprocess.check_output(
        ["nvidia-smi", "pmon", "-i", index, "-s", "u", "-c", "1"], text=True, timeout=10
    )
    return {
        int(fields[1]): int(fields[3])
        for line in result.splitlines()
        if (fields := line.split()) and fields[0].isdigit() and len(fields) >= 4
        and fields[1].isdigit() and int(fields[1]) != os.getpid() and fields[3].isdigit()
    }


def within_other_load_limit(status, args):
    return args.max_other_sm is None or max(status["other_sm_percent"].values(), default=0) <= args.max_other_sm


def require_healthy(status, args):
    if status["celsius"] >= args.max_temperature:
        raise StudyStopped("temperature", gpu=status)
    if args.exclusive_compute and set(status["other_compute_pids"]) - set(args.allow_pid):
        raise StudyStopped("external_compute", gpu=status)
    if not within_other_load_limit(status, args):
        raise StudyStopped("external_load", gpu=status)


def wait_for_gpu(sample, args, deadline):
    gated = any((args.exclusive_compute, args.min_free_mib is not None,
                 args.max_idle_util is not None, args.max_other_sm is not None))
    qualified = 0
    status = None
    until = min(deadline, time.monotonic() + args.idle_wait + args.idle_samples)
    while time.monotonic() < deadline:
        status = sample()
        if time.monotonic() >= deadline:
            break
        if status["celsius"] >= args.max_temperature:
            raise StudyStopped("temperature", gpu=status)
        quiet = (
            (not args.exclusive_compute or not (set(status["other_compute_pids"]) - set(args.allow_pid)))
            and (args.min_free_mib is None or status["free_mib"] >= args.min_free_mib)
            and (args.max_idle_util is None or status["gpu_percent"] <= args.max_idle_util)
            and within_other_load_limit(status, args)
        )
        qualified = qualified + 1 if quiet else 0
        if not gated or qualified >= args.idle_samples:
            return status
        if time.monotonic() + 1 >= until or (not quiet and args.idle_wait == 0):
            break
        time.sleep(1)
    raise StudyStopped("deadline" if time.monotonic() >= deadline else "gpu_not_quiet", gpu=status)


def schedule(args, round_index):
    for position in range(len(args.shapes)):
        index = (position + round_index) % len(args.shapes)
        shape = args.shapes[index]
        offset = (round_index + index) % len(args.backends)
        yield shape, args.backends[offset:] + args.backends[:offset]


def validation_batches(tokens, length, args):
    sampler = torch.Generator().manual_seed(100)
    # Generate fixed validation data on the CPU. Transfers and evaluation are outside training timing.
    return [batch(tokens, sampler, max(1, args.targets_per_update // length), length, "cpu")
            for _ in range(args.eval_batches)]


@torch.no_grad()
def evaluate(model, pairs, backend):
    model.eval()
    try:
        return torch.stack([loss_on(model, tuple(x.cuda() for x in pair), backend) for pair in pairs]).mean().item()
    finally:
        model.train()


def trial(train, val, seed, shape, backend, args, stop, sample, emit):
    width, layers, length = shape
    size = args.targets_per_update // length
    cfg = Config(width, width // 32, layers, args.context)
    torch.manual_seed(seed)
    model = GPT(cfg).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True, capturable=args.graph)
    update = TrainingStep(model, optimizer, backend, args.graph)
    rng = torch.Generator().manual_seed(seed + 1)
    validation = validation_batches(val, args.eval_length, args)
    full_validation = (
        validation_batches(val, length, args)
        if args.eval_at_training_length and length != args.eval_length else None
    )
    info = {
        "seed": seed, "backend": backend, "config": asdict(cfg), "length": length, "batch": size,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    elapsed = 0.0
    train_peak = train_reserved = eval_peak = eval_reserved = 0
    torch.cuda.synchronize()
    for first in range(0, args.steps, args.log_every):
        last = min(first + args.log_every, args.steps)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        for _ in range(first, last):
            if time.monotonic() >= stop:
                raise StudyStopped("deadline")
            loss = update([batch(train, rng, size, length, "cuda")])
            # In the timed interval, check the host deadline each step. GPU telemetry
            # outside the interval avoids conflating subprocess overhead with training.
        value = loss.item()
        torch.cuda.synchronize()
        elapsed += time.monotonic() - started
        train_peak = max(train_peak, torch.cuda.max_memory_allocated())
        train_reserved = max(train_reserved, torch.cuda.max_memory_reserved())
        training_gpu = sample()
        require_healthy(training_gpu, args)
        torch.cuda.reset_peak_memory_stats()
        val_loss = evaluate(model, validation, args.eval_backend)
        full_loss = evaluate(model, full_validation, "sdpa") if full_validation else None
        eval_peak = max(eval_peak, torch.cuda.max_memory_allocated())
        eval_reserved = max(eval_reserved, torch.cuda.max_memory_reserved())
        if not all(math.isfinite(x) for x in (value, val_loss, full_loss) if x is not None):
            raise RuntimeError("Nonfinite loss")
        status = sample()
        require_healthy(status, args)
        emit(dict(
            **info, step=last, targets=last * args.targets_per_update,
            loss=value, validation=val_loss, validation_at_training_length=(val_loss if args.eval_at_training_length and length == args.eval_length
                                           else full_loss),
            seconds=elapsed, peak_bytes=train_peak, peak_reserved_bytes=train_reserved,
            eval_peak_bytes=eval_peak, eval_peak_reserved_bytes=eval_reserved, training_gpu=training_gpu, gpu=status,
        ))


def main():
    args = parse_args()
    import triton

    stop = time.monotonic() + 60 * args.minutes
    torch.cuda.set_device(args.device)
    props = torch.cuda.get_device_properties(args.device)
    uuid = str(props.uuid)
    if not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid

    index = smi("-i", uuid, "--query-gpu=index") if args.max_other_sm is not None else None

    def sample():
        status = telemetry(uuid)
        if index is not None:
            status["other_sm_percent"] = other_sm(index)
        return status

    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    train, val = corpus()
    with args.path.open("x") as stream:
        def emit(record):
            print(json.dumps(dict(timestamp=time.time(), **record), allow_nan=False), file=stream, flush=True)

        emit({
            "device": props.name, "gpu": sample(), "gpu_uuid": uuid, "total_vram_bytes": props.total_memory,
            "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__,
            "corpus": SHA, "steps": args.steps, "minutes": args.minutes, "seed": args.seed,
            "seeds": args.seeds, "eval_length": args.eval_length, "eval_backend": args.eval_backend,
            "eval_batches": args.eval_batches, "eval_at_training_length": args.eval_at_training_length,
            "context": args.context, "shapes": args.shapes, "graph": args.graph, "backends": args.backends,
            "targets_per_update": args.targets_per_update, "log_every": args.log_every,
            "memory_fraction": args.memory_fraction, "max_temperature": args.max_temperature,
            "min_free_mib": args.min_free_mib, "max_idle_util": args.max_idle_util,
            "idle_samples": args.idle_samples, "idle_wait": args.idle_wait,
            "exclusive_compute": args.exclusive_compute, "allow_pid": args.allow_pid,
            "max_other_sm": args.max_other_sm,
        })
        seed = args.seed
        active = {}
        study_baseline = None
        try:
            while args.seeds is None or seed < args.seed + args.seeds:
                for shape, backends in schedule(args, seed - args.seed):
                    for backend in backends:
                        active = dict(seed=seed, shape=shape, backend=backend)
                        # Retire all GPU work before releasing Python cycles
                        # and PyTorch's per-stream cuBLAS workspaces.
                        torch.cuda.synchronize()
                        gc.collect()
                        torch._C._cuda_clearCublasWorkspaces()
                        torch.cuda.empty_cache()
                        allocated = torch.cuda.memory_allocated()
                        reserved = torch.cuda.memory_reserved()
                        if study_baseline is None:
                            study_baseline = allocated
                        if allocated > study_baseline + 1024**2:
                            raise StudyStopped("retained_allocations", allocated_before_bytes=allocated,
                                               expected_allocated_bytes=study_baseline)
                        status = wait_for_gpu(sample, args, stop)
                        if time.monotonic() >= stop:
                            raise StudyStopped("deadline")
                        emit(dict(event="trial_start", **active, gpu=status,
                                  allocated_before_bytes=allocated, reserved_before_bytes=reserved))
                        trial(train, val, seed, shape, backend, args, stop, sample, emit)
                seed += 1
        except KeyboardInterrupt:
            emit(dict(event="stopped", reason="interrupted", **active))
            raise
        except StudyStopped as error:
            emit(dict(event="stopped", reason=str(error), **active, **error.diagnostics))
            print(f"Study stopped: {error}")
        except torch.cuda.OutOfMemoryError:
            emit(dict(event="stopped", reason="out_of_memory", **active))
            raise
        except (RuntimeError, subprocess.SubprocessError):
            emit(dict(event="stopped", reason="runtime_error", **active))
            raise
        else:
            emit(dict(event="finished", seed_rounds=seed - args.seed))


if __name__ == "__main__":
    main()
