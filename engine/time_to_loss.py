"""Compare observed time to validation loss <= 3.0, checking every 10 steps."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

MODES = [(8, False), (32, True), (32, False), (8, True)]
TARGET = 3.0
LIMIT = 200
INTERVAL = 10


def measure(seed, size, mixed, training, validation):
    import torch

    from .data import batch
    from .precision_study import evaluate, make, update

    model, opt = make(seed, "cuda")
    rng = torch.Generator().manual_seed(seed + 1)
    samples = []
    compute = 0.0
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(INTERVAL, LIMIT + 1, INTERVAL):
        begin = time.perf_counter()
        for _ in range(INTERVAL):
            update(model, opt, batch(training, rng, size, 128, "cuda"), mixed)
        torch.cuda.synchronize()
        compute += time.perf_counter() - begin
        loss = evaluate(model, validation)
        elapsed = time.perf_counter() - start
        if not math.isfinite(loss):
            raise RuntimeError("Non-finite validation loss")
        samples.append(dict(step=step, validation=loss, seconds=elapsed, training_seconds=compute))
        if loss <= TARGET:
            break
    return dict(
        seed=seed,
        batch_size=size,
        bf16=mixed,
        reached=loss <= TARGET,
        observations=samples,
    )


def run(output):
    import torch

    from .data import SHA, batch, corpus
    from .precision_study import deterministic, evaluate, make, update

    deterministic()
    train, valid = corpus()
    rng = torch.Generator().manual_seed(7001)
    validation = [batch(valid, rng, 8, 128, "cuda") for _ in range(16)]
    # Prime each shape and precision using disposable weights and separate seeds.
    for size, mixed in MODES:
        model, opt = make(9000, "cuda")
        sampler = torch.Generator().manual_seed(9001)
        for _ in range(5):
            update(model, opt, batch(train, sampler, size, 128, "cuda"), mixed)
        evaluate(model, validation)
        del model, opt
    with output.open("x") as stream:
        print(
            json.dumps(
                dict(
                    threshold=TARGET,
                    limit=LIMIT,
                    interval=INTERVAL,
                    sha=SHA,
                    device=torch.cuda.get_device_name(),
                    torch=str(torch.__version__),
                )
            ),
            file=stream,
        )
        for i in range(4):
            for size, mixed in MODES[i:] + MODES[:i]:
                trial = measure(2030 + i, size, mixed, train, validation)
                print(json.dumps(trial, allow_nan=False), file=stream, flush=True)


def load_trials(path):
    header, *rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected = {(s, b, m) for s in range(2030, 2034) for b, m in MODES}
    if (
        len(rows) != len(expected)
        or {(t["seed"], t["batch_size"], t["bf16"]) for t in rows} != expected
    ):
        raise ValueError("Missing or duplicate trials")
    if (header["threshold"], header["interval"], header["limit"]) != (
        TARGET,
        INTERVAL,
        LIMIT,
    ):
        raise ValueError("Wrong protocol")
    for r in rows:
        obs = r["observations"]
        if (
            not obs
            or len(obs) > LIMIT // INTERVAL
            or any(
                o["step"] != i * INTERVAL
                or not math.isfinite(o["validation"])
                or not math.isfinite(o["seconds"])
                or not 0 < o["training_seconds"] <= o["seconds"]
                for i, o in enumerate(obs, 1)
            )
        ):
            raise ValueError("Unexpected observation")
        for prev, cur in zip(obs, obs[1:]):
            if any(cur[k] <= prev[k] for k in ("seconds", "training_seconds")):
                raise ValueError("Non-increasing elapsed time")
        if any(o["validation"] <= TARGET for o in obs[:-1]) or r["reached"] != (
            obs[-1]["validation"] <= TARGET
        ):
            raise ValueError("Incorrect first crossing")
        if not r["reached"] and obs[-1]["step"] != LIMIT:
            raise ValueError("Early termination")
    return rows


def report(path):
    rows = load_trials(path)
    summary = []
    for size, mixed in MODES:
        trials = [t for t in rows if (t["batch_size"], t["bf16"]) == (size, mixed)]
        reached = [t["observations"][-1] for t in trials if t["reached"]]
        result = {"batch": size, "precision": "bf16" if mixed else "fp32", "reached": len(reached)}
        summary.append(result)
        if len(reached) == 4:
            result.update(
                {
                    k: statistics.median(t[k] for t in reached)
                    for k in ["seconds", "training_seconds", "step"]
                }
            )

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        run(args.file)
    print(json.dumps(report(args.file), indent=2))
