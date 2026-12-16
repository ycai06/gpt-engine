"""Resample whole seeds, preserving paired backends and all nine shapes."""

from collections import defaultdict
from math import exp, log
from random import Random
from statistics import fmean, quantiles

from .verify_joint import MAIN, check_main


def intervals(rows, draws=10000):
    blocks = defaultdict(list)
    for key, joint in rows.items():
        if key[-1] == "joint":
            sdpa = rows[(*key[:-1], "sdpa")]
            log_ratio = log(sdpa["observations"][-1][1] / joint["observations"][-1][1])
            delta = joint["evaluation"]["loss"] - sdpa["evaluation"]["loss"]
            blocks[key[0]].append((log_ratio, delta))
    if len(blocks) < 2 or any(len(block) != 9 for block in blocks.values()):
        raise ValueError("Expected at least two complete nine-shape seeds")
    means = [tuple(map(fmean, zip(*blocks[k]))) for k in sorted(blocks)]
    rng = Random(7400)
    samples = [tuple(map(fmean, zip(*rng.choices(means, k=len(means))))) for _ in range(draws)]
    for i, name in enumerate(("Geometric mean speedup", "Mean loss difference")):
        cuts = quantiles([s[i] for s in samples], n=40, method="inclusive")
        triple = fmean(s[i] for s in means), cuts[0], cuts[-1]
        yield name, tuple(map(exp, triple)) if not i else triple


if __name__ == "__main__":
    for label, (estimate, low, high) in intervals(check_main(MAIN)[1]):
        print(f"{label} {estimate:.7f} (95% bootstrap interval {low:.7f} to {high:.7f})")
