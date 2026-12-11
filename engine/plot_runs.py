"""Write the monochrome timing figure from the published trial records."""

import json
from statistics import median
from pathlib import Path
from .time_to_loss import report

ROOT = Path(__file__).resolve().parents[1] / "reports"


def draw():
    path = ROOT / "time-to-loss.jsonl"
    report(path)
    trials = [json.loads(line) for line in path.read_text().splitlines()[1:]]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="304" viewBox="0 0 840 304">',
        "<title>Time until validation loss reaches 3.0 nats per byte</title>",
        '<rect width="840" height="304" fill="#000000" rx="12"/>',
        '<g font-family="Arial, sans-serif" fill="#FFFFFF">',
        '<text x="25" y="35" font-size="20" font-weight="bold">Time to validation loss ≤ 3.0</text>',
        '<text x="25" y="59" font-size="14" fill="#BDBDBD">Seconds including sampling and validation  ·  Four seeds per setting  ·  Lower is better</text>',
        '<text x="815" y="88" font-size="13" text-anchor="end">Median</text>',
    ]

    def x(t):
        return 215 + (t - 0.6) * 900

    for i in range(6):
        t = 0.6 + 0.1 * i
        svg.append(
            f'<path d="M{x(t)} 95 V265" stroke="#303030"/><text x="{x(t)}" y="285" text-anchor="middle" font-size="13" fill="#BDBDBD">{t:.1f}</text>'
        )
    for i, (b, m) in enumerate([(8, False), (8, True), (32, False), (32, True)]):
        ts = [
            r["observations"][-1]["seconds"]
            for r in trials
            if r["batch_size"] == b and r["bf16"] == m
        ]
        y = 113 + i * 44
        name = "BF16" if m else "FP32"
        svg.append(
            f'<text x="25" y="{y + 5}" font-size="16">Batch {b}  ·  {name}</text>'
        )
        svg.append(
            f'<path d="M{x(min(ts))} {y} H{x(max(ts))}" stroke="#808080" stroke-width="2"/>'
        )
        for seed, t in enumerate(ts):
            svg.append(
                f'<circle cx="{x(t)}" cy="{y - 10.5 + 7 * seed}" r="3.3" fill="#FFFFFF"><title>Seed {2030 + seed}, {t:.4f} s</title></circle>'
            )
        svg.append(
            f'<text x="815" y="{y + 5}" text-anchor="end" font-size="16" font-family="monospace">{median(ts):.3f} s</text>'
        )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "time-to-loss.svg").write_text(draw())
