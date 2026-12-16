"""Render paired training times for joint backward versus packed SDPA."""

import argparse
from html import escape
from math import ceil, floor, log10
from pathlib import Path

from .joint_report import JOBS_PER_SEED, comparisons, load_trials

ROOT = Path(__file__).resolve().parents[1] / "reports"


def _ticks(rows):
    """Include parity and all extrema, with around six readable tick labels."""
    low = min(0.95, *(row["min_speedup"] for row in rows))
    high = max(1.05, *(row["max_speedup"] for row in rows))
    span = high - low
    base = 10 ** floor(log10(span / 5))
    step = next(n * base for n in (1, 2, 5, 10) if n * base >= span / 6)
    return [1 + k * step for k in range(floor((low - 1) / step), ceil((high - 1) / step) + 1)]


def _points(pairs):
    """Spread nearby points vertically without moving any ratios along the x-axis."""
    placed = []
    for x, seed, ratio in sorted(pairs):
        lanes = [0, -5, 5, -10, 10, -14, 14]
        nearby = [(px, py) for px, py in placed if x - px < 5]

        def clearance(y, x=x, nearby=nearby):
            return min(((x - px) ** 2 + (y - py) ** 2 for px, py in nearby), default=25)

        y = max(lanes, key=lambda lane: min(25, clearance(lane)))
        placed.append((x, y))
        yield x, y, seed, ratio


def render(path, expected_seeds=None):
    header, trials = load_trials(path, expected_seeds)
    count, partial = divmod(len(trials), JOBS_PER_SEED)
    if not count or partial:
        raise ValueError("plot requires complete seed rounds for all nine shapes")
    rows = [row for row in comparisons(header, trials) if row["baseline"] == "sdpa"]
    ticks = _ticks(rows)

    def x(ratio):
        return round(215 + 525 * (ratio - ticks[0]) / (ticks[-1] - ticks[0]), 2)

    title = "Joint backward vs. SDPA"
    device = escape(header["device"].removeprefix("NVIDIA GeForce "))
    svg = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 552" width="960" height="552" '
            'role="img" aria-labelledby="title desc">'
        ),
        f'<title id="title">{title}</title>',
        (
            '<desc id="desc">Each dot compares training time at one seed. The white marker shows '
            "the median ratio. Values above one favor joint backward.</desc>"
        ),
        '<rect width="960" height="552" fill="#000000"/>',
        (
            "<style>text{font:14px system-ui,sans-serif;fill:#FFFFFF}"
            ".num{font:14px monospace}.sub{fill:#808080}.title{font:bold 22px system-ui,sans-serif}"
            ".grid{stroke:#303030}.median{stroke:#FFFFFF;stroke-width:2.5}</style>"
        ),
        f'<text x="24" y="36" class="title">{title}</text>',
        (
            f'<text x="24" y="62" class="sub">{device} · Packed BF16 · {header["steps"]:,} updates '
            f"· {count} paired seeds per row</text>"
        ),
        '<circle cx="779" cy="57" r="3" fill="#808080"/>',
        '<text x="791" y="62">Seed</text>',
        '<path d="M861 49v16" stroke="#FFFFFF" stroke-width="2.5"/>',
        '<text x="874" y="62">Median</text>',
        '<text x="24" y="103">Parameters</text>',
        '<text x="166" y="103" text-anchor="end">Tokens</text>',
        '<text x="854" y="103" text-anchor="end">Median</text>',
        '<text x="936" y="103" text-anchor="end">Wins</text>',
    ]
    for tick in ticks:
        line = 'stroke="#FFFFFF" stroke-dasharray="3 5"' if tick == 1 else 'class="grid"'
        svg.append(f'<path d="M{x(tick)} 117V489" {line}/>')
        svg.append(
            f'<text x="{x(tick)}" y="103" text-anchor="middle" class="num">{tick:.2f}×</text>'
        )

    for i, row in enumerate(rows):
        y = 138 + 38 * i + 13 * (i // 3)
        shape = row["width"], row["layers"], row["length"]
        if i % 3 == 1:
            label = f"{row['parameters'] / 1e6:.2f}M"
            svg.append(f'<text x="24" y="{y + 5}" class="num">{label}</text>')
        if i in (3, 6):
            svg.append(f'<path d="M24 {y - 26}H936" class="grid"/>')
        for right, value in (
            (166, row["length"]),
            (854, f"{row['median_speedup']:.3f}×"),
            (936, f"{row['wins']}/{count}"),
        ):
            svg.append(
                f'<text x="{right}" y="{y + 5}" text-anchor="end" class="num">{value}</text>'
            )
        pairs = []
        for seed in row["seed_ids"]:
            joint = trials[(seed, *shape, "joint")]["observations"][-1][1]
            sdpa = trials[(seed, *shape, "sdpa")]["observations"][-1][1]
            ratio = sdpa / joint
            pairs.append((x(ratio), seed, ratio))
        for px, dy, seed, ratio in _points(pairs):
            svg.append(
                f'<circle class="seed" cx="{px}" cy="{y + dy}" r="2.3" fill="#808080">'
                f"<title>Seed {seed} · {ratio:.5f}×</title></circle>"
            )
        svg.append(f'<path d="M{x(row["median_speedup"])} {y - 16}v32" class="median"/>')
    svg.extend(
        [
            '<path d="M24 501H936" class="grid"/>',
            '<text x="24" y="532">SDPA training seconds ÷ joint training seconds</text>',
            '<text x="936" y="532" text-anchor="end" class="sub">Above 1.00× favors joint backward</text>',
            "</svg>",
        ]
    )
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=ROOT / "joint-main.jsonl")
    parser.add_argument("--expected-seeds", type=int)
    parser.add_argument("--output", type=Path, default=ROOT / "joint.svg")
    args = parser.parse_args()
    try:
        args.output.write_text(render(args.path, args.expected_seeds), encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))
