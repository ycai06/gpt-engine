"""Render paired BF16 training speedups from complete precision trials."""

import argparse
from pathlib import Path
from statistics import median

from .mixed_report import load_trials

ROOT = Path(__file__).resolve().parents[1] / "reports"


def render(path):
    header, trials = load_trials(path, expected_seeds=9)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 500" width="900" height="500" role="img" aria-labelledby="title desc">',
        '<title id="title">BF16 speedup over FP32 with custom attention</title>',
        '<desc id="desc">Each point compares two runs at the same seed, model size and length. Higher values mean faster training with BF16.</desc>',
        '<rect width="900" height="500" fill="#000000"/>',
        "<style>text{font:14px system-ui,sans-serif;fill:#FFFFFF}.num{font:14px monospace}.sub{fill:#808080}.title{font:bold 20px system-ui,sans-serif}</style>",
        '<text x="24" y="36" class="title">BF16 speedup over FP32 with custom attention</text>',
        '<text x="24" y="63" class="sub">RTX 5080 · CUDA graphs · 12,000 updates · 9 paired seeds per row</text>',
        '<text x="24" y="107">Parameters</text>',
        '<text x="145" y="107">Length</text>',
        '<text x="870" y="107" text-anchor="end">Median</text>',
    ]

    def x(speed):
        return round(240 + (speed - 1) * 260, 2)

    for tick in (1, 1.5, 2, 2.5, 3):
        svg.append(f'<path d="M{x(tick)} 120V449" stroke="#303030"/>')
        svg.append(f'<text x="{x(tick)}" y="107" text-anchor="middle" class="num">{tick}×</text>')

    for group, (width, layers) in enumerate(((128, 4), (256, 8), (384, 8))):
        y = 139 + group * 112
        for row, length in enumerate((256, 512, 1024)):
            cy = y + 34 * row
            ratios = []
            for seed in range(header["start"], header["start"] + 9):
                key = (seed, width, layers, length)
                fp = trials[(*key, "flash-fp32")]
                bf = trials[(*key, "flash-bf16")]
                ratios.append(fp["observations"][-1][1] / bf["observations"][-1][1])
            mid = median(ratios)
            if row == 1:
                params = fp["parameters"] / 1e6
                svg.append(f'<text x="24" y="{cy + 5}" class="num">{params:.2f}M</text>')
            svg.append(f'<text x="193" y="{cy + 5}" text-anchor="end" class="num">{length}</text>')
            for i, ratio in enumerate(ratios):
                svg.append(
                    f'<circle cx="{x(ratio)}" cy="{cy + (i - 4) * 2}" r="2.5" fill="#808080"/>'
                )
            svg.append(f'<path d="M{x(mid)} {cy - 11}v22" stroke="#FFFFFF" stroke-width="2"/>')
            svg.append(
                f'<text x="870" y="{cy + 5}" text-anchor="end" class="num">{mid:.2f}×</text>'
            )
        if group < 2:
            svg.append(f'<path d="M24 {y + 90}H875" stroke="#303030"/>')
    svg.append(
        '<text x="480" y="480" text-anchor="middle">FP32 training seconds ÷ BF16 training seconds</text>'
    )
    return "\n".join(svg + ["</svg>"]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "mixed-speed.svg")
    parser.parse_args().output.write_text(render(ROOT / "mixed-main.jsonl"))
