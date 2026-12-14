"""Draw matched graph throughput observations using the bundled records."""

import argparse
import json
from pathlib import Path
from statistics import median

from .study_report import BACKENDS
from .verify import ROOT


def render(path):
    header, *rows = map(json.loads, path.read_text().splitlines())
    rows = [r for r in rows if r["step"] == header["steps"]]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="440" viewBox="0 0 900 440" role="img" aria-labelledby="title desc">',
        '<title id="title">Training throughput with CUDA graph replay</title>',
        '<desc id="desc">Each row shows seven runs and their median. At length 512 custom tiled attention leads both other backends.</desc>',
        '<rect width="900" height="440" fill="#000000"/>',
        "<style>text{font:14px system-ui,sans-serif;fill:#FFFFFF}.num{font:14px monospace}.sub{fill:#808080}.title{font:bold 20px system-ui,sans-serif}</style>",
        '<text x="24" y="34" class="title">Training throughput with CUDA graph replay</text>',
        '<text x="24" y="60" class="sub">RTX 5080 · 1,024 targets per update · 7 seeds per row · vertical bar marks the median</text>',
        '<text x="870" y="92" text-anchor="end" class="sub">Median</text>',
    ]
    rates = [r["step"] * 1024 / r["seconds"] / 1000 for r in rows]
    low = int(min(rates) // 50) * 50
    high = int(max(rates) // 50 + 1) * 50

    def x(rate):
        return round(215 + 545 * (rate - low) / (high - low), 2)

    for tick in range(low, high + 1, 50 if high - low <= 500 else 100):
        svg.append(f'<path d="M{x(tick)} 104V393" stroke="#303030"/>')
        svg.append(f'<text x="{x(tick)}" y="92" text-anchor="middle" class="num">{tick}k</text>')
    for group, length in enumerate((128, 256, 512)):
        y = 123 + group * 100
        svg.append(f'<text x="24" y="{y + 33}" class="num">{length} B</text>')
        for offset, (backend, label) in enumerate(zip(BACKENDS, ("Reference", "Custom", "SDPA"))):
            center = y + 28 * offset
            points = [
                v for r, v in zip(rows, rates) if r["length"] == length and r["backend"] == backend
            ]
            if len(points) != 7:
                raise ValueError("Expected seven seeds per group")
            mid = median(points)
            svg.append(f'<text x="99" y="{center + 5}">{label}</text>')
            for i, rate in enumerate(points):
                svg.append(
                    f'<circle cx="{x(rate)}" cy="{center + (i - 3) * 2}" r="3" fill="#808080"/>'
                )
            svg.append(f'<path d="M{x(mid)} {center - 10}v20" stroke="#FFFFFF" stroke-width="2"/>')
            svg.append(
                f'<text x="870" y="{center + 5}" text-anchor="end" class="num">{mid:.1f}k</text>'
            )
        if group < 2:
            svg.append(f'<path d="M24 {y + 78}H874" stroke="#303030"/>')
    svg.append('<text x="488" y="423" text-anchor="middle">Training targets per second</text>')
    return "\n".join(svg + ["</svg>"]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "flash-graph.svg")
    parser.parse_args().output.write_text(render(ROOT / "flash-graph.jsonl"))
