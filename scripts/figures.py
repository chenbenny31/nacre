"""Draw the two break-even figures of design §10.4 from the run files.

BE-1: GPU-seconds per solved problem against the number of queries, into the test session.
BE-2: seconds of waiting per solved problem, into the latency session.
Each is written as SVG, and as PDF when inkscape is installed.
"""

import argparse
import math
import pathlib
import shutil
import subprocess
import sys

import numpy
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nacre import analyze, freeze, latency_summary  # noqa: E402
from nacre.analyze import PLAN  # noqa: E402

# The documented two-hue palette: the hue names the model, the label names the sampling.
BASE, DISTILLED = "#257de0", "#f47230"
INK, SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLOURS = {"S0": BASE, "S1": BASE, "S2": DISTILLED, "S3": DISTILLED}
LABELS = {
    "S0": "S0: base, 1 answer",
    "S1": "S1: base, best of 8",
    "S2": "S2: distilled, 1 answer",
    "S3": "S3: distilled, best of 8",
}
# Design §10.1: the pairs whose break-even points are read together.
PAIRS = (("S2", "S1"), ("S2", "S0"), ("S3", "S1"))
# Drawn small, so that the text keeps a readable size when the figure fills a text column.
WIDTH, HEIGHT = 640, 420
LEFT, RIGHT, TOP, BOTTOM = 50, 210, 58, 56
LOW_POWER, HIGH_POWER = 1, 6
STEPS = 120
LABEL_GAP = 18


def curves(rates: dict, costs: dict, one_time: float) -> dict:
    """Cost per solved problem of each strategy at each number of queries, with its interval."""
    bootstrap = analyze.Bootstrap(numpy.arange(len(rates["S0"])))
    queries = numpy.logspace(LOW_POWER, HIGH_POWER, STEPS + 1)
    drawn = {}
    for strategy in PLAN:
        # Only the distilled model carries the one-time cost.
        paid_once = one_time if strategy in ("S2", "S3") else 0.0
        spent = (paid_once + queries * costs[strategy]) / queries
        resampled = rates[strategy][bootstrap.draws].mean(axis=1)
        with numpy.errstate(divide="ignore"):
            every = spent[None, :] / resampled[:, None]
        low, high = numpy.percentile(every, [2.5, 97.5], axis=0)
        drawn[strategy] = (spent / rates[strategy].mean(), low, high)
    return {"queries": queries, "lines": drawn}


def figure(
    rates: dict, costs: dict, one_time: float, unit: str, decimals: int, note: str
) -> str:
    data = curves(rates, costs, one_time)
    queries, lines = data["queries"], data["lines"]
    # What a solved problem costs once the one-time cost no longer counts.
    settled = {strategy: costs[strategy] / rates[strategy].mean() for strategy in PLAN}
    # Room below the lowest line for the notes, and a little above the highest point.
    low_power = math.log10(min(settled.values()) / 6)
    high_power = math.log10(max(line[0][0] for line in lines.values()) * 1.3)
    plot_width, plot_height = WIDTH - LEFT - RIGHT, HEIGHT - TOP - BOTTOM
    floor = TOP + plot_height

    def x(value: float) -> float:
        return LEFT + plot_width * (math.log10(value) - LOW_POWER) / (HIGH_POWER - LOW_POWER)

    def y(value: float) -> float:
        share = (math.log10(value) - low_power) / (high_power - low_power)
        return TOP + plot_height * (1 - min(max(share, 0.0), 1.0))

    parts = [
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
        f'<clipPath id="plot"><rect x="{LEFT}" y="{TOP}" width="{plot_width}" '
        f'height="{plot_height}"/></clipPath>',
    ]
    parts.append(
        f'<line x1="{LEFT}" x2="{LEFT + plot_width}" y1="{floor}" y2="{floor}" '
        f'stroke="{AXIS}" stroke-width="1"/>'
    )
    for power in range(math.ceil(low_power), math.floor(high_power) + 1):
        colour = GRID
        parts.append(
            f'<line x1="{LEFT}" x2="{LEFT + plot_width}" y1="{y(10**power):.1f}" '
            f'y2="{y(10**power):.1f}" stroke="{colour}" stroke-width="1"/>'
            f'<text x="{LEFT - 8}" y="{y(10**power) + 4:.1f}" text-anchor="end" class="tick">'
            f"{10**power:g}</text>"
        )
    names = {1: "10", 2: "100", 3: "1K", 4: "10K", 5: "100K", 6: "1M"}
    for power in range(LOW_POWER, HIGH_POWER + 1):
        parts.append(
            f'<line x1="{x(10**power):.1f}" x2="{x(10**power):.1f}" y1="{floor}" '
            f'y2="{floor + 5}" stroke="{AXIS}" stroke-width="1"/>'
            f'<text x="{x(10**power):.1f}" y="{floor + 20}" text-anchor="middle" class="tick">'
            f"{names[power]}</text>"
        )
    parts.append(
        f'<text x="{LEFT + plot_width / 2:.1f}" y="{HEIGHT - 14}" text-anchor="middle" '
        f'class="axis">Queries answered</text>'
        f'<text x="10" y="{TOP - 34}" class="axis">{unit}</text>'
    )
    for strategy, (centre, low, high) in lines.items():
        upper = " ".join(f"{x(n):.1f},{y(value):.1f}" for n, value in zip(queries, high))
        lower = " ".join(
            f"{x(n):.1f},{y(value):.1f}" for n, value in zip(queries[::-1], low[::-1])
        )
        parts.append(
            f'<polygon points="{upper} {lower}" fill="{COLOURS[strategy]}" fill-opacity="0.10" '
            f'clip-path="url(#plot)"/>'
        )
    for strategy, (centre, _, _) in lines.items():
        points = " ".join(f"{x(n):.1f},{y(value):.1f}" for n, value in zip(queries, centre))
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{COLOURS[strategy]}" '
            f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round" '
            f'clip-path="url(#plot)"/>'
        )
    # Each line is named at its right end; names that would touch are moved apart on leaders.
    ends = sorted(((y(line[0][-1]), strategy) for strategy, line in lines.items()))
    placed = []
    for position, strategy in ends:
        if placed and position - placed[-1][0] < LABEL_GAP:
            position = placed[-1][0] + LABEL_GAP
        placed.append((position, strategy))
    shift = max(0.0, placed[-1][0] - (floor - 4))
    for position, strategy in placed:
        position -= shift
        end = y(lines[strategy][0][-1])
        parts.append(
            f'<path d="M{LEFT + plot_width + 2},{end:.1f} L{LEFT + plot_width + 14},'
            f'{position:.1f}" stroke="{AXIS}" stroke-width="1" fill="none"/>'
            f'<circle cx="{LEFT + plot_width + 21}" cy="{position:.1f}" r="4" '
            f'fill="{COLOURS[strategy]}"/>'
            f'<text x="{LEFT + plot_width + 30}" y="{position + 4:.1f}" class="name">'
            f"{LABELS[strategy]} · {settled[strategy]:.{decimals}f}</text>"
        )
    # The break-even points of the three pairs, where they exist inside the plot.
    notes = []
    for trained, other in PAIRS:
        point = float(
            analyze.break_even(
                one_time, rates[trained].mean(), costs[trained], rates[other].mean(), costs[other]
            )
        )
        text = "none" if math.isinf(point) else f"{point:,.0f}"
        notes.append(f"{trained} against {other}: {text}")
        if 10**LOW_POWER <= point <= 10**HIGH_POWER:
            level = costs[other] / rates[other].mean()
            parts.append(
                f'<circle cx="{x(point):.1f}" cy="{y(level):.1f}" r="5" fill="{INK}" '
                f'stroke="#ffffff" stroke-width="2"/>'
            )
    parts.append(
        f'<text x="{LEFT + 8}" y="{floor - 28}" class="note">Dots: break-even points.</text>'
        f'<text x="{LEFT + 8}" y="{floor - 11}" class="note">{note}</text>'
    )
    print("break-even, queries: " + "; ".join(notes))
    parts.append(
        f'<rect x="{LEFT}" y="{TOP - 24}" width="12" height="12" rx="3" fill="{BASE}"/>'
        f'<text x="{LEFT + 18}" y="{TOP - 13}" class="name">Base model</text>'
        f'<rect x="{LEFT + 120}" y="{TOP - 24}" width="12" height="12" rx="3" '
        f'fill="{DISTILLED}"/>'
        f'<text x="{LEFT + 138}" y="{TOP - 13}" class="name">Distilled model</text>'
        f'<text x="{LEFT + plot_width + 30}" y="{TOP - 13}" class="note">'
        f"settles at</text>"
    )
    style = (
        "<style>text { font-family: Inter, 'Noto Sans', sans-serif; }"
        f".tick {{ font-size: 12px; fill: {SECONDARY}; }}"
        f".axis {{ font-size: 13px; fill: {SECONDARY}; }}"
        f".name {{ font-size: 13px; fill: {INK}; }}"
        f".note {{ font-size: 12px; fill: {SECONDARY}; }}</style>"
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}">{style}{"".join(parts)}</svg>\n'
    )


def write(directory: pathlib.Path, name: str, svg: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.svg"
    path.write_text(svg)
    if shutil.which("inkscape"):
        subprocess.run(
            ["inkscape", str(path), f"--export-filename={path.with_suffix('.pdf')}"],
            check=True,
            capture_output=True,
        )
    print(f"written: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-session", required=True)
    parser.add_argument("--latency-session", required=True)
    arguments = parser.parse_args()
    frozen = yaml.safe_load(freeze.FROZEN_PATH.read_text())
    test_session = pathlib.Path(arguments.test_session)
    latency_session = pathlib.Path(arguments.latency_session)
    cells = analyze.read_cells(test_session, frozen)
    rates = {name: cells[key].per_problem("selected_pass") for name, key in PLAN.items()}
    per_seed = analyze.query_costs(test_session, frozen, cells)
    costs = {name: float(numpy.mean(per_seed[key])) for name, key in PLAN.items()}
    one_time = frozen["one_time_cost"]
    gpu_seconds = sum(one_time[part] for part in analyze.GPU_PARTS)
    interval_note = "Shaded: 95% interval, test problems resampled."
    write(
        test_session / "figures",
        "break_even_gpu_seconds",
        figure(rates, costs, gpu_seconds, "GPU-seconds per solved problem", 2, interval_note),
    )
    by_strategy = latency_summary.read_rows(latency_session)
    waits = {
        strategy: float(numpy.mean([row["wait_seconds"] for row in by_strategy[strategy]]))
        for strategy in PLAN
    }
    write(
        latency_session / "figures",
        "break_even_wait_seconds",
        figure(
            rates,
            waits,
            gpu_seconds + one_time["filter_seconds"],
            "Seconds of waiting per solved problem",
            1,
            interval_note,
        ),
    )


if __name__ == "__main__":
    main()
