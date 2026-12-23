"""Compression study: draw the chart for docs/compression-study.md.

Run it in the conversion environment, after the accuracy, speed and memory scripts:
    .venv-coreml/bin/python src/study_chart.py

It only reads the results in outputs/study/, so the chart always shows the measured numbers. It
also applies the rule: the smallest version that passes the accuracy and speed limits is marked
as recommended.
Output: docs/compression-study-chart.png
"""

import json
import statistics

import matplotlib

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path as Outline

from study_accuracy import MAX_MEAN_DIFF, OUT_DIR
from study_check_versions import PROJECT_ROOT
from study_speed import MAX_SLOWDOWN, RULE_UNITS

CHART = PROJECT_ROOT / "docs" / "compression-study-chart.png"
DPI = 200

# Largest file first.
NAMES = {
    "float16": "float16",
    "int8": "int8",
    "palette8": "8-bit palette",
    "palette6": "6-bit palette",
    "linear4": "4-bit linear",
    "palette4": "4-bit palette",
}
IN_THE_APP = "int8"
PASSES, FAILS, BROKEN_LIMIT = "#257de0", "#9c9c9c", "#dc3c3d"
INK, SOFT_INK, AXIS = "#191919", "#666666", "#c2c2c2"


def load_results() -> dict[str, dict]:
    """The four numbers per version that the chart shows, and whether it is accurate enough."""
    accuracy = json.loads((OUT_DIR / "accuracy.json").read_text())["results"]
    speed = json.loads((OUT_DIR / "speed.json").read_text())["tests"]
    memory = json.loads((OUT_DIR / "memory.json").read_text())
    results = {}
    for version in NAMES:
        results[version] = {
            "accurate": all(r["pass"] for r in accuracy if r["version"] == version),
            "size": memory["sizes"][version]["mlpackage"],
            "error": max(r["mean"] for r in accuracy if r["version"] == version),
            "time": statistics.median(t["median_ms"] for t in speed
                                      if t["version"] == version and t["units"] == RULE_UNITS),
            "memory": statistics.median(t["total"] for t in memory["tests"]
                                        if (t["version"], t["units"], t["load"])
                                        == (version, RULE_UNITS, "later")),
        }
    return results


def apply_rule(results: dict[str, dict], time_limit: float) -> dict[str, str]:
    """Say for every version whether it passes, and recommend the smallest one that does."""
    verdicts = {}
    for version, r in results.items():
        failed = [name for name, passed in (("accuracy", r["accurate"]),
                                            ("speed", r["time"] <= time_limit)) if not passed]
        verdicts[version] = "fails: " + " and ".join(failed) if failed else "passes"
    passing = [version for version, verdict in verdicts.items() if verdict == "passes"]
    if IN_THE_APP in passing:
        verdicts[IN_THE_APP] += " (in the app today)"
    verdicts[min(passing, key=lambda version: results[version]["size"])] += ", recommended"
    return verdicts


def draw_bar(ax, y: float, value: float, colour: str, cut: bool) -> None:
    """A thin bar with a rounded end. `cut` adds two gaps: the real value is off the scale."""
    box = ax.get_window_extent()
    per_px_x = ax.get_xlim()[1] / box.width
    per_px_y = abs(ax.get_ylim()[1] - ax.get_ylim()[0]) / box.height
    half, rx, ry = 0.19, 9 * per_px_x, 9 * per_px_y
    top, bottom = y - half, y + half
    points = [(0, top), (value - rx, top), (value, top), (value, top + ry), (value, bottom - ry),
              (value, bottom), (value - rx, bottom), (0, bottom), (0, top)]
    codes = [Outline.MOVETO, Outline.LINETO, Outline.CURVE3, Outline.CURVE3, Outline.LINETO,
             Outline.CURVE3, Outline.CURVE3, Outline.LINETO, Outline.CLOSEPOLY]
    ax.add_patch(PathPatch(Outline(points, codes), facecolor=colour, linewidth=0, zorder=2))
    for step in (0, 1) if cut else ():
        x, wide, slant = value - (60 - 20 * step) * per_px_x, 8 * per_px_x, 14 * per_px_x
        ax.add_patch(Polygon([(x, bottom + 0.02), (x + wide, bottom + 0.02),
                              (x + wide + slant, top - 0.02), (x + slant, top - 0.02)],
                             facecolor="white", linewidth=0, zorder=3))


def main() -> None:
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    results = load_results()
    time_limit = results["float16"]["time"] * MAX_SLOWDOWN
    verdicts = apply_rule(results, time_limit)
    footnotes = []
    # key, heading, unit, end of the scale, number format, limit
    panels = [
        ("size", "Size on disk", "MB", 66, "{:.1f}", None),
        ("error", "Depth error", "largest mean difference", 0.043, "{:.4f}", MAX_MEAN_DIFF),
        ("time", "Time per photo", "milliseconds", 104, "{:.1f}", time_limit),
        ("memory", "Peak memory", "MB added by the model", 250, "{:.0f}", None),
    ]
    fig = plt.figure(figsize=(11, 5.1), dpi=DPI, facecolor="white")
    left, right, gap, low, high = 0.178, 0.99, 0.022, 0.095, 0.70
    width = (right - left - gap * (len(panels) - 1)) / len(panels)

    for i, (key, heading, unit, scale_end, number, limit) in enumerate(panels):
        ax = fig.add_axes((left + i * (width + gap), low, width, high - low))
        ax.set_xlim(0, scale_end)
        ax.set_ylim(len(NAMES) - 0.5, -0.85)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color(AXIS)
        ax.text(0, 1.115, heading, transform=ax.transAxes, fontsize=11.5, weight="bold", color=INK)
        ax.text(0, 1.045, unit, transform=ax.transAxes, fontsize=10, color=SOFT_INK)
        for y, version in enumerate(NAMES):
            value = results[version][key]
            cut = value > scale_end
            shown = scale_end * 0.72 if cut else value
            over_limit = limit is not None and value > limit
            passes = verdicts[version].startswith("passes")
            draw_bar(ax, y, shown, BROKEN_LIMIT if over_limit else PASSES if passes else FAILS, cut)
            if cut:
                footnotes.append(f"The {number.format(value)} bar is cut short because it is far off the scale.")
            note = " \N{BALLOT X}" if over_limit else "*" if (version, key) == ("linear4", "memory") else ""
            # Keep the number clear of the dashed limit line.
            end = max(shown, limit) if limit is not None and not over_limit else shown
            ax.text(end + scale_end * 0.02, y, number.format(value) + note, va="center",
                    fontsize=10.5, color=INK)
        if limit is not None:
            ax.plot([limit, limit], [-0.55, len(NAMES) - 0.5], color=SOFT_INK, linewidth=1.35,
                    dashes=(4, 2.7), zorder=4)
            ax.text(limit, -0.62, f"limit {limit:.3f}" if limit < 1 else f"limit {limit:.1f}",
                    ha="left", va="bottom", fontsize=10, color=SOFT_INK)
        if i == 0:
            for y, (version, name) in enumerate(NAMES.items()):
                recommended = "recommended" in verdicts[version]
                ax.text(-0.05, y - 0.02, name, transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                        fontsize=11, weight="bold" if recommended else "normal", color=INK)
                ax.text(-0.05, y + 0.05, verdicts[version], transform=ax.get_yaxis_transform(), ha="right", va="top",
                        fontsize=9.5, color=SOFT_INK)

    fig.text(0.012, 0.945, "Both 8-bit versions halve the size and pass every limit. Fewer bits fail on accuracy.",
             fontsize=15, weight="bold", color=INK)
    fig.text(0.012, 0.898, "Shorter bars are better. Time and memory are for the Neural Engine setting "
             "on one Apple M5 Mac.", fontsize=10.5, color=SOFT_INK)
    x = 0.012
    for colour, label, step in ((PASSES, "Version passes every limit", 0.192),
                                (FAILS, "Version fails", 0.11),
                                (BROKEN_LIMIT, "Fails this limit \N{BALLOT X}", 0.0)):
        fig.add_artist(plt.Rectangle((x, 0.846), 0.011, 0.021, color=colour, linewidth=0))
        fig.text(x + 0.016, 0.8565, label, fontsize=10, color=INK, va="center")
        x += step
    footnotes.append("* Rough figure: a second program measured about 55 MB more.")
    fig.text(0.012, 0.022, "    ".join(footnotes), fontsize=9.5, color=SOFT_INK)
    CHART.parent.mkdir(exist_ok=True)
    fig.savefig(CHART, dpi=DPI)
    print(f"Saved {CHART.relative_to(PROJECT_ROOT)} ({CHART.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
