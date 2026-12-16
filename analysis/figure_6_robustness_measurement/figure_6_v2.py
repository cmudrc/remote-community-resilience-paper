"""
Figure 6 (v2): Robustness (LCC) over the community life cycle, all three seeds.

Each scenario shows the daily LCC of all three seeds (faded points), the
log fit  LCC = a*log(day) + b  averaged over the seeds (line), and a pointwise
confidence band across the seeds' fitted curves (Student t, n = 3).

Writes every combination of
    grouping:    'household' (one panel per household size, curves = impact types)
                 'impact'    (one panel per impact type, curves = household sizes)
    orientation: 'vertical' (3x1) and 'horizontal' (1x3)
    x scale:     'linear' and 'log'
to ./v2/, plus fit_summary.csv. The original script and figure_6.png are untouched.

Usage: python figure_6_v2.py [confidence level, default 0.90]
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import ScalarFormatter

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from analysis.robustness import (
    HOUSEHOLD_COLORS, HOUSEHOLD_MARKERS, IMPACT_COLORS, IMPACT_LABELS, STYLE,
    log_model, scenario_fits, seed_ci,
)


LEVEL = float(sys.argv[1]) if len(sys.argv) > 1 else 0.90
IMPACT_LEVEL = 15
HOUSEHOLD_SIZES = [1, 5, 10]
IMPACT_TYPES = ["control", "critical", "random"]  # same order as Figure 4
OUT_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "v2")


def impact_label(impact_type):
    if impact_type == "control":
        return IMPACT_LABELS[impact_type]
    return f"{IMPACT_LEVEL}% {IMPACT_LABELS[impact_type]}"


def summarize(household_size, impact_type):
    level = 0 if impact_type == "control" else IMPACT_LEVEL
    runs = scenario_fits(household_size, impact_type, level)
    a_mean, a_half = seed_ci([r["a"] for r in runs], LEVEL)
    b_mean, _ = seed_ci([r["b"] for r in runs], LEVEL)
    days = [len(r["x"]) for r in runs]
    return {
        "household_size": household_size,
        "impact_type": impact_type,
        "impact_level": level,
        "runs": runs,
        "a_mean": a_mean,
        "a_low": a_mean - a_half,
        "a_high": a_mean + a_half,
        "b_mean": b_mean,
        "r2_mean": np.mean([r["r2"] for r in runs]),
        "days_per_run": days,
    }


def draw_series(ax, s, color, marker, name):
    runs = s["runs"]
    for r in runs:
        ax.scatter(r["x"], r["y"], s=10, color=color, marker=marker, alpha=0.3, linewidths=0)

    x = np.linspace(1, max(r["x"].max() for r in runs), 300)
    curves = np.array([log_model(x, r["a"], r["b"]) for r in runs])
    mean = curves.mean(axis=0)
    half = np.array([seed_ci(curves[:, i], LEVEL)[1] for i in range(len(x))])
    ax.fill_between(x, mean - half, mean + half, color=color, alpha=0.18, linewidth=0)

    pct = int(round(LEVEL * 100))
    d = s["days_per_run"]
    label = (
        f"{name}: a = {s['a_mean']:.1f} [{s['a_low']:.1f}, {s['a_high']:.1f}]\n"
        f"{min(d)}–{max(d)} days/run, R² = {s['r2_mean']:.2f}"
    )
    ax.plot(x, mean, color=color, linewidth=1.8, label=label)


def panels(grouping, summaries):
    """Yield (title, [(summary, color, marker, name), ...]) per panel."""
    letters = "abc"
    if grouping == "household":
        for i, hh in enumerate(HOUSEHOLD_SIZES):
            series = [(summaries[(hh, it)], IMPACT_COLORS[it], "o", impact_label(it)) for it in IMPACT_TYPES]
            yield f"({letters[i]}) Household Size = {hh}", series
    else:
        for i, it in enumerate(IMPACT_TYPES):
            series = [
                (summaries[(hh, it)], HOUSEHOLD_COLORS[hh], HOUSEHOLD_MARKERS[hh], f"Household Size = {hh}")
                for hh in HOUSEHOLD_SIZES
            ]
            yield f"({letters[i]}) {impact_label(it)}", series


def plot(summaries, grouping, orientation, xscale):
    if orientation == "horizontal":
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    else:
        fig, axes = plt.subplots(3, 1, figsize=(7.5, 15), sharey=True)

    legends = []
    for i, (ax, (title, series)) in enumerate(zip(axes, panels(grouping, summaries))):
        for s, color, marker, name in series:
            draw_series(ax, s, color, marker, name)
        ax.set_title(title)
        ax.set_xlabel("Time (days)")
        if orientation == "vertical" or i == 0:
            ax.set_ylabel("Robustness (LCC)")
        ax.set_ylim(0, 45)
        ax.grid(True, alpha=0.4)
        if xscale == "log":
            ax.set_xscale("log")
            ax.set_xticks([1, 2, 5, 10, 20, 50, 100])
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.set_xlim(0.9, 100)
        else:
            ax.set_xlim(left=0)
        if orientation == "vertical":
            ax.tick_params(labelleft=True)
        legend = ax.legend(
            title=f"a = mean [{int(round(LEVEL * 100))}% CI] of 3 runs; R\u00b2 = mean over runs",
            title_fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.17 if orientation == "vertical" else -0.15), frameon=False,
        )
        if orientation == "horizontal":
            # Legends are wider than the panels; keep them out of the spacing
            # calculation so the panels are not pushed apart.
            legend.set_in_layout(False)
        legends.append(legend)

    fig.tight_layout(w_pad=1.0)
    name = f"figure_6_{grouping}_{orientation}_{xscale}_ci{int(round(LEVEL * 100))}.png"
    fig.savefig(os.path.join(OUT_DIR, name), dpi=300, bbox_inches="tight", bbox_extra_artists=legends)
    plt.close(fig)
    print("wrote", name)


def main():
    plt.rcParams.update(STYLE)
    os.makedirs(OUT_DIR, exist_ok=True)

    summaries = {(hh, it): summarize(hh, it) for hh in HOUSEHOLD_SIZES for it in IMPACT_TYPES}

    rows = []
    for s in summaries.values():
        row = {k: v for k, v in s.items() if k != "runs"}
        row["a_per_run"] = [round(r["a"], 3) for r in s["runs"]]
        row["days_per_run"] = s["days_per_run"]
        rows.append(row)
    table = pd.DataFrame(rows).round(3)
    table.to_csv(os.path.join(OUT_DIR, f"fit_summary_ci{int(round(LEVEL * 100))}.csv"), index=False)
    print(table.to_string(index=False))

    for grouping in ("household", "impact"):
        for orientation in ("vertical", "horizontal"):
            for xscale in ("linear", "log"):
                plot(summaries, grouping, orientation, xscale)


if __name__ == "__main__":
    main()
