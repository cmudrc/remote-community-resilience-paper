"""
Figure 7 (v2): Robustness degradation rate |a| vs. impact level, per household size.

Differences from figure_7_script.py (kept untouched for comparison):
  * Fixes the swapped fit. The old script fitted  day = a*log(LCC) + b  because
    the LCC and time lists were passed in reverse order. This one fits
    LCC = a*log(day) + b, the same model as Figure 6.
  * Error bars: two-sided confidence interval across the 3 seeds (Student t).
  * Style and colors from Figure 4 (matplotlib default blue, orange, green).

Writes ./v2/figure_7_{vertical,horizontal}_ci{level}.png (with error bars),
./v2/figure_7_{vertical,horizontal}_noci.png (without), and fit_summary_ci{level}.csv.

Usage: python figure_7_v2.py [confidence level, default 0.90]
"""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from analysis.robustness import (
    HOUSEHOLD_MARKERS, IMPACT_LABELS, STYLE, scenario_fits, seed_ci,
)

# Figure 4's matplotlib default palette
HOUSEHOLD_COLORS = {1: "tab:blue", 5: "tab:orange", 10: "tab:green"}


LEVEL = float(sys.argv[1]) if len(sys.argv) > 1 else 0.90
IMPACT_LEVELS = [5, 15, 25]
HOUSEHOLD_SIZES = [1, 5, 10]
IMPACT_TYPES = ["random", "critical"]  # panel order as in the paper
DODGE = {1: -0.8, 5: 0.0, 10: 0.8}  # horizontal offset so error bars do not overlap
OUT_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "v2")


def collect():
    rows = []
    for impact_type in IMPACT_TYPES:
        for hh in HOUSEHOLD_SIZES:
            for level in IMPACT_LEVELS:
                runs = scenario_fits(hh, impact_type, level)
                # Plot the magnitude |a| (a < 0), as in the paper
                mean, half = seed_ci([-r["a"] for r in runs], LEVEL)
                rows.append({
                    "impact_type": impact_type,
                    "household_size": hh,
                    "impact_level": level,
                    "abs_a_mean": mean,
                    "abs_a_low": mean - half,
                    "abs_a_high": mean + half,
                    "a_per_run": [round(r["a"], 3) for r in runs],
                    "days_per_run": [len(r["x"]) for r in runs],
                    "r2_per_run": [round(r["r2"], 3) for r in runs],
                })
    return pd.DataFrame(rows)


def plot(table, orientation, show_ci):
    if orientation == "horizontal":
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    else:
        fig, axes = plt.subplots(2, 1, figsize=(7.5, 10), sharey=True)

    pct = int(round(LEVEL * 100))
    for i, (ax, impact_type) in enumerate(zip(axes, IMPACT_TYPES)):
        for hh in HOUSEHOLD_SIZES:
            d = table[(table.impact_type == impact_type) & (table.household_size == hh)]
            style = dict(color=HOUSEHOLD_COLORS[hh], marker=HOUSEHOLD_MARKERS[hh],
                         linestyle="--", linewidth=1.0, label=f"Household Size = {hh}")
            if not show_ci:
                ax.plot(list(d.impact_level), d.abs_a_mean, **style)
                continue
            x = [lvl + DODGE[hh] for lvl in d.impact_level]
            _, caps, bars = ax.errorbar(
                x, d.abs_a_mean,
                yerr=[d.abs_a_mean - d.abs_a_low, d.abs_a_high - d.abs_a_mean],
                capsize=4, **style,
            )
            # Confidence intervals at 40% opacity; mean line and markers stay opaque
            for artist in (*caps, *bars):
                artist.set_alpha(0.4)
        ax.set_title(f"({'ab'[i]}) {IMPACT_LABELS[impact_type]}")
        ax.set_xticks(IMPACT_LEVELS)
        ax.set_xticklabels([f"{lvl}%" for lvl in IMPACT_LEVELS])
        ax.set_xlim(0, 30)
        ax.set_ylim(bottom=0)  # |a| >= 0; intervals reaching below 0 are truncated
        if not show_ci:
            ax.set_ylim(top=22)
        ax.set_xlabel(f"{IMPACT_LABELS[impact_type]} Level")
        if orientation == "vertical" or i == 0:
            ax.set_ylabel("Robustness degradation rate |a|")
        ax.grid(True, alpha=0.4)
        title = f"mean ± {pct}% CI (3 runs)" if show_ci else "mean of 3 runs"
        ax.legend(title=title, loc="upper right")
        if orientation == "vertical":
            ax.tick_params(labelleft=True)

    fig.tight_layout()
    name = f"figure_7_{orientation}_ci{pct}.png" if show_ci else f"figure_7_{orientation}_noci.png"
    fig.savefig(os.path.join(OUT_DIR, name), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def main():
    plt.rcParams.update(STYLE)
    os.makedirs(OUT_DIR, exist_ok=True)
    table = collect()
    table.round(3).to_csv(os.path.join(OUT_DIR, f"fit_summary_ci{int(round(LEVEL * 100))}.csv"), index=False)
    print(table.round(2).to_string(index=False))
    for orientation in ("vertical", "horizontal"):
        for show_ci in (True, False):
            plot(table, orientation, show_ci)


if __name__ == "__main__":
    main()
