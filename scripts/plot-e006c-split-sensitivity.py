#!/usr/bin/env python3
"""Plot the Euro-PVI five-fold operating points and crossing-rule replay."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path("outputs/experiments/E006c")
RUN = ROOT / "split-sensitivity-20261205"
COVERAGE = "coverage_at_5pct_cutoff"
ERROR = "error_at_5pct_cutoff"
FIXED_ERROR = "error_at_60pct_coverage"
ROAD, LOKI, JOINT, RULE = "#18688c", "#a45019", "#76549b", "#687687"


def axes_for(title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    fig.suptitle(title, x=0.02, ha="left", fontsize=15, fontweight="bold")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    return fig, axes


def cutoff_axes(ax, ylim, xlim):
    ax.set(xlabel="Observed error (%)", ylabel="Coverage (%)", xlim=xlim, ylim=ylim)
    ax.grid(axis="y", alpha=0.2)
    ax.axvline(5, color="#727272", linestyle="--", linewidth=1)


def four_state(road, fixed, fixed_error):
    fig, (left, right) = axes_for("Four-state labeling · ROAD · 100 fitting tracks")
    folds, pooled = road["folds"], road["pooled_oof"]
    cutoff_axes(left, (0, 70), (0, 12))
    left.set_title("Validation cutoff targeting 5% error", loc="left")
    for index, row in enumerate(folds):
        x, y = 100 * row[ERROR], 100 * row[COVERAGE]
        left.scatter(x, y, color=ROAD, s=35)
        offset = (-36, -12) if index == 0 else (7, -2)
        left.annotate(f"Fold {index}", (x, y), xytext=offset, textcoords="offset points", fontsize=8)
    left.scatter(100 * pooled[ERROR], 100 * pooled[COVERAGE], s=63, marker="D", color=ROAD,
                 label="Five folds pooled")
    left.scatter(100 * fixed["achieved_error_5pct_mean"], 100 * fixed["coverage_5pct_mean"],
                 s=58, marker="s", facecolors="none", edgecolors=RULE, linewidths=1.5,
                 label="Original split mean")
    left.legend(loc="lower right", fontsize=8, frameon=False)

    labels = [f"Fold {row['fold']}" for row in folds] + ["Five folds pooled", "Original split mean"]
    values = [100 * row[FIXED_ERROR] for row in folds] + [100 * pooled[FIXED_ERROR], 100 * fixed_error]
    for y, value in enumerate(values):
        marker, color = ("o", ROAD) if y < 5 else ("D", ROAD) if y == 5 else ("s", RULE)
        right.scatter(value, y, s=52 if y >= 5 else 35, marker=marker,
                      facecolors="none" if y == 6 else color, edgecolors=color, zorder=3)
        right.annotate(f"{value:.2f}", (value, y), xytext=(8, 0), textcoords="offset points",
                       va="center", fontsize=8)
    right.set_yticks(range(len(labels)), labels)
    right.set(xlim=(0, 13.5), ylim=(6.6, -0.6), xlabel="Error among accepted predictions (%)")
    right.set_title("Most confident 60% of predictions", loc="left")
    right.grid(axis="x", alpha=0.2)
    return fig


def binary(summary, rule):
    fig, (left, right) = axes_for("Binary labeling · Crossing vs. Not crossing")
    cutoff_axes(left, (59, 100), (0, 9.2))
    left.set_title("Validation cutoff targeting 5% error", loc="left")
    for source, name, color in (("road-waymo", "ROAD", ROAD), ("loki", "LOKI", LOKI),
                                ("joint", "Joint", JOINT)):
        base, fitted = (summary[source][key]["pooled_oof"] for key in ("zero", "fit_100"))
        x0, x1 = 100 * base[ERROR], 100 * fitted[ERROR]
        y0, y1 = 100 * base[COVERAGE], 100 * fitted[COVERAGE]
        left.plot([x0, x1], [y0, y1], color=color, linewidth=1)
        left.scatter(x0, y0, s=49, facecolors="white", edgecolors=color, linewidths=1.5, zorder=4)
        left.scatter(x1, y1, s=30, color=color, zorder=5)
        x, y = (x1, y1) if source == "loki" else (x0, y0)
        left.annotate(name, (x, y), xytext=(7, 6), textcoords="offset points", color=color, fontsize=9)
    handles = [Line2D([], [], marker="o", linestyle="none", markerfacecolor=face, color="#37404b",
                      label=label, markersize=5)
               for face, label in (("white", "0 fitting tracks"), ("#37404b", "100 fitting tracks"))]
    left.legend(handles=handles, loc="upper left", fontsize=8, frameon=False)

    metrics = ("error", "crossing_precision", "crossing_correctly_accepted")
    labels = ("Accepted error", "Crossing precision", "True Crossing\ncorrectly accepted")
    rows = np.arange(len(metrics))
    for method, name, color, offset in (("road", "ROAD · original head", ROAD, -0.16),
                                         ("rule", "Adapted Tsiakas", RULE, 0.16)):
        values = [100 * rule[method][key] for key in metrics]
        bars = right.barh(rows + offset, values, height=0.28, color=color, label=name)
        right.bar_label(bars, fmt="%.2f", padding=4, fontsize=8)
    right.set_yticks(rows, labels)
    right.set(xlim=(0, 103), ylim=(2.65, -0.6), xlabel="Track-weighted percentage (%)")
    right.set_title("Matched coverage (~91%)", loc="left")
    right.legend(loc="lower right", fontsize=8, frameon=False)
    right.grid(axis="x", alpha=0.2)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--rule", type=Path,
                        default=ROOT / "split-sensitivity-inputs-20261205/tsiakas-five-folds.json")
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    fixed_run = ROOT / "runs/euro-pvi-head-adaptation-20261123-133549/summary.json"
    fixed = next(row for row in json.loads(fixed_run.read_text())["summary"]
                 if row["source"] == "road-waymo" and row["budget"] == 100)
    fixed_replay = ROOT / "euro-pvi-pooled-binary-budget-replay.json"
    fixed_error = next(row["four_state_error_at_60_mean"]
                       for row in json.loads(fixed_replay.read_text())["summary"]
                       if row["source"] == "road-waymo" and row["budget"] == 100)
    rule = json.loads(args.rule.read_text())["pooled"]
    output = args.run / "figures"
    output.mkdir(exist_ok=True)
    for name, fig in (("four-state-coverage", four_state(summary["four_state"]["road-waymo"]["fit_100"],
                                                         fixed, fixed_error)),
                      ("binary-coverage", binary(summary["binary"], rule))):
        for extension in ("png", "svg"):
            fig.savefig(output / f"{name}.{extension}", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    main()
