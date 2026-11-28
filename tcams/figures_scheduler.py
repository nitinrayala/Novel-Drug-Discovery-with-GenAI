"""Figure for the frozen scheduler comparison: gain over the better fixed route, and what it is made of.

Left: mean confirmed hits above the better model-ranked fixed route, by additional budget, for the full
method and two diagnostic policies, with the oracle ordering ceiling as a gray reference. Right: the
decomposition at one budget with 95% paired intervals. Reads files already written by scheduler.py,
scheduler_report.py and model_ceilings.py; it changes nothing and is outside the frozen file.
"""
from __future__ import annotations

import os
from argparse import ArgumentParser
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "tmp/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .scheduler import BUDGETS
from .scheduler_report import better_fixed

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
# (policy, label, colour, marker): fixed order, so a colour always means the same policy.
SERIES = [("full", "Full method", BLUE, "o"),
          ("full_no_retrain", "Same logic, no retraining", ORANGE, "s"),
          ("full_hepg2_first", "Retrained, HepG2 always first", AQUA, "^")]
EFFECTS = [("retraining: full - full_no_retrain", "Retraining\n(full - no retraining)"),
           ("test selection: full_no_retrain - better fixed", "Test selection, frozen model\n(vs better fixed route)"),
           ("test choice: full - full_hepg2_first", "Adaptive first-assay choice\n(full - HepG2 first)"),
           ("exploration: full - full_no_explore", "Exploration\n(full - no exploration)"),
           ("learning mode: full - complete_only", "Partial-record learning\n(full - complete only)")]


def gain_series(hits, static, policy, model="neural", budgets=BUDGETS):
    mean, low, high = [], [], []
    for b in budgets:
        part = hits[(hits.policy == policy) & (hits.model == model) & (hits.additional_budget == b)].set_index("seed")
        diff = part.confirmed_hits - better_fixed(static, model, b)
        mean.append(diff.mean()), low.append(diff.min()), high.append(diff.max())
    return np.array(mean), np.array(low), np.array(high)


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def main(root: Path, pool="candidate", budget_shown=800):
    out = root / f"reports/scheduler_{pool}"
    hits, static = pd.read_csv(out / "hits_by_budget.csv"), pd.read_csv(out / "static_routes.csv")
    decomp = pd.read_csv(out / "report_decomposition.csv")
    ceiling = pd.read_csv(root / "reports/ceilings/model_ranked_candidate.csv")
    ceiling = ceiling[ceiling.model == "neural"].set_index("additional_budget").mean_diff

    fig, (left, right) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.patch.set_facecolor(SURFACE)
    style(left)
    left.axhline(0, color=INK2, linewidth=1)
    left.plot(BUDGETS, [ceiling[b] for b in BUDGETS], color=GRAY, linewidth=1.6, linestyle=(0, (4, 3)), zorder=1)
    left.text(BUDGETS[5] + 25, ceiling[1000] + 3.2, "Oracle test order\n(ceiling)", color=INK2, fontsize=9, ha="left", va="bottom")
    for policy, label, colour, marker in SERIES:
        mean, low, high = gain_series(hits, static, policy)
        if policy == "full":
            left.fill_between(BUDGETS, low, high, color=colour, alpha=.13, linewidth=0, zorder=1)
        left.plot(BUDGETS, mean, color=colour, linewidth=2, marker=marker, markersize=6.5, markeredgecolor=SURFACE,
                  markeredgewidth=1.2, label=label, zorder=3)
    left.set_xlabel("Additional assay budget (units, one per assay)", color=INK2, fontsize=10)
    left.set_ylabel("Confirmed hits above the better fixed route", color=INK2, fontsize=10)
    left.set_title("Gain over the better fixed route (frozen candidate run)", color=INK, fontsize=11, loc="left")
    left.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right")
    left.text(.99, .02, "Band: seed min-max for the full method. All 283 hits found by 1,200 assays.", transform=left.transAxes,
              ha="right", va="bottom", fontsize=7.5, color=INK2)
    top = max(max(gain_series(hits, static, "full")[2]), ceiling.max()) + 3
    bottom = min(min(gain_series(hits, static, p)[1].min() for p, *_ in SERIES), 0) - 2
    left.set_ylim(bottom, top)

    style(right)
    right.grid(axis="x", color=GRID, linewidth=.8)
    right.grid(axis="y", visible=False)
    right.axvline(0, color=INK2, linewidth=1)
    rows = [decomp[(decomp.effect == key) & (decomp.additional_budget == budget_shown)].iloc[0] for key, _ in EFFECTS]
    for i, row in enumerate(rows):
        y = len(rows) - 1 - i
        right.plot([row.lo, row.hi], [y, y], color=BLUE, linewidth=2, solid_capstyle="round", zorder=2)
        right.plot(row.mean_diff, y, marker="o", markersize=8, color=BLUE if row.excludes_zero else SURFACE,
                   markeredgecolor=BLUE, markeredgewidth=1.8, zorder=3)
        right.text(row.hi + .6, y, f"{row.mean_diff:+.1f}", va="center", fontsize=9, color=INK)
    right.set_yticks(range(len(rows)))
    right.set_yticklabels([label for _, label in EFFECTS][::-1], fontsize=8.8, color=INK2)
    right.set_xlabel(f"Difference in confirmed hits at {budget_shown} extra assays\nmean and 95% paired interval; filled marker = excludes zero",
                     color=INK2, fontsize=9.5)
    right.set_title("What the gain is made of", color=INK, fontsize=11, loc="left")
    right.set_xlim(right.get_xlim()[0], right.get_xlim()[1] + 3)

    fig.tight_layout()
    target = root / "reports/figures"
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"scheduler_{pool}.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    return path


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--pool", choices=["development", "candidate"], default="candidate")
    print(main(parser.parse_args().root, parser.parse_args().pool))
