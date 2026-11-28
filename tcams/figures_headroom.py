"""Figure for the pre-build headroom diagnostic: three numbers, fitted without and read on the candidate pool.

(a) How much perfect test ordering could save, by cost ratio. (b) The odds ratio between the two outcomes with its
interval. (c) Hit-rate enrichment from ranking on the already-paid 3D7 potency. The design set uses no candidate
labels, the candidate pool is the held-out confirmation. Reads reports/headroom.json; changes nothing.
"""
from __future__ import annotations

import json
import os
from argparse import ArgumentParser
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "tmp/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .figures_scheduler import BLUE, GRID, INK, INK2, ORANGE, SURFACE, style

SCENARIOS = [("dd2_1_hepg2_1", "equal costs"), ("dd2_1_hepg2_3", "HepG2 costs 3x"), ("dd2_3_hepg2_1", "Dd2 costs 3x")]
POOLS = [("design", "Design set (no candidate labels)", BLUE, "o", -.13), ("candidate", "Candidate pool (held out)", ORANGE, "s", .13)]


def main(root: Path):
    report = json.loads((root / "reports/headroom.json").read_text())
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1.15, .8, 1]})
    fig.patch.set_facecolor(SURFACE)
    for ax in (a, b, c):
        style(ax)

    for key, label, colour, marker, shift in POOLS:
        for i, (scenario, _) in enumerate(SCENARIOS):
            v = 100 * report[key]["scenarios"][scenario]["order_headroom"]
            a.plot(v, i + shift, marker=marker, color=colour, markersize=9, markeredgecolor=SURFACE, markeredgewidth=1.2,
                   label=label if i == 0 else None)
            a.text(v + .35, i + shift, f"{v:.1f}%", va="center", fontsize=8.5, color=INK)
    a.set_yticks(range(len(SCENARIOS)))
    a.set_yticklabels([n for _, n in SCENARIOS], fontsize=9, color=INK2)
    a.invert_yaxis()
    a.set_xlim(0, 14)
    a.grid(axis="x", color=GRID, linewidth=.8)
    a.grid(axis="y", visible=False)
    a.set_xlabel("Most that perfect test ordering could save\n(% of the better fixed route's spend)", color=INK2, fontsize=9.5)
    a.set_title("(a) Room for choosing the test order", loc="left", color=INK, fontsize=10.5)
    a.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper left", bbox_to_anchor=(0.0, 0.62))

    b.axvline(1, color=INK2, linewidth=1)
    for i, (key, label, colour, marker, _) in enumerate(POOLS):
        dep = report[key]["scenarios"]["dd2_1_hepg2_1"]["dependence"]
        lo, hi = dep["odds_ratio_ci95"]
        b.plot([lo, hi], [i, i], color=colour, linewidth=2, solid_capstyle="round")
        b.plot(dep["odds_ratio"], i, marker=marker, color=colour, markersize=9, markeredgecolor=SURFACE, markeredgewidth=1.2)
        b.text(hi + .04, i, f"{dep['odds_ratio']:.2f}", va="center", fontsize=8.5, color=INK)
    b.set_yticks([0, 1])
    b.set_yticklabels(["Design", "Candidate"], fontsize=9, color=INK2)
    b.set_ylim(1.6, -.6)
    b.set_xlim(.6, 1.7)
    b.grid(axis="x", color=GRID, linewidth=.8)
    b.grid(axis="y", visible=False)
    b.set_xlabel("Odds ratio between the two outcomes\n(1 = independent; mean and 95% interval)", color=INK2, fontsize=9.5)
    b.set_title("(b) Do the assays inform each other?", loc="left", color=INK, fontsize=10.5)

    c.axhline(1, color=INK2, linewidth=1)
    for key, label, colour, marker, shift in POOLS:
        levels = report[key]["potency_enrichment"]["levels"]
        xs = [i + shift for i in range(len(levels))]
        c.plot(xs, [l["enrichment"] for l in levels], marker=marker, color=colour, markersize=8, linewidth=1.6,
               markeredgecolor=SURFACE, markeredgewidth=1.2)
    c.set_xticks(range(len(levels)))
    c.set_xticklabels([f"top {int(l['fraction'] * 100)}%" for l in levels], fontsize=9, color=INK2)
    c.set_ylim(0, 1.25)
    c.set_ylabel("Hit rate relative to the pool base rate", color=INK2, fontsize=9.5)
    c.set_xlabel("Compounds ranked by known 3D7 potency", color=INK2, fontsize=9.5)
    c.set_title("(c) Is potency a useful ranking?", loc="left", color=INK, fontsize=10.5)
    c.text(.98, .06, "below 1 = worse than random", transform=c.transAxes, ha="right", fontsize=8, color=INK2)

    fig.tight_layout()
    path = root / "reports/figures/headroom_diagnostic.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    return path


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    print(main(parser.parse_args().root))
