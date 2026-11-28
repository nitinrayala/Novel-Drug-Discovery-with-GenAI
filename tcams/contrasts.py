"""Paired seed-level contrasts between replay policies, with t-based 95% intervals.

Pairs are formed within a seed and within a first-assay order, so each difference
compares policies that saw the same starting sets (and, for random ranking, the same
permutation). Reads the per-seed tables already written by replay.py and routes.py.

Read the intervals with one limit in mind: all five seeds share one fixed candidate
pool. Seeds vary the training set and the random ranking, not the pool, so these
intervals do not cover pool-sampling variability and are optimistic on that axis.
With five pairs they are also wide.
"""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BUDGETS = [100, 200, 400, 600, 800]
MODELS = ["neural", "logistic", "rf"]


def paired_interval(diffs, level=0.95):
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n < 2:
        raise ValueError("Need at least two pairs")
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    half = float(stats.t.ppf(0.5 + level / 2, n - 1) * sd / np.sqrt(n))
    return {"n": n, "mean_diff": mean, "sd": sd, "lo": mean - half, "hi": mean + half,
            "excludes_zero": bool(mean - half > 0 or mean + half < 0)}


def _hits(frame, **filters):
    mask = np.ones(len(frame), dtype=bool)
    for column, value in filters.items():
        mask &= frame[column].eq(value).to_numpy()
    return frame[mask].set_index("seed").confirmed_hits.sort_index()


def contrasts(random_routes: pd.DataFrame, model_routes: pd.DataFrame, budgets=BUDGETS) -> pd.DataFrame:
    rows = []

    def add(name, budget, first, a, b):
        if not a.index.equals(b.index):
            raise ValueError(f"Unpaired seeds for {name}")
        rows.append({"contrast": name, "additional_budget": budget, "first_assay": first,
                     **paired_interval((a - b).to_numpy())})

    for budget in budgets:
        rand = random_routes[random_routes.ranking.eq("random") & random_routes.additional_budget.eq(budget)]
        mods = model_routes[model_routes.additional_budget.eq(budget)]
        for first in ("dd2", "hepg2"):
            r = _hits(rand, first_assay=first)
            for model in MODELS:
                add(f"{model} minus random", budget, first, _hits(mods, method=model, first_assay=first), r)
            n = _hits(mods, method="neural", first_assay=first)
            add("neural minus logistic", budget, first, n, _hits(mods, method="logistic", first_assay=first))
            add("neural minus rf", budget, first, n, _hits(mods, method="rf", first_assay=first))
        for model in MODELS:
            add(f"{model}: hepg2-first minus dd2-first", budget, "both",
                _hits(mods, method=model, first_assay="hepg2"), _hits(mods, method=model, first_assay="dd2"))
        r_h, r_d = _hits(rand, first_assay="hepg2"), _hits(rand, first_assay="dd2")
        add("random: hepg2-first minus dd2-first", budget, "both", r_h, r_d)
    return pd.DataFrame(rows)


def main(root: Path):
    random_routes = pd.read_csv(root / "reports/replay_week2/fixed_routes.csv").rename(columns={"confirmed_hits": "confirmed_hits"})
    model_routes = pd.read_csv(root / "reports/routes_week3/model_routes.csv")
    frame = contrasts(random_routes, model_routes)
    out = root / "reports/contrasts"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "paired_differences.csv", index=False)
    return frame


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    frame = main(parser.parse_args().root)
    show = frame[frame.additional_budget.isin([200, 400, 800])].copy()
    for col in ("mean_diff", "sd", "lo", "hi"):
        show[col] = show[col].round(1)
    print(show[["contrast", "additional_budget", "first_assay", "mean_diff", "lo", "hi", "excludes_zero"]].to_string(index=False))
