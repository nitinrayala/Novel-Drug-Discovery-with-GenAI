"""Descriptive reports on a finished scheduler run: effect decomposition and early-versus-late rounds.

Kept apart from scheduler.py on purpose. The freeze hashes scheduler.py, so reporting can be refined
after a run without invalidating the frozen design. Nothing here changes what the scheduler does or
how the success rule in SCHEDULER_PROTOCOL.md (decision 7) is computed; that stays in scheduler.py.
"""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from .contrasts import paired_interval
from .data import load
from .experiment import indexes, scaffold_subset
from .scheduler import BUDGETS

# (label, minuend, subtrahend); subtrahend "fixed" means the better fixed route of the same predictor.
EFFECTS = [
    ("total: full - better fixed route", "full", "fixed"),
    ("retraining: full - full_no_retrain", "full", "full_no_retrain"),
    ("test selection: full_no_retrain - better fixed", "full_no_retrain", "fixed"),
    ("test choice: full - full_hepg2_first", "full", "full_hepg2_first"),
    ("test choice: full - full_dd2_first", "full", "full_dd2_first"),
    ("retrained fixed HepG2-first - static HepG2-first", "full_hepg2_first", "static_hepg2"),
    ("retrained fixed Dd2-first - static Dd2-first", "full_dd2_first", "static_dd2"),
    ("exploration: full - full_no_explore", "full", "full_no_explore"),
    ("learning mode: full - complete_only", "full", "complete_only"),
    ("full - compound_only_10", "full", "compound_only_10"),
    ("full - compound_only_0", "full", "compound_only_0"),
]
BUCKETS = [("early (batches 0-4)", 0, 5), ("middle (5-14)", 5, 15), ("late (15+)", 15, 10 ** 9)]


def better_fixed(static: pd.DataFrame, model: str, budget: int) -> pd.Series:
    """Per-seed hits of the fixed route with the higher five-seed mean at this budget."""
    group = static[(static.model == model) & (static.additional_budget == budget)]
    best = group.groupby("first_assay").confirmed_hits.mean().idxmax()
    return group[group.first_assay == best].set_index("seed").confirmed_hits


def decomposition(hits: pd.DataFrame, static: pd.DataFrame, model="neural", budgets=BUDGETS) -> pd.DataFrame:
    rows = []
    for budget in budgets:
        part = hits[(hits.model == model) & (hits.additional_budget == budget)]
        by_policy = {p: g.set_index("seed").confirmed_hits for p, g in part.groupby("policy")}
        by_policy["fixed"] = better_fixed(static, model, budget)
        for first in ("dd2", "hepg2"):
            by_policy[f"static_{first}"] = static[(static.model == model) & (static.additional_budget == budget)
                                                  & (static.first_assay == first)].set_index("seed").confirmed_hits
        for label, plus, minus in EFFECTS:
            if plus not in by_policy or minus not in by_policy:
                continue
            diff = (by_policy[plus] - by_policy[minus]).dropna()
            if len(diff) >= 2:
                rows.append({"effect": label, "additional_budget": budget, **paired_interval(diff.to_numpy())})
    return pd.DataFrame(rows)


def unfinished_backlog(trajectories: pd.DataFrame, budgets=BUDGETS) -> pd.DataFrame:
    """Compounds that passed their one assay and are still waiting for the other, at each budget.

    Batching defers a compound's second assay to a later batch, so adaptive policies carry a backlog
    that a fixed route (which finishes each compound at once) never has. Those compounds have been paid
    for but cannot yet count as confirmed.
    """
    rows = []
    for (seed, policy, model), log in trajectories.groupby(["seed", "policy", "model"]):
        for budget in budgets:
            per = log[log.cum_cost <= budget].groupby("compound_id").agg(n=("assay", "size"), passed=("passed", "all"))
            rows.append({"seed": seed, "policy": policy, "model": model, "additional_budget": budget,
                         "unfinished": int(((per.n == 1) & per.passed).sum())})
    return pd.DataFrame(rows)


def seen_scaffold_share(batch_scaffolds: list, seen: set) -> float:
    return float(np.mean([s in seen for s in batch_scaffolds])) if batch_scaffolds else float("nan")


def early_late(trajectories: pd.DataFrame, scaffold_of: dict, seed_scaffolds: dict) -> pd.DataFrame:
    """Yield per assay and share of already-labelled scaffolds, by round bucket (scaffold-shift caveat)."""
    rows = []
    for (seed, policy, model), log in trajectories.groupby(["seed", "policy", "model"]):
        log = log.reset_index(drop=True)  # rows are in action order
        seen = set(seed_scaffolds[seed])
        shares = {}
        for b in sorted(log.batch.unique()):
            scaffolds = [scaffold_of[c] for c in log[log.batch == b].compound_id.unique()]
            shares[b] = seen_scaffold_share(scaffolds, seen)
            seen |= set(scaffolds)  # a batch's labels become known only after it ends
        for label, lo, hi in BUCKETS:
            rows_in = log.index[(log.batch >= lo) & (log.batch < hi)]
            if not len(rows_in):
                continue
            before = int(log.confirmed.iloc[rows_in[0] - 1]) if rows_in[0] > 0 else 0
            gained = int(log.confirmed.iloc[rows_in[-1]]) - before
            batches = sorted(log.loc[rows_in, "batch"].unique())
            rows.append({"seed": seed, "policy": policy, "model": model, "bucket": label, "assays": len(rows_in),
                         "hits_gained": gained, "hits_per_assay": gained / len(rows_in),
                         "seen_scaffold_share": float(np.nanmean([shares[b] for b in batches]))})
    return pd.DataFrame(rows)


def main(root: Path, pool="development", costs=(1, 1)):
    suffix = "" if tuple(costs) == (1, 1) else f"_costs{costs[0]}to{costs[1]}"
    out = root / f"reports/scheduler_{pool}{suffix}"
    hits = pd.read_csv(out / "hits_by_budget.csv")
    static = pd.read_csv(out / "static_routes.csv")
    trajectories = pd.read_csv(out / "trajectories.csv").reset_index(drop=True)
    table, _ = load(root)
    scaffold_of = dict(zip(table.compound_id, table.scaffold))
    seed_scaffolds = {s: table.iloc[scaffold_subset(table, indexes(table, "replay_train"), 200, s)].scaffold.tolist()
                      for s in sorted(hits.seed.unique())}
    decomp = decomposition(hits, static)
    rounds = early_late(trajectories, scaffold_of, seed_scaffolds)
    backlog = unfinished_backlog(trajectories)
    decomp.to_csv(out / "report_decomposition.csv", index=False)
    rounds.to_csv(out / "report_early_late.csv", index=False)
    backlog.to_csv(out / "report_unfinished.csv", index=False)
    return decomp, rounds, backlog


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--pool", choices=["development", "candidate"], default="development")
    parser.add_argument("--costs", default="1:1")
    args = parser.parse_args()
    d, h = (int(v) for v in args.costs.split(":"))
    decomp, rounds, backlog = main(args.root, args.pool, (d, h))
    show = decomp[decomp.additional_budget.isin([100, 200, 400, 800, 1390])].copy()
    for col in ("mean_diff", "lo", "hi"):
        show[col] = show[col].round(1)
    print(show[["effect", "additional_budget", "mean_diff", "lo", "hi", "excludes_zero"]].to_string(index=False))
    print("\nMean compounds waiting for their second assay (neural):")
    print(backlog[backlog.model == "neural"].groupby(["policy", "additional_budget"]).unfinished.mean()
          .unstack().round(1).to_string())
    print()
    print(rounds[rounds.model == "neural"].groupby(["policy", "bucket"])[["hits_per_assay", "seen_scaffold_share"]]
          .mean().round(3).to_string())
