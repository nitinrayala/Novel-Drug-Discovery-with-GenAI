"""Pool-level intervals for scheduler differences: resample scaffolds, not just seeds.

The five seeds share one candidate pool, so seed-level intervals ignore how much the result depends on
which compounds the pool happens to contain. Here each compound gets a per-seed record of whether a policy
had confirmed it by a given budget; the difference between two policies is averaged over seeds per compound,
and whole scaffolds are resampled with replacement.

Approximation, stated plainly: the trajectories are held fixed. A different pool would change which compounds
a scheduler tests and so how the budget is spent, and this does not simulate that. It captures how the hit
difference depends on which scaffolds are in the pool, not every way the pool could have been different.
The candidate pool is read only through the replay simulator, and the run is gated behind the scheduler
freeze like every other candidate-pool analysis.
"""
from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from .b1_dependence import cluster_bootstrap
from .data import load, write_json
from .experiment import SEEDS
from .replay import ASSAYS, AssayReplay, Candidate, run_fixed_route
from .routes import rank, route_scores
from .scheduler import BUDGETS, Policy, fit_predict, make_context, relabel, require_frozen

BUDGETS_SHOWN = [100, 200, 400, 600, 800, 1000]


def confirm_times(log: pd.DataFrame) -> dict:
    """Compound -> budget (cumulative cost) at which it became confirmed, from an action log."""
    times = {}
    for compound, group in log.groupby("compound_id"):
        if len(group) == 2 and bool(group.passed.all()):
            times[compound] = int(group.cum_cost.max())
    return times


def confirmed_by(times: dict, ids: list, budget: int) -> np.ndarray:
    return np.array([times.get(c, np.inf) <= budget for c in ids], dtype=float)


def static_confirmed(ctx, outcomes, model, first, budgets):
    """Compounds confirmed by a model-ranked fixed route at each budget (the Week 3 reference route)."""
    none = np.zeros((len(ctx.ids), 2), dtype=bool)
    probs = fit_predict(Policy("static"), model, ctx, none, np.full(none.shape, -1, dtype=int))
    ranked = [Candidate(c, 0.) for c in rank(ctx.ids, route_scores(probs, first, ctx.costs))]
    out = {}
    for b in budgets:
        replay = AssayReplay(outcomes, ctx.costs, ctx.start_cost + b, ctx.start_cost)
        run_fixed_route(replay, ranked, first)
        out[b] = replay.confirmed
    return out


def contrast_rows(per_seed_vectors, ids, scaffolds, label, budgets, repeats=2000):
    """per_seed_vectors[budget] = (array over seeds of per-compound differences)."""
    rows = []
    for b in budgets:
        d = per_seed_vectors[b].mean(axis=0)  # per-compound difference, averaged over seeds
        stat = cluster_bootstrap(scaffolds, lambda i, d=d: d[i].sum(), repeats=repeats)
        rows.append({"contrast": label, "additional_budget": b, "mean_hit_difference": float(d.sum()),
                     "pool_lo": stat["lo"], "pool_hi": stat["hi"], "pool_excludes_zero": stat["excludes_zero"]})
    return rows


def main(root: Path, budgets=BUDGETS_SHOWN):
    require_frozen(root)
    development = json.loads((root / "reports/development_summary.json").read_text())
    table, x = load(root)
    y, keep = relabel(table)
    out = root / "reports/scheduler_candidate"
    traj = pd.read_csv(out / "trajectories.csv")
    hits = pd.read_csv(out / "hits_by_budget.csv")
    seed_vectors = {}  # contrast -> budget -> list over seeds
    ids = scaffolds = None
    for seed in SEEDS:
        ctx, outcomes = make_context(table, x, y, development, "candidate", seed, {"dd2": 1, "hepg2": 1}, keep)
        ids, scaffolds = ctx.ids, np.asarray(ctx.scaffolds)
        policy_vectors = {}
        for name in ("full", "full_no_retrain", "full_hepg2_first"):
            log = traj[(traj.seed == seed) & (traj.policy == name) & (traj.model == "neural")]
            times = confirm_times(log)
            for b in budgets:
                vec = confirmed_by(times, ids, b)
                policy_vectors.setdefault(name, {})[b] = vec
                recorded = hits[(hits.seed == seed) & (hits.policy == name) & (hits.model == "neural")
                                & (hits.additional_budget == b)].confirmed_hits.iloc[0]
                if int(vec.sum()) != int(recorded):
                    raise AssertionError(f"per-compound record disagrees with the frozen run: {name} seed {seed} budget {b}")
        fixed = {first: static_confirmed(ctx, outcomes, "neural", first, budgets) for first in ASSAYS}
        static_rows = pd.read_csv(out / "static_routes.csv")
        for b in budgets:
            for first in ASSAYS:
                counted = len(fixed[first][b])
                recorded = static_rows[(static_rows.seed == seed) & (static_rows.model == "neural")
                                       & (static_rows.first_assay == first) & (static_rows.additional_budget == b)].confirmed_hits.iloc[0]
                if counted != int(recorded):
                    raise AssertionError(f"static route disagrees with the frozen run: {first} seed {seed} budget {b}")
            # The better fixed route is chosen per budget by the five-seed mean, as in the success rule.
            seed_vectors.setdefault("_fixed", {}).setdefault(b, {})[seed] = {
                first: np.array([c in fixed[first][b] for c in ids], dtype=float) for first in ASSAYS}
        for name, per_budget in policy_vectors.items():
            for b, vec in per_budget.items():
                seed_vectors.setdefault(name, {}).setdefault(b, {})[seed] = vec
    rows = []
    for b in budgets:
        means = {f: np.mean([seed_vectors["_fixed"][b][s][f].sum() for s in SEEDS]) for f in ASSAYS}
        best = max(means, key=means.get)
        ref = np.array([seed_vectors["_fixed"][b][s][best] for s in SEEDS])
        full = np.array([seed_vectors["full"][b][s] for s in SEEDS])
        none = np.array([seed_vectors["full_no_retrain"][b][s] for s in SEEDS])
        hep = np.array([seed_vectors["full_hepg2_first"][b][s] for s in SEEDS])
        for label, vectors in (("full - better fixed route", full - ref), ("retraining: full - no retraining", full - none),
                               ("test choice: full - HepG2 first", full - hep),
                               ("test selection: no retraining - better fixed", none - ref)):
            rows += contrast_rows({b: vectors}, ids, scaffolds, label, [b])
    result = pd.DataFrame(rows)
    (root / "reports/pool_bootstrap").mkdir(parents=True, exist_ok=True)
    result.to_csv(root / "reports/pool_bootstrap/scheduler_differences.csv", index=False)
    write_json(root / "reports/pool_bootstrap/manifest.json", {"pool_size": len(ids), "scaffolds": int(len(set(scaffolds))),
                                                              "seeds": SEEDS, "approximation": "trajectories held fixed"})
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    frame = main(parser.parse_args().root)
    show = frame.round({"mean_hit_difference": 1, "pool_lo": 1, "pool_hi": 1})
    print(show[["contrast", "additional_budget", "mean_hit_difference", "pool_lo", "pool_hi", "pool_excludes_zero"]]
          .to_string(index=False))
