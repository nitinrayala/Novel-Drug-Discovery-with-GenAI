"""Oracle test ordering on the model's own ranking: the ceiling an adaptive scheduler is measured against.

The random-ranking ceilings in ceilings.py overstate what ordering can add, because a good ranking
leaves fewer failing compounds to reorder. Here every compound is ranked by the scheduler's own
score (pBoth over the cheaper route's expected cost, from the seed-trained model) and then run with
an oracle that already knows which assay fails. The gap to the better model-ranked fixed route is
the most that choosing the order per compound could add on top of that ranking.

Two things this bound does not cover, both of which a real scheduler can also exploit:
  - retraining on revealed results (an active-learning gain unrelated to test order), and
  - the oracle's perfect knowledge, which no predictor reaches.
Comparator 3 (compound-only active learning) is what isolates the first.

Oracle policies read outcomes by construction, so the candidate pool is gated behind the scheduler
freeze exactly like the scheduler itself.
"""
from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from .ceilings import run_oracle_order
from .contrasts import paired_interval
from .data import load, write_json
from .experiment import SEEDS, labels
from .replay import AssayReplay
from .routes import rank
from .scheduler import (BUDGETS, MODELS, Policy, action_scores, fit_predict, make_context, require_frozen,
                        static_hits)


def order_ceiling(oracle: pd.DataFrame, static: pd.DataFrame) -> pd.DataFrame:
    """Per model and budget: oracle order minus the better fixed route (better by five-seed mean)."""
    rows = []
    for model, group in static.groupby("model"):
        means = group.groupby(["additional_budget", "first_assay"]).confirmed_hits.mean().unstack()
        for budget, part in oracle[oracle.model == model].groupby("additional_budget"):
            best = means.loc[budget].idxmax()
            ref = group[(group.additional_budget == budget) & (group.first_assay == best)].set_index("seed").confirmed_hits
            diff = part.set_index("seed").confirmed_hits - ref
            rows.append({"model": model, "additional_budget": budget, "reference": best,
                         "fixed_hits": float(ref.mean()), "oracle_hits": float(part.confirmed_hits.mean()),
                         "ceiling_pct": float(diff.mean() / ref.mean()) if ref.mean() else None,
                         **paired_interval(diff.to_numpy())})
    return pd.DataFrame(rows)


def main(root: Path, pool="development", costs=(1, 1), seeds=SEEDS, budgets=BUDGETS):
    if pool == "candidate":
        require_frozen(root)
    development = json.loads((root / "reports/development_summary.json").read_text())
    table, x = load(root)
    y = labels(table)
    cost_map = {"dd2": costs[0], "hepg2": costs[1]}
    oracle_rows, static_rows = [], []
    for seed in seeds:
        ctx, outcomes = make_context(table, x, y, development, pool, seed, cost_map)
        none_seen = np.zeros((len(ctx.ids), 2), dtype=bool)
        for model in MODELS:
            probs = fit_predict(Policy("static"), model, ctx, none_seen, np.full(none_seen.shape, -1, dtype=int))
            ranked = rank(ctx.ids, action_scores("adaptive", probs, none_seen, np.full(none_seen.shape, -1), cost_map)[0])
            for b in budgets:
                replay = AssayReplay(outcomes, cost_map, ctx.start_cost + b, ctx.start_cost)
                run_oracle_order(replay, ranked, outcomes, cost_map)
                oracle_rows.append({"seed": seed, "model": model, "additional_budget": b,
                                    "confirmed_hits": len(replay.confirmed)})
            static_rows += static_hits(ctx, outcomes, model, budgets)
    summary = order_ceiling(pd.DataFrame(oracle_rows), pd.DataFrame(static_rows))
    out = root / "reports/ceilings"
    out.mkdir(parents=True, exist_ok=True)
    suffix = "" if tuple(costs) == (1, 1) else f"_costs{costs[0]}to{costs[1]}"
    summary.to_csv(out / f"model_ranked_{pool}{suffix}.csv", index=False)
    write_json(out / f"model_ranked_{pool}{suffix}.json", {"pool": pool, "costs": cost_map, "seeds": list(seeds),
                                                          "budgets": budgets})
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--pool", choices=["development", "candidate"], default="development")
    parser.add_argument("--costs", default="1:1")
    args = parser.parse_args()
    d, h = (int(v) for v in args.costs.split(":"))
    frame = main(args.root, args.pool, (d, h))
    show = frame.round({"fixed_hits": 1, "oracle_hits": 1, "ceiling_pct": 3, "mean_diff": 1, "lo": 1, "hi": 1})
    print(show[["model", "additional_budget", "reference", "fixed_hits", "oracle_hits", "mean_diff", "lo", "hi", "ceiling_pct"]]
          .to_string(index=False))
