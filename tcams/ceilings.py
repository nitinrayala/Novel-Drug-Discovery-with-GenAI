"""Oracle upper-bound policies, run through the same replay simulator as every baseline.

These policies read the recorded outcomes on purpose, so they cross the information
boundary that AssayReplay enforces for real methods. They are ceilings, not methods:
  oracle_order  random ranking, but each compound runs its failing assay first
                (the most that choosing test order could add to an unranked list);
  oracle_rank   true hits first, so every assay spent confirms a compound
                (the most that compound selection could add).
Compared with the fixed routes at matched budget they bound what an adaptive scheduler
can gain, in hits rather than in assays.

Before reporting, the harness reproduces the committed Week 2 random-ranking fixed-route
means exactly; a mismatch aborts the run.
"""
from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from .data import write_json
from .experiment import SEEDS
from .integrity import matches_recorded_hash
from .replay import ASSAYS, AssayReplay, Candidate, run_fixed_route

BUDGETS = [100, 200, 400, 600, 800, 1000]
COST_RATIOS = [(1, 1), (1, 3), (3, 1)]  # (dd2, hepg2): sensitivity scenarios, not lab prices


def run_oracle_order(replay: AssayReplay, ranked: list[str], outcomes: dict, costs: dict):
    """Per compound, buy the assay that fails first; a both-pass compound costs both."""
    cheapest = min(ASSAYS, key=lambda a: (costs[a], a))
    for compound in ranked:
        failing = [a for a in ASSAYS if not outcomes[compound][a]]
        first = min(failing, key=lambda a: (costs[a], a)) if failing else cheapest
        if not replay.affordable(first):
            break
        # Only a both-pass compound passes its first assay, mirroring run_fixed_route.
        if replay.reveal(compound, first):
            second = ASSAYS[1 - ASSAYS.index(first)]
            if replay.affordable(second):
                replay.reveal(compound, second)


def candidate_pool(root: Path):
    audit = json.loads((root / "reports/data_audit.json").read_text())
    source = root / "data/processed/eligible_compounds.csv"
    if not matches_recorded_hash(source, audit["eligible_sha256"]):
        raise ValueError("Eligible table differs from the verified split")
    table = pd.read_csv(source)
    pool = table.loc[table.partition.eq("candidate")].sort_values("compound_id")
    ids = pool.compound_id.tolist()
    outcomes = {c: {"dd2": bool(a), "hepg2": bool(b)}
                for c, a, b in pool[["compound_id", "dd2_pass", "hepg2_pass"]].itertuples(index=False, name=None)}
    return ids, outcomes


def simulate(ids, outcomes, seeds=SEEDS, budgets=BUDGETS, cost_ratios=COST_RATIOS):
    rows = []
    for cost_dd2, cost_hepg2 in cost_ratios:
        costs = {"dd2": cost_dd2, "hepg2": cost_hepg2}
        cheapest = min(ASSAYS, key=lambda a: (costs[a], a))
        for seed in seeds:
            # Same permutation recipe as tcams/replay.py, so random ranking matches Week 2.
            shuffled = [ids[i] for i in np.random.default_rng(seed).permutation(len(ids))]
            hit_first = sorted(shuffled, key=lambda c: not all(outcomes[c].values()))  # stable
            for budget in budgets:
                def play(policy):
                    replay = AssayReplay(outcomes, costs, budget, 0)
                    policy(replay)
                    return len(replay.confirmed)
                fixed = [Candidate(c, 0.) for c in shuffled]
                ranked_hits = [Candidate(c, 0.) for c in hit_first]
                results = {
                    "random_dd2_first": play(lambda r: run_fixed_route(r, fixed, "dd2")),
                    "random_hepg2_first": play(lambda r: run_fixed_route(r, fixed, "hepg2")),
                    "oracle_order": play(lambda r: run_oracle_order(r, shuffled, outcomes, costs)),
                    "oracle_rank": play(lambda r: run_fixed_route(r, ranked_hits, cheapest)),
                }
                rows += [{"cost_dd2": cost_dd2, "cost_hepg2": cost_hepg2, "seed": seed,
                          "additional_budget": budget, "policy": p, "confirmed_hits": h}
                         for p, h in results.items()]
    return pd.DataFrame(rows)


def check_against_week2(frame: pd.DataFrame, root: Path):
    """Equal-cost random fixed routes must match the committed Week 2 summary exactly."""
    committed = pd.read_csv(root / "reports/replay_week2/summary.csv")
    committed = committed[committed.ranking.eq("random")].set_index(["additional_budget", "first_assay"]).mean_hits
    mine = frame[(frame.cost_dd2 == 1) & (frame.cost_hepg2 == 1)
                 & frame.policy.isin(["random_dd2_first", "random_hepg2_first"])]
    mine = mine.assign(first_assay=mine.policy.str.removeprefix("random_").str.removesuffix("_first"))
    mine = mine.groupby(["additional_budget", "first_assay"]).confirmed_hits.mean()
    for key, value in mine.items():
        if not np.isclose(value, committed[key]):
            raise AssertionError(f"Harness disagrees with committed Week 2 at {key}: {value} vs {committed[key]}")
    return len(mine)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    mean = frame.groupby(["cost_dd2", "cost_hepg2", "additional_budget", "policy"]).confirmed_hits.mean().unstack()
    best_fixed = mean[["random_dd2_first", "random_hepg2_first"]].max(axis=1)
    mean["best_fixed_random"] = best_fixed
    mean["order_ceiling_hits"] = mean.oracle_order - best_fixed
    mean["order_ceiling_pct"] = mean.order_ceiling_hits / best_fixed
    mean["rank_ceiling_hits"] = mean.oracle_rank - best_fixed
    return mean.reset_index()


def main(root: Path):
    ids, outcomes = candidate_pool(root)
    frame = simulate(ids, outcomes)
    matched = check_against_week2(frame, root)
    out = root / "reports/ceilings"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "ceilings.csv", index=False)
    summary = summarize(frame)
    summary.to_csv(out / "summary.csv", index=False)
    write_json(out / "manifest.json", {"candidate_count": len(ids),
                                       "candidate_both_pass": sum(all(v.values()) for v in outcomes.values()),
                                       "seeds": SEEDS, "budgets": BUDGETS, "cost_ratios": COST_RATIOS,
                                       "week2_cells_reproduced_exactly": matched})
    print(f"harness reproduces {matched} committed Week 2 cells exactly\n")
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    print(main(parser.parse_args().root).round(3).to_string(index=False))
