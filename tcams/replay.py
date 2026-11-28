"""Offline assay replay with fixed-route baselines."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from .data import sha256, write_json
from .experiment import SEEDS, scaffold_subset
from .integrity import matches_recorded_hash

Assay = Literal["dd2", "hepg2"]
ASSAYS: tuple[Assay, Assay] = ("dd2", "hepg2")


@dataclass(frozen=True)
class Candidate:
    compound_id: str
    potency: float


class AssayReplay:
    """The evaluator owns recorded outcomes and exposes purchased pass/fail labels."""

    def __init__(self, outcomes: dict[str, dict[Assay, bool]], costs: dict[Assay, int],
                 total_budget: int, starting_cost: int = 0):
        if set(costs) != set(ASSAYS) or any(type(cost) is not int or cost <= 0 for cost in costs.values()):
            raise ValueError("Both assay costs must be positive integers")
        if not 0 <= starting_cost <= total_budget:
            raise ValueError("Starting information must fit the budget")
        if any(set(row) != set(ASSAYS) or any(type(value) is not bool for value in row.values())
               for row in outcomes.values()):
            raise ValueError("Candidates must have both recorded pass/fail outcomes")
        self.__outcomes = {compound: dict(row) for compound, row in outcomes.items()}
        self.__costs = dict(costs)
        self.__budget = total_budget
        self.__spent = starting_cost
        self.__observed: dict[str, dict[Assay, bool]] = {}

    @property
    def spent(self):
        return self.__spent

    @property
    def remaining(self):
        return self.__budget - self.__spent

    def affordable(self, assay: Assay):
        return self.__costs[assay] <= self.remaining

    def reveal(self, compound: str, assay: Assay) -> bool:
        if compound not in self.__outcomes or assay not in self.__costs:
            raise ValueError("Unknown compound or assay")
        if assay in self.__observed.get(compound, {}):
            raise ValueError("Assay result already purchased")
        if not self.affordable(assay):
            raise ValueError("Assay exceeds remaining budget")
        result = self.__outcomes[compound][assay]
        self.__spent += self.__costs[assay]
        self.__observed.setdefault(compound, {})[assay] = result
        return result

    @property
    def confirmed(self):
        return frozenset(compound for compound, row in self.__observed.items()
                         if len(row) == 2 and all(row.values()))

    @property
    def unfinished(self):
        return sum(len(row) == 1 and all(row.values()) for row in self.__observed.values())

    @property
    def actions(self):
        return sum(map(len, self.__observed.values()))


def run_fixed_route(replay: AssayReplay, ranked: list[Candidate], first: Assay):
    """Run one compound at a time, stopping follow-up after a failure."""
    second = ASSAYS[1 - ASSAYS.index(first)]
    for candidate in ranked:
        if not replay.affordable(first):
            break
        if replay.reveal(candidate.compound_id, first) and replay.affordable(second):
            replay.reveal(candidate.compound_id, second)


def benchmark(root: Path):
    source = root / "data/processed/eligible_compounds.csv"
    audit = json.loads((root / "reports/data_audit.json").read_text())
    source_hash = sha256(source)
    if not matches_recorded_hash(source, audit["eligible_sha256"]):
        raise ValueError("Eligible table differs from the verified split")
    table = pd.read_csv(source)
    if not table.compound_id.is_unique or table.groupby("scaffold").partition.nunique().max() != 1:
        raise ValueError("Replay requires unique compounds and disjoint scaffold partitions")
    pool = table.loc[table.partition.eq("candidate")].sort_values("compound_id")
    if not pool[["dd2_pass", "hepg2_pass"]].isin([0, 1]).all().all():
        raise ValueError("Candidate pool contains missing or invalid outcomes")
    candidates = [Candidate(cid, potency) for cid, potency in
                  pool[["compound_id", "pXC50_3D7"]].itertuples(index=False, name=None)]
    outcomes = {cid: {"dd2": bool(dd2), "hepg2": bool(hepg2)} for cid, dd2, hepg2 in
                pool[["compound_id", "dd2_pass", "hepg2_pass"]].itertuples(index=False, name=None)}
    scaffolds = dict(zip(pool.compound_id, pool.scaffold))
    pool_hits = int(pool.joint_class.eq(3).sum())
    training = np.flatnonzero(table.partition.eq("replay_train"))
    calibration = np.flatnonzero(table.partition.eq("replay_calibration"))
    costs = dict.fromkeys(ASSAYS, 1)
    budgets = [0, 100, 200, 400, 600, 800, 1000, 1200, 2 * len(pool)]
    potency_ranked = sorted(candidates, key=lambda c: (-c.potency, c.compound_id))
    rows, starts = [], {}
    for seed in SEEDS:
        train = scaffold_subset(table, training, 200, seed)
        calibrate = scaffold_subset(table, calibration, 100, seed + 17)
        starting_cost = (len(train) + len(calibrate)) * sum(costs.values())
        starts[str(seed)] = {
            "training_ids": table.iloc[train].compound_id.tolist(),
            "calibration_ids": table.iloc[calibrate].compound_id.tolist(),
            "assay_cost": starting_cost,
        }
        shuffled = [candidates[i] for i in np.random.default_rng(seed).permutation(len(candidates))]
        for extra in budgets:
            for ranking, ranked in [("random", shuffled), ("potency", potency_ranked)]:
                for first in ASSAYS:
                    replay = AssayReplay(outcomes, costs, starting_cost + extra, starting_cost)
                    run_fixed_route(replay, ranked, first)
                    hits = len(replay.confirmed)
                    rows.append({
                        "seed": seed, "ranking": ranking, "first_assay": first,
                        "starting_cost": starting_cost, "additional_budget": extra,
                        "total_budget": starting_cost + extra, "total_spent": replay.spent,
                        "unspent_budget": replay.remaining, "candidate_assays": replay.actions,
                        "confirmed_hits": hits, "unfinished_compounds": replay.unfinished,
                        "confirmed_scaffolds": len({scaffolds[cid] for cid in replay.confirmed}),
                        "fraction_candidates_hits_recovered": hits / pool_hits,
                        "total_cost_per_hit": replay.spent / hits if hits else None,
                    })
    out = root / "reports/replay_week2"
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "fixed_routes.csv", index=False)
    summary = frame.groupby(["additional_budget", "ranking", "first_assay"])["confirmed_hits"].agg(
        mean_hits="mean", min_hits="min", max_hits="max"
    ).reset_index()
    summary.to_csv(out / "summary.csv", index=False)
    write_json(out / "replay_manifest.json", {
        "source_sha256": source_hash, "candidate_count": len(pool),
        "candidate_both_pass": pool_hits, "assay_costs": costs,
        "additional_budgets": budgets, "starting_partitions": starts,
    })
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    print(benchmark(parser.parse_args().root).to_string(index=False))
