"""Model-ranked fixed-route baselines (no adaptation, no retraining during the replay).

Each seed trains on its ~200-compound starting set, calibrates on its ~100-compound
calibration set, scores every candidate once from structure and known 3D7 potency,
and then runs a fixed assay order down that static ranking. Candidate outcomes are
reachable only through the AssayReplay simulator.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load, write_json
from .experiment import SEEDS, indexes, labels, scaffold_subset, train_ensemble
from .integrity import matches_recorded_hash
from .model import Config, IndependentBaseline
from .replay import ASSAYS, AssayReplay, Candidate, run_fixed_route

COSTS = dict.fromkeys(ASSAYS, 1)
BUDGETS = [0, 100, 200, 400, 600, 800, 1000, 1200, 1390]


def route_scores(p, first, costs=COSTS):
    """pBoth divided by expected cost of the route that starts with `first`."""
    p_dd2, p_hepg2, p_both = p[:, 2] + p[:, 3], p[:, 1] + p[:, 3], p[:, 3]
    if first == "dd2":
        return p_both / (costs["dd2"] + p_dd2 * costs["hepg2"])
    return p_both / (costs["hepg2"] + p_hepg2 * costs["dd2"])


def rank(compound_ids, scores):
    """Descending score; ties broken by compound id so runs are reproducible."""
    order = sorted(range(len(compound_ids)), key=lambda i: (-scores[i], compound_ids[i]))
    return [compound_ids[i] for i in order]


def starting_predictions(table, x, y, config, baselines, seed, test):
    """Fit on the seed's starting sets and predict candidates from features only."""
    tr = scaffold_subset(table, indexes(table, "replay_train"), 200, seed)
    ca = scaffold_subset(table, indexes(table, "replay_calibration"), 100, seed + 17)
    ensemble, _ = train_ensemble(x[tr], y[tr], config, [seed + o for o in (0, 1000, 2000)])
    ensemble.calibrate(x[ca], y[ca, 0] * 2 + y[ca, 1])
    predictions = {"neural": ensemble.predict(x[test])}
    seen = np.ones_like(y[tr], dtype=bool)
    for kind, strength in baselines.items():
        model = IndependentBaseline(kind, strength, seed).fit(x[tr], y[tr], seen)
        model.calibrate(x[ca], y[ca, 0] * 2 + y[ca, 1])
        predictions[kind] = model.predict(x[test])
    return predictions, 2 * (len(tr) + len(ca))


def benchmark(root: Path):
    audit = json.loads((root / "reports/data_audit.json").read_text())
    if not matches_recorded_hash(root / "data/processed/eligible_compounds.csv", audit["eligible_sha256"]):
        raise ValueError("Eligible table differs from the verified split")
    development = json.loads((root / "reports/development_summary.json").read_text())
    config, baselines = Config(**development["config"]), development["baseline_settings"]
    table, x = load(root)
    y = labels(table)
    test = indexes(table, "candidate")
    ids = table.iloc[test].compound_id.tolist()
    # Replay-side view of the candidates; the models never see these outcomes.
    outcomes = {cid: {"dd2": bool(a), "hepg2": bool(b)} for cid, (a, b) in zip(ids, y[test])}
    scaffolds = dict(zip(ids, table.iloc[test].scaffold))
    pool_hits = sum(all(row.values()) for row in outcomes.values())
    rows = []
    for seed in SEEDS:
        predictions, start_cost = starting_predictions(table, x, y, config, baselines, seed, test)
        print(f"seed {seed}: models fitted, starting cost {start_cost}", flush=True)
        for method, p in predictions.items():
            for first in ASSAYS:
                ranked = [Candidate(cid, 0.) for cid in rank(ids, route_scores(p, first))]
                for extra in BUDGETS:
                    replay = AssayReplay(outcomes, COSTS, start_cost + extra, start_cost)
                    run_fixed_route(replay, ranked, first)
                    hits = len(replay.confirmed)
                    rows.append({
                        "seed": seed, "method": method, "first_assay": first,
                        "starting_cost": start_cost, "additional_budget": extra,
                        "total_spent": replay.spent, "candidate_assays": replay.actions,
                        "confirmed_hits": hits, "unfinished_compounds": replay.unfinished,
                        "confirmed_scaffolds": len({scaffolds[c] for c in replay.confirmed}),
                        "fraction_candidates_hits_recovered": hits / pool_hits,
                        "total_cost_per_hit": replay.spent / hits if hits else None,
                    })
    out = root / "reports/routes_week3"
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "model_routes.csv", index=False)
    summary = frame.groupby(["additional_budget", "method", "first_assay"])["confirmed_hits"].agg(
        mean_hits="mean", min_hits="min", max_hits="max").reset_index()
    summary.to_csv(out / "summary.csv", index=False)
    write_json(out / "manifest.json", {"candidate_count": len(ids), "candidate_both_pass": pool_hits,
                                       "assay_costs": COSTS, "budgets": BUDGETS, "seeds": SEEDS,
                                       "config": development["config"], "baseline_settings": baselines})
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    print(benchmark(parser.parse_args().root).to_string(index=False))
