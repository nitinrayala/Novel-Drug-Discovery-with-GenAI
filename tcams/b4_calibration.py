"""Task B4: does the model stay calibrated once the scheduler starts choosing which compounds to test?

Calibration on a random seed set says little about probabilities on the compounds a greedy scheduler picks, which
are the ones the model likes best. This replays the primary full method (neural) with extra logging: for every
purchased assay it records the probability the model gave that assay a pass, and the observed result.

The scheduler file is frozen by hash, so the loop is re-implemented here, and it must reproduce the frozen action
sequence exactly for every seed or the analysis aborts. The candidate pool is read only through the replay simulator
and the run is gated behind the freeze like every other candidate-pool analysis.
"""
from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load, write_json
from .experiment import SEEDS
from .model import conditional_probabilities
from .replay import ASSAYS, AssayReplay
from .scheduler import (Policy, action_scores, build_batch, fit_predict, make_context, relabel, require_frozen)

BUCKETS = [("early (batches 0-4)", 0, 5), ("middle (5-14)", 5, 15), ("late (15+)", 15, 10 ** 9)]


def expected_ece(predicted, observed, bins=5):
    """Expected calibration error with equal-count bins (small samples make fixed-width bins empty)."""
    predicted, observed = np.asarray(predicted, float), np.asarray(observed, float)
    if len(predicted) < bins:
        return float("nan")
    order = np.argsort(predicted, kind="stable")
    chunks = np.array_split(order, bins)
    return float(sum(len(c) / len(order) * abs(predicted[c].mean() - observed[c].mean()) for c in chunks))


def summarize(frame, by):
    rows = []
    for key, g in frame.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), "n": len(g), "mean_predicted": g.predicted.mean(), "observed_rate": g.observed.mean(),
                     "gap": g.predicted.mean() - g.observed.mean(), "brier": float(np.mean((g.predicted - g.observed) ** 2)),
                     "ece": expected_ece(g.predicted, g.observed)})
    return pd.DataFrame(rows)


def run_logged(policy, model, ctx, replay):
    """The scheduler's loop (tcams.scheduler.run) with the predicted pass probability of every purchase logged."""
    n = len(ctx.ids)
    obs, val = np.zeros((n, 2), dtype=bool), np.full((n, 2), -1, dtype=int)
    cheapest = min(ctx.costs.values())
    rows, batch, probs = [], 0, None
    while replay.remaining >= cheapest:
        if probs is None or policy.retrain:
            probs = fit_predict(policy, model, ctx, obs, val)
        scores, assay = action_scores(policy.mode, probs, obs, val, ctx.costs, policy.first_assay)
        actions = build_batch(policy, scores, assay, ctx.ids, ctx.scaffolds, ctx.seed, batch)
        if not actions:
            break
        marginal = (probs[:, 2] + probs[:, 3], probs[:, 1] + probs[:, 3])
        after_dd2 = np.nan_to_num(conditional_probabilities(probs, dd2=1))     # P(HepG2 passes | Dd2 passed)
        after_hepg2 = np.nan_to_num(conditional_probabilities(probs, hepg2=1))  # P(Dd2 passes | HepG2 passed)
        stopped = False
        for i, a in actions:
            if not replay.affordable(ASSAYS[a]):
                stopped = True
                break
            second = bool(obs[i].any())
            predicted = (after_dd2[i] if a == 1 else after_hepg2[i]) if second else marginal[a][i]
            result = replay.reveal(ctx.ids[i], ASSAYS[a])
            obs[i, a], val[i, a] = True, int(result)
            rows.append({"batch": batch, "compound_id": ctx.ids[i], "assay": ASSAYS[a], "stage": "second" if second else "first",
                         "predicted": float(predicted), "observed": int(result)})
        if stopped:
            break
        batch += 1
    return pd.DataFrame(rows)


def main(root: Path):
    require_frozen(root)
    development = json.loads((root / "reports/development_summary.json").read_text())
    table, x = load(root)
    y, keep = relabel(table)
    frozen = pd.read_csv(root / "reports/scheduler_candidate/trajectories.csv")
    logs, initial = [], []
    for seed in SEEDS:
        ctx, outcomes = make_context(table, x, y, development, "candidate", seed, {"dd2": 1, "hepg2": 1}, keep)
        replay = AssayReplay(outcomes, ctx.costs, ctx.start_cost + 1390, ctx.start_cost)
        log = run_logged(Policy("full"), "neural", ctx, replay)
        ref = frozen[(frozen.seed == seed) & (frozen.policy == "full") & (frozen.model == "neural")]
        if not (log.compound_id.tolist() == ref.compound_id.tolist() and log.assay.tolist() == ref.assay.tolist()
                and log.observed.tolist() == ref.passed.astype(int).tolist()):
            raise AssertionError(f"Logged replay differs from the frozen trajectory for seed {seed}")
        logs.append(log.assign(seed=seed))
        # Reference: the seed-trained model's probabilities against EVERY candidate's true outcome, no selection.
        none = np.zeros((len(ctx.ids), 2), dtype=bool)
        p = fit_predict(Policy("static"), "neural", ctx, none, np.full(none.shape, -1, dtype=int))
        for a, name in enumerate(ASSAYS):
            truth = np.array([outcomes[c][name] for c in ctx.ids], dtype=int)
            initial.append(pd.DataFrame({"seed": seed, "assay": name, "predicted": p[:, 2] + p[:, 3] if a == 0 else p[:, 1] + p[:, 3],
                                         "observed": truth}))
    frame = pd.concat(logs, ignore_index=True)
    frame["bucket"] = pd.cut(frame.batch, [-1, 4, 14, 10 ** 9], labels=[b for b, _, _ in BUCKETS]).astype(str)
    reference = pd.concat(initial, ignore_index=True)
    by_stage = summarize(frame, ["stage", "assay"])
    by_bucket = summarize(frame[frame.stage == "first"], ["assay", "bucket"])
    unselected = summarize(reference, ["assay"])
    out = root / "reports/b4"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "purchases.csv", index=False)
    by_stage.to_csv(out / "by_stage.csv", index=False)
    by_bucket.to_csv(out / "first_assay_by_round.csv", index=False)
    unselected.to_csv(out / "unselected_reference.csv", index=False)
    write_json(out / "manifest.json", {"seeds": SEEDS, "policy": "full", "model": "neural",
                                       "verified_against_frozen_trajectories": True})
    return by_stage, by_bucket, unselected


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    by_stage, by_bucket, unselected = main(parser.parse_args().root)
    for title, frame in (("Unselected reference: seed-trained model vs every candidate's true outcome", unselected),
                         ("Purchased assays by stage (selected by the scheduler)", by_stage),
                         ("First assays by round", by_bucket)):
        print(f"\n{title}")
        print(frame.round(3).to_string(index=False))
