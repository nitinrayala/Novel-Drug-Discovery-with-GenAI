"""Adaptive assay scheduler and its comparators, driven through the AssayReplay simulator.

Implements SCHEDULER_PROTOCOL.md and its Amendments 1 and 2. Each batch of 32 assay actions is
chosen from model predictions only; results are used after the batch ends, then the
model is refit. The scheduler never sees an outcome except through AssayReplay.reveal.

The candidate pool is gated: `run --pool candidate` refuses unless `freeze` has recorded
hashes of this file, the protocol and the development summary, and none has changed.
Debug on `--pool development`, whose numbers are optimistic and are not evidence.
"""
from __future__ import annotations

import json
import time
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load, write_json
from .experiment import SEEDS, indexes, labels, scaffold_subset, train_ensemble
from .integrity import matches_recorded_hash, normalized_sha256
from .model import Config, IndependentBaseline, conditional_probabilities
from .replay import ASSAYS, AssayReplay, Candidate, run_fixed_route
from .routes import rank, route_scores

BATCH = 32
BUDGETS = [100, 200, 400, 600, 800, 1000, 1200, 1390]
MEMBER_OFFSETS = (0, 1000, 2000)
MODELS = ("neural", "rf", "logistic")
FROZEN = "reports/scheduler_frozen.json"


@dataclass(frozen=True)
class Policy:
    name: str
    mode: str = "adaptive"          # "adaptive": per-test choice; "compound_only": buy both tests
    learn: str = "partial"          # "partial" likelihood, or "complete_only" records
    exploration: float = 0.10
    retrain: bool = True            # False: keep the seed-trained model for the whole run
    first_assay: str = ""           # "" = choose per compound by expected cost; "dd2"/"hepg2" = always start there
    kappa: float = 0.0              # > 0: add kappa x ensemble spread of pBoth to the compound score (neural only)


PRIMARY = {"dd2": 80.0, "hepg2": 20.0, "potency": 6.3}   # Dd2 pass >=, HepG2 pass <=, 3D7 eligibility >=

RUNS = [
    (Policy("full"), "neural"), (Policy("full"), "rf"), (Policy("full"), "logistic"),
    (Policy("full_no_explore", exploration=0.0), "neural"),
    # Amendment 1 addendum 1: full scheduling logic with retraining off, to separate the two effects.
    (Policy("full_no_retrain", retrain=False), "neural"),
    # Amendment 1 addendum 2: same batching and retraining, but the first assay is fixed rather than chosen.
    (Policy("full_dd2_first", first_assay="dd2"), "neural"),
    (Policy("full_hepg2_first", first_assay="hepg2"), "neural"),
    (Policy("complete_only", learn="complete_only"), "neural"),
    (Policy("compound_only_10", mode="compound_only"), "neural"),
    (Policy("compound_only_0", mode="compound_only", exploration=0.0), "neural"),
    # Amendment 2: comparator 7, an adaptation of uncertainty-aware multi-assay active learning.
    (Policy("uncertainty_ucb", mode="compound_only", exploration=0.0, kappa=1.0), "neural"),
]

# Amendment 2: the threshold sensitivity grid runs only these.
CORE = {("full", "neural"), ("full_no_explore", "neural"), ("full_no_retrain", "neural"),
        ("full_dd2_first", "neural"), ("full_hepg2_first", "neural")}


def select_runs(subset="all"):
    if subset == "all":
        return list(RUNS)
    if subset == "core":
        return [(p, m) for p, m in RUNS if (p.name, m) in CORE]
    raise ValueError("subset must be 'all' or 'core'")


@dataclass
class Context:
    """Everything a scheduler may know: structure, known potency, and its own seed labels."""
    ids: list
    scaffolds: np.ndarray
    x: np.ndarray
    x_seed: np.ndarray
    y_seed: np.ndarray
    x_cal: np.ndarray
    y_cal: np.ndarray
    seed: int
    config: Config
    baselines: dict
    costs: dict
    start_cost: int


def training_set(policy, ctx, obs, val):
    """Seed records plus the revealed records this policy is allowed to learn from."""
    keep = obs.all(axis=1) if policy.learn == "complete_only" else obs.any(axis=1)
    x = np.vstack([ctx.x_seed, ctx.x[keep]])
    y = np.vstack([ctx.y_seed, np.where(obs[keep], val[keep], -1)]).astype(int)
    seen = np.vstack([np.ones(ctx.y_seed.shape, dtype=bool), obs[keep]])
    return x, y, seen


def fit_predict(policy, model, ctx, obs, val, with_spread=False):
    """Calibrated four-class probabilities for every pool compound; optionally the ensemble spread of pBoth."""
    if with_spread and model != "neural":
        raise ValueError("The uncertainty bonus needs the neural ensemble")
    x, y, seen = training_set(policy, ctx, obs, val)
    if model == "neural":
        predictor, _ = train_ensemble(x, y, ctx.config, [ctx.seed + o for o in MEMBER_OFFSETS], observed=seen)
    else:
        predictor = IndependentBaseline(model, ctx.baselines[model], ctx.seed).fit(x, y, seen)
    predictor.calibrate(ctx.x_cal, ctx.y_cal[:, 0] * 2 + ctx.y_cal[:, 1])
    probs = predictor.predict(ctx.x)
    if not with_spread:
        return probs
    # Standard deviation across members of their own (uncalibrated) pBoth: a crude three-sample spread.
    return probs, np.std([m.predict(ctx.x)[:, 3] for m in predictor.members], axis=0)


def action_scores(mode, probs, obs, val, costs, first_assay="", bonus=None):
    """Score of each compound's next assay and which assay that is (0 = Dd2, 1 = HepG2).

    `first_assay` forces every untested compound to start with that assay and scores it by that
    route's expected cost; compounds that already passed one assay always get the remaining one.
    `bonus` (compound-only mode) is added to pBoth, for the uncertainty-aware comparator.
    """
    p_dd2, p_hep, p_both = probs[:, 2] + probs[:, 3], probs[:, 1] + probs[:, 3], probs[:, 3]
    c_d, c_h = costs["dd2"], costs["hepg2"]
    route_d, route_h = c_d + p_dd2 * c_h, c_h + p_hep * c_d
    assay = np.where(route_d <= route_h, 0, 1)
    route = np.minimum(route_d, route_h)
    if first_assay == "dd2":
        assay, route = np.zeros_like(assay), route_d
    elif first_assay == "hepg2":
        assay, route = np.ones_like(assay), route_h
    tested, failed, complete = obs.any(axis=1), (obs & (val == 0)).any(axis=1), obs.all(axis=1)
    if mode == "compound_only":
        return np.where(tested, -np.inf, p_both + (0.0 if bonus is None else bonus)), assay
    score = p_both / route
    only_dd2 = obs[:, 0] & ~obs[:, 1] & (val[:, 0] == 1)
    only_hep = obs[:, 1] & ~obs[:, 0] & (val[:, 1] == 1)
    if only_dd2.any():
        cond = np.nan_to_num(conditional_probabilities(probs, dd2=1))
        score, assay = np.where(only_dd2, cond / c_h, score), np.where(only_dd2, 1, assay)
    if only_hep.any():
        cond = np.nan_to_num(conditional_probabilities(probs, hepg2=1))
        score, assay = np.where(only_hep, cond / c_d, score), np.where(only_hep, 0, assay)
    return np.where(failed | complete, -np.inf, score), assay


def pick_diverse(candidates, scaffolds, used, rng, k):
    """k random compounds, at most one per scaffold and avoiding scaffolds in `used`."""
    order = [candidates[j] for j in rng.permutation(len(candidates))]
    picked, seen = [], set(used)
    for i in order:
        if len(picked) == k:
            break
        if scaffolds[i] not in seen:
            picked.append(i)
            seen.add(scaffolds[i])
    for i in order:  # shortfall: fill from whatever is left
        if len(picked) == k:
            break
        if i not in picked:
            picked.append(i)
    return picked


def interleave(exploit, explore):
    """Spread exploration items evenly through the exploitation order, keeping both orders."""
    n, e = len(exploit) + len(explore), len(explore)
    slots, taken = [None] * n, set()
    for j in range(e):
        pos = min(n - 1, int((j + .5) * n / e))
        while pos in taken:
            pos = (pos + 1) % n
        taken.add(pos)
        slots[pos] = explore[j]
    rest = iter(exploit)
    return [slots[p] if p in taken else next(rest) for p in range(n)]


def build_batch(policy, scores, assay, ids, scaffolds, seed, batch_index, size=BATCH):
    """Ordered (compound index, assay) actions for one batch."""
    compound_only = policy.mode == "compound_only"
    nominal = size // 2 if compound_only else size
    eligible = np.flatnonzero(np.isfinite(scores))
    if not len(eligible):
        return []
    take = min(nominal, len(eligible))
    explore_n = min(int(round(policy.exploration * nominal)), take)
    order = sorted(eligible.tolist(), key=lambda i: (-scores[i], ids[i]))
    exploit, rest = order[:take - explore_n], order[take - explore_n:]
    rng = np.random.default_rng([seed, batch_index])
    explore = pick_diverse(rest, scaffolds, {scaffolds[i] for i in exploit}, rng, explore_n) if explore_n else []
    units = interleave(exploit, explore)
    if compound_only:
        return [(i, a) for i in units for a in (int(assay[i]), 1 - int(assay[i]))]
    return [(i, int(assay[i])) for i in units]


def run(policy, model, ctx, replay):
    """One full trajectory until the budget or the pool runs out; returns the action log."""
    n = len(ctx.ids)
    obs, val = np.zeros((n, 2), dtype=bool), np.full((n, 2), -1, dtype=int)
    cheapest = min(ctx.costs.values())
    rows, confirmed, batch, probs, bonus = [], 0, 0, None, None
    while replay.remaining >= cheapest:
        if probs is None or policy.retrain:
            if policy.kappa > 0:
                probs, spread = fit_predict(policy, model, ctx, obs, val, with_spread=True)
                bonus = policy.kappa * spread
            else:
                probs = fit_predict(policy, model, ctx, obs, val)
        scores, assay = action_scores(policy.mode, probs, obs, val, ctx.costs, policy.first_assay, bonus)
        actions = build_batch(policy, scores, assay, ctx.ids, ctx.scaffolds, ctx.seed, batch)
        if not actions:
            break
        stopped = False
        for i, a in actions:
            if not replay.affordable(ASSAYS[a]):
                stopped = True
                break
            result = replay.reveal(ctx.ids[i], ASSAYS[a])
            obs[i, a], val[i, a] = True, int(result)
            confirmed += int(obs[i].all() and val[i].all())
            rows.append({"batch": batch, "compound_id": ctx.ids[i], "assay": ASSAYS[a], "passed": bool(result),
                         "cum_cost": replay.spent - ctx.start_cost, "confirmed": confirmed})
        if stopped:
            break
        batch += 1
    if confirmed != len(replay.confirmed):
        raise AssertionError("Scheduler bookkeeping disagrees with the simulator")
    return pd.DataFrame(rows, columns=["batch", "compound_id", "assay", "passed", "cum_cost", "confirmed"])


def hits_at(log, budgets):
    """Confirmed hits after the last action that fits each budget (a run is a prefix of longer runs)."""
    cum, conf = log.cum_cost.to_numpy(), log.confirmed.to_numpy()
    out = {}
    for b in budgets:
        k = int(np.searchsorted(cum, b, side="right"))
        out[b] = (int(conf[k - 1]), int(cum[k - 1])) if k else (0, 0)
    return out


def relabel(table, thresholds=None):
    """Pass labels and a potency keep-mask for a threshold set; the primary set reproduces `labels(table)`.

    Dd2 passes at or above its cutoff, HepG2 at or below its cutoff, and a compound is kept when its
    known 3D7 potency is at or above the potency cutoff. Raising the potency cutoff restricts the pool;
    lowering it below the table's 6.3 eligibility cut cannot add compounds the frozen pipeline never kept.
    """
    t = {**PRIMARY, **(thresholds or {})}
    if t["potency"] < PRIMARY["potency"]:
        raise ValueError("Potency cutoffs below 6.3 are out of scope (Amendment 2)")
    y = np.column_stack([table.PCT_INHB_DD2 >= t["dd2"], table.PCT_INHIB_HEPG2 <= t["hepg2"]]).astype(int)
    return y, (table.pXC50_3D7 >= t["potency"]).to_numpy()


def threshold_suffix(thresholds):
    changed = {k: v for k, v in (thresholds or {}).items() if v != PRIMARY[k]}
    return "".join(f"_{k}{v:g}" for k, v in sorted(changed.items()))


def make_context(table, x, y, development, pool, seed, costs, keep=None):
    def part(name):
        idx = indexes(table, name)
        return idx if keep is None else idx[keep[idx]]

    tr = scaffold_subset(table, part("replay_train"), 200, seed)
    ca = scaffold_subset(table, part("replay_calibration"), 100, seed + 17)
    idx = part(pool)
    ids = table.iloc[idx].compound_id.tolist()
    ctx = Context(ids, table.iloc[idx].scaffold.to_numpy(), x[idx], x[tr], y[tr], x[ca], y[ca], seed,
                  Config(**development["config"]), development["baseline_settings"], dict(costs),
                  (len(tr) + len(ca)) * sum(costs.values()))
    outcomes = {cid: {"dd2": bool(a), "hepg2": bool(b)} for cid, (a, b) in zip(ids, y[idx])}
    return ctx, outcomes


def static_hits(ctx, outcomes, model, budgets):
    """Model-ranked fixed routes (comparators 2 and 4): rank once from the seed-trained model."""
    empty = np.zeros((len(ctx.ids), 2), dtype=bool)
    probs = fit_predict(Policy("static"), model, ctx, empty, np.full(empty.shape, -1, dtype=int))
    rows = []
    for first in ASSAYS:
        ranked = [Candidate(c, 0.) for c in rank(ctx.ids, route_scores(probs, first, ctx.costs))]
        for b in budgets:
            replay = AssayReplay(outcomes, ctx.costs, ctx.start_cost + b, ctx.start_cost)
            run_fixed_route(replay, ranked, first)
            rows.append({"seed": ctx.seed, "model": model, "first_assay": first,
                         "additional_budget": b, "confirmed_hits": len(replay.confirmed)})
    return rows


def check_static_against_week3(root: Path, seeds=SEEDS, budgets=BUDGETS):
    """The reference routes must reproduce the committed Week 3 numbers exactly.

    Runs only fixed-route baselines that Week 3 already ran; no scheduler touches the pool.
    """
    development = json.loads((root / "reports/development_summary.json").read_text())
    table, x = load(root)
    y = labels(table)
    rows = []
    for seed in seeds:
        ctx, outcomes = make_context(table, x, y, development, "candidate", seed, {"dd2": 1, "hepg2": 1})
        for model in MODELS:
            rows += static_hits(ctx, outcomes, model, budgets)
    mine = pd.DataFrame(rows).set_index(["seed", "model", "first_assay", "additional_budget"]).confirmed_hits
    committed = pd.read_csv(root / "reports/routes_week3/model_routes.csv").rename(columns={"method": "model"})
    committed = committed.set_index(["seed", "model", "first_assay", "additional_budget"]).confirmed_hits
    wrong = mine[mine != committed.reindex(mine.index)]
    if len(wrong):
        raise AssertionError(f"{len(wrong)} reference cells differ from the committed Week 3 routes")
    return len(mine)


def criterion(hits: pd.DataFrame, static: pd.DataFrame, budgets=BUDGETS, min_seeds=4, min_budgets=5):
    """Amendment 1, decision 7: paired difference over the better fixed route of the same predictor."""
    rows = []
    for model, group in static.groupby("model"):
        means = group.groupby(["additional_budget", "first_assay"]).confirmed_hits.mean().unstack()
        for budget in budgets:
            best = means.loc[budget].idxmax()
            ref = group[(group.additional_budget == budget) & (group.first_assay == best)].set_index("seed").confirmed_hits
            for policy, part in hits[(hits.model == model) & (hits.additional_budget == budget)].groupby("policy"):
                diff = part.set_index("seed").confirmed_hits - ref
                rows.append({"policy": policy, "model": model, "additional_budget": budget, "reference": best,
                             "mean_diff": float(diff.mean()), "seeds_positive": int((diff > 0).sum()), "seeds": len(diff),
                             "counts": bool(diff.mean() > 0 and (diff > 0).sum() >= min_seeds)})
    frame = pd.DataFrame(rows)
    verdict = frame.groupby(["policy", "model"]).counts.sum().rename("budgets_counted").reset_index()
    verdict["meets_criterion"] = verdict.budgets_counted >= min_budgets
    return frame, verdict


def frozen_state(root: Path) -> dict:
    return {"scheduler_sha256": normalized_sha256(root / "tcams/scheduler.py"),
            "protocol_sha256": normalized_sha256(root / "SCHEDULER_PROTOCOL.md"),
            "development_summary_sha256": normalized_sha256(root / "reports/development_summary.json"),
            "runs": [[asdict(p), m] for p, m in RUNS], "core": sorted(f"{p}|{m}" for p, m in CORE),
            "primary_thresholds": PRIMARY, "batch": BATCH, "budgets": BUDGETS, "seeds": SEEDS}


def freeze(root: Path):
    path = root / FROZEN
    if path.exists():
        raise RuntimeError("Scheduler design is already frozen")
    write_json(path, {**frozen_state(root), "frozen_at_utc": datetime.now(timezone.utc).isoformat()})
    return path


def require_frozen(root: Path):
    path = root / FROZEN
    if not path.exists():
        raise RuntimeError("Run `freeze` before touching the candidate pool")
    recorded = {k: v for k, v in json.loads(path.read_text()).items() if k != "frozen_at_utc"}
    if recorded != json.loads(json.dumps(frozen_state(root))):
        raise RuntimeError("Scheduler, protocol or development summary changed since it was frozen; "
                           "add a dated amendment and re-freeze")


def benchmark(root: Path, pool="development", costs=(1, 1), runs=None, seeds=SEEDS, budgets=BUDGETS,
              thresholds=None, subset="all"):
    if pool == "candidate":
        require_frozen(root)
    runs = select_runs(subset) if runs is None else runs
    audit = json.loads((root / "reports/data_audit.json").read_text())
    if not matches_recorded_hash(root / "data/processed/eligible_compounds.csv", audit["eligible_sha256"]):
        raise ValueError("Eligible table differs from the verified split")
    development = json.loads((root / "reports/development_summary.json").read_text())
    table, x = load(root)
    y, keep = relabel(table, thresholds)
    cost_map = {"dd2": costs[0], "hepg2": costs[1]}
    suffix = ("" if tuple(costs) == (1, 1) else f"_costs{costs[0]}to{costs[1]}") + threshold_suffix(thresholds) \
        + ("_core" if subset == "core" else "")
    out = root / f"reports/scheduler_{pool}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    hit_rows, static_rows, trajectories, starts = [], [], [], {}
    for seed in seeds:
        ctx, outcomes = make_context(table, x, y, development, pool, seed, cost_map, keep)
        starts[str(seed)] = ctx.start_cost
        for model in sorted({m for _, m in runs}):
            static_rows += static_hits(ctx, outcomes, model, budgets)
        for policy, model in runs:
            began = time.perf_counter()
            replay = AssayReplay(outcomes, cost_map, ctx.start_cost + max(budgets), ctx.start_cost)
            log = run(policy, model, ctx, replay)
            for b, (hits, spent) in hits_at(log, budgets).items():
                hit_rows.append({"seed": seed, "policy": policy.name, "model": model, "additional_budget": b,
                                 "confirmed_hits": hits, "spent": spent})
            trajectories.append(log.assign(seed=seed, policy=policy.name, model=model))
            print(f"seed {seed} {policy.name:<17}{model:<9}{len(log):>5} actions {log.confirmed.max() if len(log) else 0:>4} hits "
                  f"{time.perf_counter() - began:5.1f}s", flush=True)
    hits, static = pd.DataFrame(hit_rows), pd.DataFrame(static_rows)
    detail, verdict = criterion(hits, static, budgets)
    hits.to_csv(out / "hits_by_budget.csv", index=False)
    static.to_csv(out / "static_routes.csv", index=False)
    pd.concat(trajectories).to_csv(out / "trajectories.csv", index=False)
    detail.to_csv(out / "criterion_detail.csv", index=False)
    verdict.to_csv(out / "criterion_verdict.csv", index=False)
    write_json(out / "manifest.json", {"pool": pool, "costs": cost_map, "seeds": list(seeds), "budgets": budgets,
                                       "thresholds": {**PRIMARY, **(thresholds or {})}, "subset": subset,
                                       "batch": BATCH, "start_costs": starts, "pool_size": len(ctx.ids),
                                       "runs": [[asdict(p), m] for p, m in runs],
                                       "evidence": "development pool is optimistic and is not evidence" if pool == "development"
                                       else "frozen candidate run"})
    return hits, static, detail, verdict


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["run", "freeze"])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--pool", choices=["development", "candidate"], default="development")
    parser.add_argument("--costs", default="1:1", help="Dd2:HepG2 assay cost ratio, integers")
    parser.add_argument("--dd2-cut", type=float, help="Dd2 pass cutoff (primary 80)")
    parser.add_argument("--hepg2-cut", type=float, help="HepG2 pass cutoff (primary 20)")
    parser.add_argument("--potency-min", type=float, help="3D7 cutoff, 6.3 or higher (primary 6.3)")
    parser.add_argument("--subset", choices=["all", "core"], default="all")
    args = parser.parse_args()
    if args.stage == "freeze":
        print(f"Frozen: {freeze(args.root)}")
    else:
        dd2, hepg2 = (int(v) for v in args.costs.split(":"))
        chosen = {k: v for k, v in (("dd2", args.dd2_cut), ("hepg2", args.hepg2_cut), ("potency", args.potency_min))
                  if v is not None}
        _, _, _, verdict = benchmark(args.root, args.pool, (dd2, hepg2), thresholds=chosen or None, subset=args.subset)
        print(verdict.to_string(index=False))
