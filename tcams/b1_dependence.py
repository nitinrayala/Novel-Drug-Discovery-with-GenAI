"""Task B1: does the joint network beat independent models, and are the outcomes dependent given structure?

Uses only the non-candidate partitions (development, replay_train, replay_calibration), so it reads no
candidate labels. Scaffold-grouped cross-validation gives out-of-fold predictions for three models:
the joint neural ensemble, and independent random-forest and logistic models whose joint probability is
the product of their endpoint probabilities. Every model is temperature-calibrated on a held-out slice of
its own training fold, as in the frozen pipeline. Intervals come from resampling whole scaffolds.

Two questions:
  1. Joint versus independent: paired per-compound differences in joint log loss and Brier score, and in
     both-pass AUC. Negative loss differences favour the joint network.
  2. Dependence given structure: the correlation between the independent models' residuals, and how far
     their product misses the observed joint pass rate. The marginal odds ratio cannot answer this: two
     outcomes can look independent overall yet be dependent given structure, or the reverse.
"""
from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from .data import group_partition, load, write_json
from .experiment import labels, train_ensemble
from .model import Config, IndependentBaseline

FOLDS, REPEATS = 5, 2000


def joint_class(y):
    return np.asarray(y)[:, 0] * 2 + np.asarray(y)[:, 1]


def per_compound_log_loss(y, p):
    return -np.log(np.clip(np.asarray(p)[np.arange(len(p)), joint_class(y)], 1e-8, 1))


def per_compound_brier(y, p):
    return np.sum((np.asarray(p) - np.eye(4)[joint_class(y)]) ** 2, axis=1)


def residual_correlation(y, p_dd2, p_hepg2):
    """Correlation of (outcome - predicted pass probability) across the two endpoints."""
    y = np.asarray(y)
    return float(np.corrcoef(y[:, 0] - p_dd2, y[:, 1] - p_hepg2)[0, 1])


def product_gap(y, p_dd2, p_hepg2):
    """Observed both-pass rate minus the mean of the independent models' product."""
    y = np.asarray(y)
    return float(np.mean((y[:, 0] == 1) & (y[:, 1] == 1)) - np.mean(p_dd2 * p_hepg2))


def cluster_bootstrap(groups, statistic, repeats=REPEATS, seed=8402):
    """Point estimate and 95% interval of statistic(index array), resampling whole groups."""
    groups = np.asarray(groups)
    unique = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in unique]
    rng = np.random.default_rng(seed)
    point = statistic(np.arange(len(groups)))
    draws = [statistic(np.concatenate([members[i] for i in rng.integers(len(unique), size=len(unique))]))
             for _ in range(repeats)]
    lo, hi = np.quantile(draws, [.025, .975])
    return {"estimate": float(point), "lo": float(lo), "hi": float(hi), "excludes_zero": bool(lo > 0 or hi < 0)}


def out_of_fold(table, x, y, config, baselines, folds=FOLDS, seed=101):
    """Out-of-fold four-class probabilities, and endpoint probabilities, for the three models."""
    groups = table.scaffold.to_numpy()
    n = len(table)
    joint = {m: np.zeros((n, 4)) for m in ("neural", "rf", "logistic")}
    marginal = {m: np.zeros((n, 2)) for m in ("rf", "logistic")}
    for fold, (train, test) in enumerate(GroupKFold(n_splits=folds).split(x, y, groups)):
        split = group_partition(groups[train], {"fit": .8, "cal": .2}, seed + fold)
        fit, cal = train[split == "fit"], train[split == "cal"]
        seen = np.ones((len(fit), 2), dtype=bool)
        ensemble, _ = train_ensemble(x[fit], y[fit], config, [seed + fold + o for o in (0, 1000, 2000)])
        ensemble.calibrate(x[cal], joint_class(y[cal]))
        joint["neural"][test] = ensemble.predict(x[test])
        for kind in ("rf", "logistic"):
            model = IndependentBaseline(kind, baselines[kind], seed + fold).fit(x[fit], y[fit], seen)
            model.calibrate(x[cal], joint_class(y[cal]))
            p = model.predict(x[test])
            joint[kind][test] = p
            marginal[kind][test] = np.column_stack([p[:, 2] + p[:, 3], p[:, 1] + p[:, 3]])
    return joint, marginal


def analyse(table, y, joint, marginal):
    groups = table.scaffold.to_numpy()
    both = (joint_class(y) == 3).astype(int)
    rows = []
    for kind in ("rf", "logistic"):
        for label, per in (("joint log loss", per_compound_log_loss), ("joint Brier", per_compound_brier)):
            diff = per(y, joint["neural"]) - per(y, joint[kind])
            rows.append({"question": "joint vs independent", "baseline": kind, "quantity": f"{label}: neural - {kind}",
                         **cluster_bootstrap(groups, lambda i, d=diff: d[i].mean())})
        rows.append({"question": "joint vs independent", "baseline": kind, "quantity": f"both-pass AUC: neural - {kind}",
                     **cluster_bootstrap(groups, lambda i, k=kind: roc_auc_score(both[i], joint["neural"][i, 3])
                                         - roc_auc_score(both[i], joint[k][i, 3]), repeats=500)})
        p = marginal[kind]
        rows.append({"question": "dependence given structure", "baseline": kind,
                     "quantity": f"residual correlation ({kind} models)",
                     **cluster_bootstrap(groups, lambda i, p=p: residual_correlation(y[i], p[i, 0], p[i, 1]))})
        rows.append({"question": "dependence given structure", "baseline": kind,
                     "quantity": f"observed minus product both-pass rate ({kind})",
                     **cluster_bootstrap(groups, lambda i, p=p: product_gap(y[i], p[i, 0], p[i, 1]))})
    return pd.DataFrame(rows)


def main(root: Path):
    development = json.loads((root / "reports/development_summary.json").read_text())
    table, x = load(root)
    design = (~table.partition.eq("candidate")).to_numpy()
    table, x, y = table[design].reset_index(drop=True), x[design], labels(table)[design]
    config, baselines = Config(**development["config"]), development["baseline_settings"]
    joint, marginal = out_of_fold(table, x, y, config, baselines)
    result = analyse(table, y, joint, marginal)
    out = root / "reports/b1"
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "joint_vs_independent.csv", index=False)
    write_json(out / "manifest.json", {"rows": int(len(table)), "scaffolds": int(table.scaffold.nunique()), "folds": FOLDS,
                                       "bootstrap_repeats": REPEATS, "partitions": sorted(table.partition.unique().tolist()),
                                       "candidate_labels_read": False})
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    frame = main(parser.parse_args().root)
    show = frame.copy()
    for col in ("estimate", "lo", "hi"):
        show[col] = show[col].round(4)
    print(show[["quantity", "estimate", "lo", "hi", "excludes_zero"]].to_string(index=False))
