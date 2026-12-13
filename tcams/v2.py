"""v2 improvement experiments (see PROTOCOL_V2.md).

Leaves every v1 module untouched. All model choices are made by scaffold-grouped
cross-validation on the non-candidate pool. Candidate labels are loaded only by
`final`, after the choices are frozen on disk.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .data import sha256, write_json
from .metrics import bootstrap_comparison, metrics, prior_predict
from .model import fit_temperature, temperature_scale

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")
FOLD_SEED_SEARCH, FOLD_SEED_REPORT = 20261201, 20261202
NN_SEEDS = [1, 2, 3]
N_FOLDS = 5
THRESH = {"potency": 6.3, "dd2": 80., "hepg2": 20.}
V2 = "reports/v2"


# ----------------------------------------------------------------- data/features
def build_features(root: Path):
    clean = pd.read_csv(root / "data/processed/cleaned_compounds.csv")
    elig = pd.read_csv(root / "data/processed/eligible_compounds.csv", keep_default_na=False)
    clean = clean[clean[["pXC50_3D7", "PCT_INHB_DD2", "PCT_INHIB_HEPG2"]].notna().all(axis=1)].reset_index(drop=True)
    binfp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    cntfp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
    names = [n for n, _ in Descriptors._descList]
    rows_b, rows_c, rows_d = [], [], []
    for s in clean.canonical_smiles:
        m = Chem.MolFromSmiles(s)
        rows_b.append(binfp.GetFingerprintAsNumPy(m).astype(np.uint8))
        rows_c.append(cntfp.GetCountFingerprintAsNumPy(m).astype(np.float32))
        d = []
        for _, f in Descriptors._descList:
            try:
                d.append(float(f(m)))
            except Exception:
                d.append(np.nan)
        rows_d.append(d)
    desc = np.array(rows_d, dtype=np.float64)
    desc[~np.isfinite(desc)] = np.nan
    keep = np.isfinite(desc).all(axis=0) & (np.nanstd(desc, axis=0) > 0)
    desc = np.clip(desc[:, keep], -1e6, 1e6).astype(np.float32)
    candidate = clean.compound_id.isin(elig[elig.partition.eq("candidate")].compound_id)
    cand_scaffolds = set(clean.loc[candidate, "scaffold"])
    table = pd.DataFrame({
        "compound_id": clean.compound_id, "scaffold": clean.scaffold, "potency": clean.pXC50_3D7,
        "dd2_pass": clean.PCT_INHB_DD2.ge(THRESH["dd2"]).astype(int),
        "hepg2_pass": clean.PCT_INHIB_HEPG2.le(THRESH["hepg2"]).astype(int),
        "eligible": clean.pXC50_3D7.ge(THRESH["potency"]),
        "candidate": candidate,
        # Pool = every non-candidate compound whose scaffold is absent from the candidate set.
        "pool": ~candidate & ~clean.scaffold.isin(cand_scaffolds),
    })
    np.savez_compressed(root / "data/processed/v2_features.npz", binfp=np.stack(rows_b), cntfp=np.stack(rows_c), desc=desc,
                        potency=clean.pXC50_3D7.to_numpy(np.float32), compound_id=clean.compound_id.to_numpy(str),
                        desc_names=np.array(names)[keep])
    table.to_csv(root / "data/processed/v2_table.csv", index=False)
    info = {"rows": len(table), "pool": int(table.pool.sum()), "pool_eligible": int((table.pool & table.eligible).sum()),
            "candidate": int(table.candidate.sum()), "descriptors_kept": int(keep.sum()),
            "excluded_for_candidate_scaffold_overlap": int((~table.candidate & ~table.pool).sum())}
    write_json(root / f"{V2}/pool_audit.json", info)
    return info


def load_v2(root: Path):
    table = pd.read_csv(root / "data/processed/v2_table.csv")
    with np.load(root / "data/processed/v2_features.npz") as z:
        if not np.array_equal(z["compound_id"], table.compound_id.astype(str)):
            raise ValueError("misaligned")
        feats = {k: z[k] for k in ["binfp", "cntfp", "desc", "potency"]}
    return table, feats


def design(feats, kind):
    pot = feats["potency"][:, None]
    if kind == "v1":      # exactly the v1 inputs: binary Morgan + potency
        return np.hstack([feats["binfp"].astype(np.float32), pot])
    if kind == "v2":      # count Morgan + RDKit descriptors + potency
        return np.hstack([np.log1p(feats["cntfp"]), feats["desc"], pot])
    raise ValueError(kind)


class Scaler:
    """Fit on training rows only. Clips to the 0.5/99.5 percentiles then z-scores continuous columns."""
    def fit(self, x, cont):
        self.cont = cont
        c = x[:, cont]
        self.lo, self.hi = np.percentile(c, .5, axis=0), np.percentile(c, 99.5, axis=0)
        c = np.clip(c, self.lo, self.hi)
        self.mu, self.sd = c.mean(0), np.maximum(c.std(0), 1e-6)
        return self

    def __call__(self, x):
        x = x.copy()
        x[:, self.cont] = (np.clip(x[:, self.cont], self.lo, self.hi) - self.mu) / self.sd
        return x.astype(np.float32)


def cont_columns(kind, d):
    return np.array([d - 1]) if kind == "v1" else np.arange(1024, d)


# ------------------------------------------------------------------------ models
def fit_nn(x, y, spec, seed, cont):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sc = Scaler().fit(x, cont)
    xt, yt = torch.from_numpy(sc(x)), torch.as_tensor(y[:, 0] * 2 + y[:, 1], dtype=torch.long)
    layers, d = [], x.shape[1]
    for _ in range(spec["layers"]):
        layers += [torch.nn.Linear(d, spec["width"]), torch.nn.ReLU(), torch.nn.Dropout(spec["dropout"])]
        d = spec["width"]
    net = torch.nn.Sequential(*layers, torch.nn.Linear(d, 4))
    opt = torch.optim.AdamW(net.parameters(), lr=spec["lr"], weight_decay=spec["wd"])
    steps = spec["epochs"] * int(np.ceil(len(x) / spec["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=spec["lr"], total_steps=steps)
    for _ in range(spec["epochs"]):
        net.train()
        order = rng.permutation(len(x))
        for s in range(0, len(x), spec["batch"]):
            idx = torch.as_tensor(order[s:s + spec["batch"]])
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(xt[idx]), yt[idx]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            opt.step(); sched.step()
    net.eval()

    def predict(xe):
        with torch.no_grad():
            return torch.softmax(net(torch.from_numpy(sc(xe))), 1).numpy()
    return predict


def joint_from_marginals(d, h):
    return np.column_stack([(1 - d) * (1 - h), (1 - d) * h, d * (1 - h), d * h])


def fit_marginals(make, x, y, xe):
    ps = []
    for k in range(2):
        m = make(k).fit(x, y[:, k])
        ps.append(m.predict_proba(xe)[:, 1])
    return joint_from_marginals(*ps)


def run_model(family, spec, x, y, xe, kind, seed=0):
    """Train on (x, y), return four-class probabilities for xe."""
    cont = cont_columns(kind, x.shape[1])
    if family == "nn":
        preds = Parallel(n_jobs=3)(delayed(lambda s: fit_nn(x, y, spec, s, cont)(xe))(s) for s in [seed * 10 + n for n in NN_SEEDS])
        return np.mean(preds, axis=0)
    if family == "rf":
        return fit_marginals(lambda k: RandomForestClassifier(n_estimators=400, min_samples_leaf=spec["leaf"], max_features=spec["mf"], n_jobs=6, random_state=seed + k), x, y, xe)
    if family == "gbm":
        return fit_marginals(lambda k: HistGradientBoostingClassifier(learning_rate=spec["lr"], max_leaf_nodes=spec["leaves"], l2_regularization=spec["l2"], max_features=spec["mf"], max_iter=spec["iters"], early_stopping=False, random_state=seed + k), x, y, xe)
    if family == "logistic":
        sc = Scaler().fit(x, cont)
        xs, xes = sc(x), sc(xe)
        return fit_marginals(lambda k: LogisticRegression(C=spec["C"], max_iter=800), xs, y, xes)
    raise ValueError(family)


# ---------------------------------------------------------------------------- CV
def make_folds(groups, seed, k=N_FOLDS):
    keys, counts = np.unique(groups, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))
    order = order[np.argsort(-counts[order], kind="stable")]
    load, assign = np.zeros(k), {}
    for i in order:
        f = int(np.argmin(load)); assign[keys[i]] = f; load[f] += counts[i]
    return np.array([assign[g] for g in groups])


def cv_oof(family, spec, kind, table, feats, seed, train_scope="pool", folds_per_run=N_FOLDS):
    """Out-of-fold probabilities on eligible pool rows. Training uses all pool rows outside the fold
    (train_scope='pool') or only the eligible ones (train_scope='eligible')."""
    pool = table[table.pool].reset_index(drop=True)
    pidx = np.flatnonzero(table.pool.to_numpy())
    x = design({k: v[pidx] for k, v in feats.items()}, kind)
    y = pool[["dd2_pass", "hepg2_pass"]].to_numpy(int)
    fold = make_folds(pool.scaffold.to_numpy(), seed)
    elig = pool.eligible.to_numpy()
    oof = np.full((len(pool), 4), np.nan)
    for f in range(folds_per_run):
        tr = fold != f
        if train_scope == "eligible":
            tr &= elig
        te = (fold == f) & elig
        oof[te] = run_model(family, spec, x[tr], y[tr], x[te], kind, seed=f)
    return oof, y, elig, fold


def score(oof, y, elig, fold=None):
    out = metrics(y[elig], oof[elig])
    out["fold_sd_joint_logloss"] = float(np.std([metrics(y[elig & (fold == f)], oof[elig & (fold == f)])["joint_log_loss"] for f in np.unique(fold)])) if fold is not None else None
    return out


# ------------------------------------------------------------ search spaces/rungs
V1_NN = {"width": 64, "layers": 1, "dropout": .5, "lr": .001, "wd": .1, "epochs": 7, "batch": 64}


def search_space(family, rng, n):
    if family == "nn":
        g = {"width": [128, 256, 512, 1024], "layers": [1, 2], "dropout": [.2, .4, .5], "lr": [3e-4, 1e-3], "wd": [.01, .1], "epochs": [8, 15, 30], "batch": [128]}
    elif family == "rf":
        g = {"leaf": [1, 2, 4], "mf": ["sqrt", .05, .15]}
    elif family == "gbm":
        g = {"lr": [.03, .06], "leaves": [7, 15, 31], "l2": [1., 10.], "mf": [.1, .3], "iters": [150, 300]}
    else:
        g = {"C": [.001, .003, .01, .03]}
    combos = [dict(zip(g, v)) for v in itertools.product(*g.values())]
    pick = rng.permutation(len(combos))[:n]
    return [combos[i] for i in pick]


def search(root: Path):
    out = root / "artifacts/v2"
    if (out / "frozen_v2.json").exists():
        raise RuntimeError("v2 already frozen")
    table, feats = load_v2(root)
    rng = np.random.default_rng(20261203)
    best, rows = {}, []
    budget = {"nn": 14, "rf": 6, "gbm": 8, "logistic": 4}
    for family, n in budget.items():
        results = []
        for spec in search_space(family, rng, n):
            t = time.perf_counter()
            oof, y, elig, fold = cv_oof(family, spec, "v2", table, feats, FOLD_SEED_SEARCH)
            m = score(oof, y, elig, fold)
            results.append((m["joint_log_loss"], spec))
            rows.append({"family": family, "spec": json.dumps(spec), "seconds": time.perf_counter() - t, **{k: m[k] for k in ["joint_log_loss", "joint_brier", "dd2_auc", "hepg2_auc", "both_auc", "both_top20_enrichment"]}})
            print(family, spec, f"ll={m['joint_log_loss']:.4f} dd2={m['dd2_auc']:.3f} hep={m['hepg2_auc']:.3f} ({rows[-1]['seconds']:.0f}s)", flush=True)
        best[family] = min(results, key=lambda r: r[0])[1]
        pd.DataFrame(rows).to_csv(root / f"{V2}/search_results.csv", index=False)
    frozen = {"specs": best, "fold_seed_report": FOLD_SEED_REPORT, "nn_seeds": NN_SEEDS, "data_sha256": sha256(root / "data/processed/v2_table.csv"),
              "code_sha256": sha256(root / "tcams/v2.py"), "selection_rule": "lowest 5-fold scaffold-grouped CV joint log loss on eligible pool rows, per family",
              "ensemble": ["nn", "rf", "gbm"], "ensemble_weights": "equal"}
    write_json(out / "frozen_v2.json", frozen)
    print(json.dumps(best, indent=1))


RUNGS = [  # name, family, kind, train_scope, spec-key
    ("L0 v1 network, eligible-only training", "nn", "v1", "eligible", "v1"),
    ("L1 + all non-candidate compounds (more data)", "nn", "v1", "pool", "v1"),
    ("L2 + count fingerprint & descriptors", "nn", "v2", "pool", "v1"),
    ("L3 + tuned network", "nn", "v2", "pool", "nn"),
    ("L3 tuned random forest", "rf", "v2", "pool", "rf"),
    ("L3 tuned gradient boosting", "gbm", "v2", "pool", "gbm"),
    ("L3 tuned logistic", "logistic", "v2", "pool", "logistic"),
]


def ensemble_names(frozen):
    return [r[0] for r in RUNGS if r[0].startswith("L3") and r[1] in frozen["ensemble"]]


def spec_for(frozen, key):
    return V1_NN if key == "v1" else frozen["specs"][key]


def cv_ladder(root: Path):
    frozen = json.loads((root / "artifacts/v2/frozen_v2.json").read_text())
    table, feats = load_v2(root)
    rows, oofs = [], {}
    for rep, seed in enumerate([FOLD_SEED_REPORT, FOLD_SEED_REPORT + 1]):
        for name, family, kind, scope, key in RUNGS:
            oof, y, elig, fold = cv_oof(family, spec_for(frozen, key), kind, table, feats, seed, scope)
            oofs[(name, rep)] = oof
            m = score(oof, y, elig, fold)
            rows.append({"rung": name, "repeat": rep, **m})
            print(rep, name, f"ll={m['joint_log_loss']:.4f} dd2={m['dd2_auc']:.3f} hep={m['hepg2_auc']:.3f}", flush=True)
        ens = np.mean([oofs[(n, rep)] for n in ensemble_names(frozen)], axis=0)
        m = score(ens, y, elig, fold)
        rows.append({"rung": "L4 ensemble (NN + RF + GBM)", "repeat": rep, **m})
        oofs[("L4", rep)] = ens
        print(rep, "ensemble", f"ll={m['joint_log_loss']:.4f} dd2={m['dd2_auc']:.3f} hep={m['hepg2_auc']:.3f}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(root / f"{V2}/cv_ladder.csv", index=False)
    # Temperature for the ensemble comes from out-of-fold CV predictions only.
    ens_all = np.concatenate([oofs[("L4", r)][elig] for r in range(2)])
    y_all = np.concatenate([2 * y[elig, 0] + y[elig, 1]] * 2)
    temp = fit_temperature(ens_all, y_all)
    frozen["ensemble_temperature_from_cv"] = temp
    frozen["cv_ladder_sha256"] = sha256(root / f"{V2}/cv_ladder.csv")
    write_json(root / "artifacts/v2/frozen_v2.json", frozen)
    print("ensemble temperature", temp)


# ------------------------------------------------------------------------- final
def final(root: Path):
    path = root / "artifacts/v2/frozen_v2.json"
    frozen = json.loads(path.read_text())
    if "ensemble_temperature_from_cv" not in frozen:
        raise RuntimeError("Run the CV ladder before the final evaluation")
    if frozen["code_sha256"] != sha256(root / "tcams/v2.py") or frozen["data_sha256"] != sha256(root / "data/processed/v2_table.csv"):
        raise RuntimeError("v2 code or data changed after freezing")
    table, feats = load_v2(root)          # candidate labels are used from here on only
    pool = np.flatnonzero(table.pool.to_numpy()); test = np.flatnonzero(table.candidate.to_numpy())
    y_all = table[["dd2_pass", "hepg2_pass"]].to_numpy(int)
    preds, rows = {}, []
    for name, family, kind, scope, key in RUNGS:
        tr = pool[table.eligible.to_numpy()[pool]] if scope == "eligible" else pool
        x_all = design(feats, kind)
        t = time.perf_counter()
        preds[name] = run_model(family, spec_for(frozen, key), x_all[tr], y_all[tr], x_all[test], kind, seed=99)
        print(name, f"{time.perf_counter() - t:.0f}s", flush=True)
    preds["L4 ensemble (NN + RF + GBM)"] = np.mean([preds[n] for n in ensemble_names(frozen)], axis=0)
    preds["L5 ensemble, CV-calibrated (final v2)"] = temperature_scale(preds["L4 ensemble (NN + RF + GBM)"], frozen["ensemble_temperature_from_cv"])
    v1 = pd.read_csv(root / "reports/heldout_predictions.csv")
    ids = table.compound_id.to_numpy()[test]
    v1 = v1.set_index("compound_id").loc[ids]
    if not np.array_equal(v1[["dd2_pass", "hepg2_pass"]].to_numpy(), y_all[test]):
        raise RuntimeError("v1 and v2 candidate labels disagree")
    preds["v1 final model (reported earlier)"] = v1[[f"neural_p{i}" for i in range(4)]].to_numpy()
    preds["v1 random forest (reported earlier)"] = v1[[f"rf_p{i}" for i in range(4)]].to_numpy()
    preds["Training class frequencies"] = prior_predict(y_all[pool], len(test))
    y = y_all[test]
    for n, p in preds.items():
        rows.append({"model": n, **metrics(y, p)})
    pd.DataFrame(rows).to_csv(root / f"{V2}/final_metrics.csv", index=False)
    groups = table.scaffold.to_numpy()[test]
    boot = {}
    base = preds["v1 final model (reported earlier)"]
    for n in preds:
        if n.startswith("L") or n.startswith("v1 random"):
            boot[n] = bootstrap_comparison(y, preds[n], base, groups)
    write_json(root / f"{V2}/paired_bootstrap_vs_v1.json", boot)
    np.savez_compressed(root / f"{V2}/candidate_predictions.npz", compound_id=ids, y=y, groups=groups, **{f"p{i}": p for i, p in enumerate(preds.values())}, names=np.array(list(preds)))
    print(pd.DataFrame(rows)[["model", "dd2_auc", "hepg2_auc", "both_auc", "joint_brier", "both_top20_precision", "both_top20_enrichment"]].to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["features", "search", "ladder", "final"])
    ap.add_argument("--root", type=Path, default=Path("."))
    a = ap.parse_args()
    (Path(a.root) / V2).mkdir(parents=True, exist_ok=True)
    {"features": build_features, "search": search, "ladder": cv_ladder, "final": final}[a.stage](a.root)
