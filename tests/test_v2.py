import numpy as np
import pandas as pd
from pathlib import Path

from tcams.v2 import Scaler, ensemble_names, make_folds, run_model

ROOT = Path(__file__).resolve().parents[1]


def test_folds_keep_scaffolds_together():
    g = np.array(list("aabbbccddeeffgghh") * 5)
    f = make_folds(g, 1)
    for k in np.unique(g):
        assert len(set(f[g == k])) == 1
    assert len(np.unique(f)) == 5


def test_scaler_uses_training_statistics_only():
    tr = np.random.default_rng(0).normal(5, 2, (200, 3)).astype(np.float32)
    sc = Scaler().fit(tr, np.array([2]))
    out = sc(np.full((1, 3), 1e9, dtype=np.float32))
    assert np.isclose(out[0, 2], (sc.hi[0] - sc.mu[0]) / sc.sd[0])  # clipped to the training 99.5th percentile
    assert out[0, 0] == 1e9  # non-continuous columns pass through


def test_ensemble_membership_is_prespecified():
    names = ensemble_names({"ensemble": ["nn", "rf", "gbm"]})
    assert len(names) == 3 and not any("logistic" in n for n in names)


def test_models_return_normalized_four_class_probabilities():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(120, 12)).astype(np.float32)
    y = np.column_stack([x[:, 0] > 0, x[:, 1] > 0]).astype(int)
    for fam, spec in [("rf", {"leaf": 2, "mf": "sqrt"}), ("logistic", {"C": .1}), ("gbm", {"lr": .1, "leaves": 7, "l2": 1., "mf": .5, "iters": 20})]:
        p = run_model(fam, spec, x[:90], y[:90], x[90:], "v2")
        assert p.shape == (30, 4) and np.allclose(p.sum(1), 1)


def test_pool_never_contains_candidates_or_their_scaffolds():
    path = ROOT / "data/processed/v2_table.csv"
    if not path.exists():
        return
    t = pd.read_csv(path)
    pool, cand = t[t.pool], t[t.candidate]
    assert not (pool.compound_id.isin(cand.compound_id)).any()
    assert not set(pool.scaffold) & set(cand.scaffold)
