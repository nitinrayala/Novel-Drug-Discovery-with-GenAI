import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tcams.contrasts import contrasts, paired_interval


def test_interval_matches_scipy_and_flags_a_clear_effect():
    d = [3., 5., 4., 6., 4.]
    result = paired_interval(d)
    lo, hi = stats.t.interval(0.95, 4, loc=np.mean(d), scale=stats.sem(d))
    assert result["lo"] == pytest.approx(lo) and result["hi"] == pytest.approx(hi)
    assert result["excludes_zero"] is True


def test_interval_straddles_zero_for_noise():
    assert paired_interval([2., -3., 1., -1., 1.])["excludes_zero"] is False
    with pytest.raises(ValueError):
        paired_interval([1.])


def _frames():
    seeds = [1, 2, 3, 4, 5]
    random_rows = [{"seed": s, "ranking": "random", "first_assay": a, "additional_budget": 100,
                    "confirmed_hits": 20 + s} for s in seeds for a in ("dd2", "hepg2")]
    model_rows = [{"seed": s, "method": m, "first_assay": a, "additional_budget": 100,
                   "confirmed_hits": 40 + s + (2 if a == "hepg2" else 0)}
                  for s in seeds for m in ("neural", "logistic", "rf") for a in ("dd2", "hepg2")]
    return pd.DataFrame(random_rows), pd.DataFrame(model_rows)


def test_contrasts_pair_within_seed_and_first_assay():
    random_routes, model_routes = _frames()
    out = contrasts(random_routes, model_routes, budgets=[100]).set_index(["contrast", "first_assay"])
    # Model hits are 20 above random hits in every seed, so the paired difference has no spread.
    row = out.loc[("neural minus random", "dd2")]
    assert row.mean_diff == pytest.approx(20.0) and row.sd == pytest.approx(0.0)
    assert out.loc[("neural: hepg2-first minus dd2-first", "both")].mean_diff == pytest.approx(2.0)
    assert out.loc[("neural minus logistic", "dd2")].mean_diff == pytest.approx(0.0)


def test_unpaired_seeds_are_rejected():
    random_routes, model_routes = _frames()
    with pytest.raises(ValueError):
        contrasts(random_routes[random_routes.seed != 3], model_routes, budgets=[100])
