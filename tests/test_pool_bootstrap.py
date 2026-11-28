import numpy as np
import pandas as pd
import pytest

from tcams.pool_bootstrap import confirm_times, confirmed_by, contrast_rows


def _log():
    return pd.DataFrame([
        {"compound_id": "a", "assay": "dd2", "passed": True, "cum_cost": 1},
        {"compound_id": "b", "assay": "dd2", "passed": True, "cum_cost": 2},
        {"compound_id": "c", "assay": "dd2", "passed": False, "cum_cost": 3},
        {"compound_id": "a", "assay": "hepg2", "passed": True, "cum_cost": 4},
        {"compound_id": "b", "assay": "hepg2", "passed": False, "cum_cost": 5},
        {"compound_id": "d", "assay": "dd2", "passed": True, "cum_cost": 6},
    ])


def test_only_compounds_with_two_passes_are_confirmed_and_at_the_later_cost():
    assert confirm_times(_log()) == {"a": 4}


def test_confirmed_by_respects_the_budget():
    times = {"a": 4, "z": 9}
    assert confirmed_by(times, ["a", "b", "z"], 3).tolist() == [0., 0., 0.]
    assert confirmed_by(times, ["a", "b", "z"], 4).tolist() == [1., 0., 0.]
    assert confirmed_by(times, ["a", "b", "z"], 9).tolist() == [1., 0., 1.]


def test_pool_interval_is_wide_when_one_scaffold_carries_the_difference():
    ids = [f"c{i}" for i in range(40)]
    scaffolds = np.repeat([f"s{i}" for i in range(10)], 4)
    one_scaffold = np.zeros((5, 40))
    one_scaffold[:, :4] = 1.0  # every seed's whole gain sits in a single scaffold
    spread = np.zeros((5, 40))
    spread[:, ::4] = 1.0       # the same total gain spread over all ten scaffolds
    narrow = contrast_rows({100: spread}, ids, scaffolds, "x", [100], repeats=400)[0]
    wide = contrast_rows({100: one_scaffold}, ids, scaffolds, "x", [100], repeats=400)[0]
    assert wide["mean_hit_difference"] == pytest.approx(4.0) and narrow["mean_hit_difference"] == pytest.approx(10.0)
    assert wide["pool_hi"] - wide["pool_lo"] > 0 and narrow["pool_lo"] <= narrow["mean_hit_difference"] <= narrow["pool_hi"]
    assert not wide["pool_excludes_zero"]  # a gain from one scaffold is not distinguishable from zero


def test_candidate_pool_is_gated_behind_the_freeze(tmp_path):
    from tcams.pool_bootstrap import main
    with pytest.raises(RuntimeError, match="freeze"):
        main(tmp_path)
