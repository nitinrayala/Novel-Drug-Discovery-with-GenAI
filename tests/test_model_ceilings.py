import pandas as pd
import pytest

from tcams.model_ceilings import main, order_ceiling
from tcams.replay import ASSAYS


def _frames(oracle_hits, fixed):
    seeds = [1, 2, 3, 4, 5]
    oracle = pd.DataFrame([{"seed": s, "model": "neural", "additional_budget": 100,
                            "confirmed_hits": oracle_hits + s} for s in seeds])
    static = pd.DataFrame([{"seed": s, "model": "neural", "first_assay": a, "additional_budget": 100,
                            "confirmed_hits": fixed[a] + s} for s in seeds for a in ASSAYS])
    return oracle, static


def test_ceiling_is_measured_against_the_better_fixed_route():
    oracle, static = _frames(60, {"dd2": 40, "hepg2": 50})
    row = order_ceiling(oracle, static).iloc[0]
    assert row.reference == "hepg2" and row.fixed_hits == pytest.approx(53.0)
    assert row.mean_diff == pytest.approx(10.0) and row.ceiling_pct == pytest.approx(10 / 53)
    assert row.sd == pytest.approx(0.0)


def test_negative_ceiling_means_oracle_did_not_beat_the_fixed_route():
    oracle, static = _frames(45, {"dd2": 40, "hepg2": 50})
    assert order_ceiling(oracle, static).iloc[0].mean_diff == pytest.approx(-5.0)


def test_candidate_pool_is_gated_behind_the_scheduler_freeze(tmp_path):
    with pytest.raises(RuntimeError, match="freeze"):
        main(tmp_path, pool="candidate")
