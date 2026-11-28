import numpy as np
import pandas as pd
import pytest

from tcams.b4_calibration import expected_ece, summarize


def test_ece_is_zero_for_perfectly_calibrated_bins_and_large_for_overconfidence():
    predicted = np.repeat([.2, .8], 50)
    observed = np.concatenate([np.r_[np.ones(10), np.zeros(40)], np.r_[np.ones(40), np.zeros(10)]])
    assert expected_ece(predicted, observed, bins=2) == pytest.approx(0.0)
    assert expected_ece(np.full(100, .9), np.zeros(100), bins=5) == pytest.approx(.9)


def test_ece_needs_enough_points_for_its_bins():
    assert np.isnan(expected_ece([.5, .5], [1, 0], bins=5))


def test_summary_reports_the_gap_as_predicted_minus_observed():
    frame = pd.DataFrame({"assay": ["dd2"] * 4, "predicted": [.8, .8, .8, .8], "observed": [1, 0, 0, 0]})
    row = summarize(frame, ["assay"]).iloc[0]
    assert row.n == 4 and row.mean_predicted == pytest.approx(.8) and row.observed_rate == pytest.approx(.25)
    assert row.gap == pytest.approx(.55) and row.brier == pytest.approx(np.mean([(.2) ** 2] + [(.8) ** 2] * 3))


def test_candidate_pool_is_gated_behind_the_freeze(tmp_path):
    from tcams.b4_calibration import main
    with pytest.raises(RuntimeError, match="freeze"):
        main(tmp_path)
