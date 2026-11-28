import numpy as np
import pandas as pd
import pytest

from tcams.headroom import headroom_report, outcome_dependence, potency_enrichment, route_costs, split_report

# One compound of each joint outcome, so every branch of the oracle rule is exercised.
DD2 = np.array([1, 1, 0, 0])
HEPG2 = np.array([1, 0, 1, 0])


def test_route_costs_equal_prices():
    c = route_costs(DD2, HEPG2)
    assert c["buy_both_always"] == 8.0
    assert c["dd2_first"] == 4 + 2          # every compound pays Dd2; two survive to HepG2
    assert c["hepg2_first"] == 4 + 2
    # Confirmed pays 2; each of the three rejects pays exactly 1 under the oracle.
    assert c["oracle_order"] == 2 + 1 + 1 + 1


def test_oracle_runs_the_failing_assay_first():
    # Only HepG2 fails, so the oracle pays the HepG2 price alone.
    assert route_costs([1], [0], cost_dd2=1.0, cost_hepg2=7.0)["oracle_order"] == 7.0
    # Only Dd2 fails, so it pays the Dd2 price alone.
    assert route_costs([0], [1], cost_dd2=1.0, cost_hepg2=7.0)["oracle_order"] == 1.0
    # Both fail, so it pays the cheaper of the two.
    assert route_costs([0], [0], cost_dd2=5.0, cost_hepg2=2.0)["oracle_order"] == 2.0
    # Both pass, so there is no way to avoid running both.
    assert route_costs([1], [1], cost_dd2=5.0, cost_hepg2=2.0)["oracle_order"] == 7.0


def test_oracle_never_beaten_by_a_fixed_route():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = int(rng.integers(5, 200))
        d, h = rng.integers(0, 2, n), rng.integers(0, 2, n)
        cd, ch = float(rng.uniform(.5, 5)), float(rng.uniform(.5, 5))
        c = route_costs(d, h, cd, ch)
        assert c["oracle_order"] <= min(c["dd2_first"], c["hepg2_first"]) + 1e-9
        assert c["oracle_order"] <= c["buy_both_always"] + 1e-9


def test_order_headroom_is_zero_when_every_compound_confirms():
    # With no failures there is nothing to reorder: both assays must always run.
    report = headroom_report([1, 1, 1], [1, 1, 1])
    assert report["order_headroom"] == pytest.approx(0.0)
    assert report["ranking_headroom"] == pytest.approx(1.0)


def test_best_fixed_route_tracks_cost_asymmetry():
    d = np.array([1, 1, 1, 0])   # Dd2 rarely rejects, so running it first wastes the second assay
    h = np.array([0, 0, 0, 0])
    assert headroom_report(d, h)["best_fixed_route"] == "hepg2_first"


def test_independent_outcomes_give_unit_odds_ratio():
    # 2x2 table with identical conditional rates; the ratio must be exactly one.
    d = np.array([1] * 100 + [0] * 100)
    h = np.array([1] * 50 + [0] * 50 + [1] * 50 + [0] * 50)
    result = outcome_dependence(d, h)
    assert result["odds_ratio"] == pytest.approx(1.0)
    assert result["p_hepg2_given_dd2_pass"] == pytest.approx(result["p_hepg2_given_dd2_fail"])
    assert result["odds_ratio_ci95"][0] < 1.0 < result["odds_ratio_ci95"][1]


def test_empty_cell_is_corrected_rather_than_infinite():
    result = outcome_dependence([1, 1, 0], [1, 1, 0])
    assert result["haldane_corrected"] is True
    assert np.isfinite(result["odds_ratio"])


def test_enrichment_detects_an_anti_predictive_ranking():
    # Potency ordered so the top of the list holds the non-hits.
    potency = np.arange(100, 0, -1, dtype=float)
    confirmed = np.array([0] * 50 + [1] * 50)
    result = potency_enrichment(potency, confirmed, confirmed, fractions=(.5,))
    assert result["base_rate"] == pytest.approx(.5)
    assert result["levels"][0]["enrichment"] == pytest.approx(0.0)


def _table():
    rng = np.random.default_rng(5)
    n = 60
    return pd.DataFrame({
        "partition": ["development"] * 20 + ["replay_train"] * 20 + ["candidate"] * 20,
        "dd2_pass": rng.integers(0, 2, n), "hepg2_pass": rng.integers(0, 2, n),
        "pXC50_3D7": rng.uniform(6.3, 8, n)})


def test_design_report_never_sees_candidate_rows():
    table = _table()
    result = split_report(table)
    assert result["design"]["rows"] == 40 and result["candidate"]["rows"] == 20
    assert result["all"]["rows"] == 60
    assert "candidate" not in result["design"]["partitions"]
    # Flipping every candidate outcome must leave the design estimate untouched.
    flipped = table.copy()
    flipped.loc[flipped.partition == "candidate", ["dd2_pass", "hepg2_pass"]] ^= 1
    assert split_report(flipped)["design"] == result["design"]
    assert split_report(flipped)["candidate"] != result["candidate"]


def test_split_report_needs_both_sides():
    table = _table()
    with pytest.raises(ValueError):
        split_report(table[table.partition == "candidate"])
    with pytest.raises(ValueError):
        split_report(table[table.partition != "candidate"])


def test_rejects_malformed_outcomes():
    with pytest.raises(ValueError):
        route_costs([1, 0], [1])
    with pytest.raises(ValueError):
        route_costs([2, 0], [1, 0])
