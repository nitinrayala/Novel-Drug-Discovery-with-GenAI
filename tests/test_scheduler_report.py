import numpy as np
import pandas as pd
import pytest

from tcams.scheduler_report import better_fixed, decomposition, early_late, seen_scaffold_share, unfinished_backlog

SEEDS = [1, 2, 3, 4, 5]


def _hits(values):
    return pd.DataFrame([{"seed": s, "policy": p, "model": "neural", "additional_budget": 100, "confirmed_hits": v + s}
                         for p, v in values.items() for s in SEEDS])


def _static(dd2, hepg2):
    return pd.DataFrame([{"seed": s, "model": "neural", "first_assay": a, "additional_budget": 100,
                          "confirmed_hits": v + s} for s in SEEDS for a, v in (("dd2", dd2), ("hepg2", hepg2))])


def test_better_fixed_route_is_chosen_by_mean_hits():
    ref = better_fixed(_static(40, 50), "neural", 100)
    assert ref.to_dict() == {s: 50 + s for s in SEEDS}


def test_decomposition_splits_the_total_gain_into_selection_and_retraining():
    hits = _hits({"full": 70, "full_no_retrain": 58, "full_no_explore": 68})
    table = decomposition(hits, _static(40, 50), budgets=[100]).set_index("effect")
    total = table.loc["total: full - better fixed route"].mean_diff
    retrain = table.loc["retraining: full - full_no_retrain"].mean_diff
    selection = table.loc["test selection: full_no_retrain - better fixed"].mean_diff
    assert (total, retrain, selection) == (20.0, 12.0, 8.0)
    assert total == pytest.approx(retrain + selection)  # the two effects account for the whole gain
    assert table.loc["exploration: full - full_no_explore"].mean_diff == pytest.approx(2.0)


def test_effects_without_both_policies_are_skipped():
    table = decomposition(_hits({"full": 70}), _static(40, 50), budgets=[100])
    assert list(table.effect) == ["total: full - better fixed route"]


def test_unfinished_backlog_counts_only_compounds_that_passed_once_and_are_waiting():
    log = pd.DataFrame([
        {"batch": 0, "compound_id": "a", "assay": "dd2", "passed": True, "cum_cost": 1, "confirmed": 0},
        {"batch": 0, "compound_id": "b", "assay": "dd2", "passed": True, "cum_cost": 2, "confirmed": 0},
        {"batch": 0, "compound_id": "c", "assay": "dd2", "passed": False, "cum_cost": 3, "confirmed": 0},
        {"batch": 1, "compound_id": "b", "assay": "hepg2", "passed": True, "cum_cost": 4, "confirmed": 1},
    ]).assign(seed=1, policy="full", model="neural")
    out = unfinished_backlog(log, budgets=[3, 4]).set_index("additional_budget").unfinished
    assert out.to_dict() == {3: 2, 4: 1}  # a and b waiting, then only a once b is completed; failed c never counts


def test_seen_scaffold_share():
    assert seen_scaffold_share(["a", "b", "c", "a"], {"a", "b"}) == pytest.approx(.75)
    assert np.isnan(seen_scaffold_share([], {"a"}))


def test_early_late_counts_hits_and_updates_seen_scaffolds_only_after_each_batch():
    log = pd.DataFrame([
        {"batch": 0, "compound_id": "x", "assay": "dd2", "passed": True, "cum_cost": 1, "confirmed": 0},
        {"batch": 0, "compound_id": "y", "assay": "dd2", "passed": True, "cum_cost": 2, "confirmed": 0},
        {"batch": 1, "compound_id": "x", "assay": "hepg2", "passed": True, "cum_cost": 3, "confirmed": 1},
        {"batch": 1, "compound_id": "z", "assay": "dd2", "passed": False, "cum_cost": 4, "confirmed": 1},
    ]).assign(seed=1, policy="full", model="neural")
    scaffold = {"x": "sx", "y": "sy", "z": "sz"}
    out = early_late(log, scaffold, {1: ["sy"]}).iloc[0]
    assert out.assays == 4 and out.hits_gained == 1 and out.hits_per_assay == pytest.approx(.25)
    # Batch 0: sx unseen, sy seen -> .5. Batch 1: sx and sy seen by then, sz unseen -> .5. Mean .5.
    assert out.seen_scaffold_share == pytest.approx(.5)
    split = early_late(log.assign(batch=log.batch * 10), scaffold, {1: ["sy"]}).set_index("bucket")
    assert split.loc["early (batches 0-4)"].hits_gained == 0 and split.loc["middle (5-14)"].hits_gained == 1
