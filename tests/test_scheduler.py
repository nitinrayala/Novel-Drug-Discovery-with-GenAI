import json

import numpy as np
import pandas as pd
import pytest

from tcams.model import Config
from tcams.replay import ASSAYS, AssayReplay
from pathlib import Path

from tcams.data import load
from tcams.experiment import labels
from tcams.scheduler import (BATCH, CORE, PRIMARY, RUNS, Context, Policy, action_scores, benchmark, build_batch,
                             criterion, fit_predict, freeze, hits_at, interleave, pick_diverse, relabel,
                             require_frozen, run, select_runs, threshold_suffix, training_set)

FULL, NO_EXPLORE = Policy("full"), Policy("full_no_explore", exploration=0.0)
COMPOUND = Policy("compound_only_10", mode="compound_only")
COSTS = {"dd2": 1, "hepg2": 1}


def make_ctx(n=120, seed=1, costs=COSTS):
    rng = np.random.default_rng(seed)

    def feats(m):
        return np.hstack([rng.integers(0, 2, (m, 2048)).astype(np.float32), rng.uniform(6.3, 8, (m, 1)).astype(np.float32)])

    ids = [f"c{i:03}" for i in range(n)]
    ctx = Context(ids, np.array([f"s{i // 2}" for i in range(n)]), feats(n), feats(40), rng.integers(0, 2, (40, 2)),
                  feats(20), rng.integers(0, 2, (20, 2)), seed, Config(width=8, dropout=0., epochs=2),
                  {"rf": 1, "logistic": 1.}, dict(costs), 120)
    outcomes = {c: {"dd2": bool(rng.random() < .7), "hepg2": bool(rng.random() < .5)} for c in ids}
    return ctx, outcomes


def fresh(ctx, outcomes, budget):
    return AssayReplay(outcomes, ctx.costs, ctx.start_cost + budget, ctx.start_cost)


# ---- scoring -------------------------------------------------------------------------------

def test_untested_compound_is_scored_by_pboth_over_the_cheaper_route():
    p = np.array([[.1, .1, .2, .6]])  # pDd2 .8, pHepG2 .7, pBoth .6
    obs, val = np.zeros((1, 2), bool), np.full((1, 2), -1)
    score, assay = action_scores("adaptive", p, obs, val, COSTS)
    assert np.isclose(score[0], .6 / 1.7) and assay[0] == 1  # HepG2 first is cheaper
    score, assay = action_scores("adaptive", p, obs, val, {"dd2": 1, "hepg2": 3})
    assert np.isclose(score[0], .6 / (1 + .8 * 3)) and assay[0] == 0  # now Dd2 first is cheaper


def test_forced_first_assay_overrides_the_cheaper_route_but_never_the_completing_assay():
    p = np.array([[.1, .1, .2, .6]] * 2)
    obs, val = np.array([[False, False], [True, False]]), np.array([[-1, -1], [1, -1]])
    score, assay = action_scores("adaptive", p, obs, val, COSTS, "dd2")  # unforced would choose HepG2
    assert assay[0] == 0 and np.isclose(score[0], .6 / 1.8)
    assert assay[1] == 1 and np.isclose(score[1], (.6 / .8) / 1)  # passed Dd2, so HepG2 completes it
    score, assay = action_scores("adaptive", p, obs, val, COSTS, "hepg2")
    assert assay[0] == 1 and np.isclose(score[0], .6 / 1.7)
    assert assay[1] == 1  # still HepG2: forcing never asks for a duplicate Dd2


def test_fixed_first_policy_always_starts_a_compound_with_that_assay():
    ctx, outcomes = make_ctx()
    for first in ASSAYS:
        log = run(Policy(f"full_{first}_first", first_assay=first), "logistic", ctx, fresh(ctx, outcomes, 160))
        starts = log.groupby("compound_id").head(1)
        assert (starts.assay == first).all() and len(starts) > 40


def test_compound_that_passed_one_assay_is_scored_by_conditional_chance_and_remaining_cost():
    p = np.array([[.1, .1, .2, .6]] * 2)
    obs = np.array([[True, False], [False, True]])
    val = np.array([[1, -1], [-1, 1]])
    score, assay = action_scores("adaptive", p, obs, val, {"dd2": 2, "hepg2": 3})
    assert np.isclose(score[0], (.6 / .8) / 3) and assay[0] == 1  # passed Dd2: needs HepG2
    assert np.isclose(score[1], (.6 / .7) / 2) and assay[1] == 0  # passed HepG2: needs Dd2


def test_failed_and_complete_compounds_are_never_eligible():
    p = np.tile([.25, .25, .25, .25], (4, 1))
    obs = np.array([[True, False], [True, False], [True, True], [False, False]])
    val = np.array([[0, -1], [1, -1], [1, 1], [-1, -1]])
    score, _ = action_scores("adaptive", p, obs, val, COSTS)
    assert np.isinf(score[0]) and score[0] < 0 and np.isinf(score[2]) and score[2] < 0
    assert np.isfinite(score[1]) and np.isfinite(score[3])


def test_compound_only_scores_untested_compounds_by_pboth():
    p = np.array([[.1, .1, .2, .6], [.4, .3, .2, .1]])
    obs, val = np.array([[False, False], [True, False]]), np.full((2, 2), -1)
    score, _ = action_scores("compound_only", p, obs, val, COSTS)
    assert np.isclose(score[0], .6) and score[1] < 0 and np.isinf(score[1])


# ---- batch construction --------------------------------------------------------------------

def test_interleave_keeps_both_orders_and_spreads_exploration_evenly():
    exploit, explore = list(range(29)), ["a", "b", "c"]
    out = interleave(exploit, explore)
    assert len(out) == 32 and sorted(map(str, out)) == sorted(map(str, exploit + explore))
    assert [v for v in out if v in explore] == explore and [v for v in out if v not in explore] == exploit
    assert [out.index(v) for v in explore] == [5, 16, 26]
    assert interleave(exploit, []) == exploit


def test_pick_diverse_uses_distinct_scaffolds_avoids_used_ones_and_fills_shortfalls():
    scaffolds = np.array(["a", "a", "b", "b", "c", "c", "d"])
    rng = np.random.default_rng(0)
    picked = pick_diverse(list(range(7)), scaffolds, {"a"}, rng, 3)
    assert len(picked) == 3 and len({scaffolds[i] for i in picked}) == 3 and "a" not in {scaffolds[i] for i in picked}
    short = pick_diverse([0, 1], np.array(["a", "a"]), set(), np.random.default_rng(0), 2)
    assert sorted(short) == [0, 1]


def test_batch_has_three_exploration_actions_and_never_repeats_a_compound():
    ctx, _ = make_ctx(n=200)
    scores = np.linspace(1, 0, 200)
    assay = np.zeros(200, dtype=int)
    batch = build_batch(FULL, scores, assay, ctx.ids, ctx.scaffolds, 1, 0)
    compounds = [i for i, _ in batch]
    assert len(batch) == BATCH and len(set(compounds)) == BATCH
    assert sum(i >= BATCH - 3 for i in compounds) == 3  # the three furthest from the top are exploration
    pure = build_batch(NO_EXPLORE, scores, assay, ctx.ids, ctx.scaffolds, 1, 0)
    assert [i for i, _ in pure] == list(range(BATCH))


def test_exploration_is_seeded_by_run_seed_and_batch_index():
    ctx, _ = make_ctx(n=200)
    scores, assay = np.linspace(1, 0, 200), np.zeros(200, dtype=int)
    same = [build_batch(FULL, scores, assay, ctx.ids, ctx.scaffolds, 5, 2) for _ in range(2)]
    assert same[0] == same[1]
    assert build_batch(FULL, scores, assay, ctx.ids, ctx.scaffolds, 5, 3) != same[0]


def test_compound_only_batch_buys_both_assays_for_sixteen_compounds():
    ctx, _ = make_ctx(n=200)
    batch = build_batch(COMPOUND, np.linspace(1, 0, 200), np.ones(200, dtype=int), ctx.ids, ctx.scaffolds, 1, 0)
    assert len(batch) == 32 and len({i for i, _ in batch}) == 16
    for k in range(0, 32, 2):
        assert batch[k][0] == batch[k + 1][0] and {batch[k][1], batch[k + 1][1]} == {0, 1}


# ---- learning data -------------------------------------------------------------------------

def test_partial_learning_keeps_one_result_rows_and_complete_only_drops_them():
    ctx, _ = make_ctx()
    obs = np.zeros((len(ctx.ids), 2), bool)
    val = np.full((len(ctx.ids), 2), -1)
    obs[0], val[0] = [True, True], [1, 0]
    obs[1], val[1] = [True, False], [1, -1]
    x, y, seen = training_set(FULL, ctx, obs, val)
    assert len(x) == 40 + 2 and seen[:40].all() and seen[40].all() and seen[41].tolist() == [True, False]
    assert y[41].tolist() == [1, -1]  # hidden entry is a sentinel, never a label
    x2, y2, seen2 = training_set(Policy("c", learn="complete_only"), ctx, obs, val)
    assert len(x2) == 41 and seen2.all()


# ---- full trajectories ---------------------------------------------------------------------

@pytest.mark.parametrize("policy", [FULL, NO_EXPLORE, COMPOUND])
def test_trajectory_respects_the_rules(policy):
    ctx, outcomes = make_ctx()
    replay = fresh(ctx, outcomes, 150)
    log = run(policy, "logistic", ctx, replay)
    assert log.cum_cost.max() <= 150 and replay.remaining >= 0 and replay.spent - ctx.start_cost == log.cum_cost.max()
    assert not log.duplicated(["compound_id", "assay"]).any()
    # After a failed result a compound is never tested again.
    for cid, group in log.groupby("compound_id"):
        failures = np.flatnonzero(~group.passed.to_numpy())
        if len(failures) and policy.mode == "adaptive":
            assert failures[0] == len(group) - 1
    if policy.mode == "adaptive":  # a second assay only ever follows in a later batch
        for cid, group in log.groupby("compound_id"):
            assert group.batch.is_unique
    else:
        assert (log.groupby("compound_id").size() == 2).all()  # both assays, always, in compound-only mode


def test_bounded_run_equals_the_prefix_of_a_longer_run():
    ctx, outcomes = make_ctx()
    long_log = run(FULL, "logistic", ctx, fresh(ctx, outcomes, 200))
    short_log = run(FULL, "logistic", ctx, fresh(ctx, outcomes, 70))
    cols = ["batch", "compound_id", "assay", "passed", "cum_cost", "confirmed"]
    assert short_log[cols].equals(long_log[cols].iloc[:len(short_log)].reset_index(drop=True))
    assert hits_at(long_log, [70])[70][0] == short_log.confirmed.max()


def test_retraining_happens_once_per_batch_unless_switched_off(monkeypatch):
    import tcams.scheduler as scheduler
    calls = []
    real = scheduler.fit_predict
    monkeypatch.setattr(scheduler, "fit_predict", lambda *a, **k: calls.append(1) or real(*a, **k))
    ctx, outcomes = make_ctx()
    log = run(FULL, "logistic", ctx, fresh(ctx, outcomes, 3 * BATCH))
    assert len(calls) == log.batch.nunique() == 3
    calls.clear()
    frozen_model = Policy("full_no_retrain", retrain=False)
    log = run(frozen_model, "logistic", ctx, fresh(ctx, outcomes, 3 * BATCH))
    assert len(calls) == 1 and log.batch.nunique() == 3


def test_runs_are_deterministic():
    ctx, outcomes = make_ctx()
    a = run(FULL, "logistic", ctx, fresh(ctx, outcomes, 100))
    b = run(FULL, "logistic", ctx, fresh(ctx, outcomes, 100))
    assert a.equals(b)


def test_neural_path_runs_end_to_end():
    ctx, outcomes = make_ctx(n=60)
    log = run(FULL, "neural", ctx, fresh(ctx, outcomes, 40))
    assert len(log) == 40 and not log.duplicated(["compound_id", "assay"]).any()


def test_hidden_outcomes_cannot_influence_choices_before_they_are_revealed():
    ctx, outcomes = make_ctx()
    first = run(FULL, "logistic", ctx, fresh(ctx, outcomes, 2 * BATCH))
    revealed = set(first[first.batch == 0].compound_id)
    rng = np.random.default_rng(99)
    altered = {c: (row if c in revealed else {"dd2": bool(rng.random() < .5), "hepg2": bool(rng.random() < .5)})
               for c, row in outcomes.items()}
    second = run(FULL, "logistic", ctx, fresh(ctx, altered, 2 * BATCH))
    keys = ["batch", "compound_id", "assay"]
    # Batch 1 is chosen after batch 0 only, so changing never-revealed outcomes cannot change either batch.
    assert first[first.batch <= 1][keys].equals(second[second.batch <= 1][keys])


def test_unequal_costs_still_respect_the_budget():
    ctx, outcomes = make_ctx(costs={"dd2": 1, "hepg2": 3})
    replay = fresh(ctx, outcomes, 90)
    log = run(FULL, "logistic", ctx, replay)
    assert log.cum_cost.max() <= 90 and replay.remaining >= 0


@pytest.mark.parametrize("budget", [37, 50, 61, 83, 101])
def test_prefix_property_holds_with_unequal_costs(budget):
    # With a 1:3 cost ratio an unaffordable HepG2 assay can sit in front of affordable Dd2
    # ones. Stopping there, rather than skipping it, is what makes a run with budget B the
    # prefix of a longer run; equal costs cannot tell the two behaviours apart.
    ctx, outcomes = make_ctx(costs={"dd2": 1, "hepg2": 3})
    long_log = run(FULL, "logistic", ctx, fresh(ctx, outcomes, 220))
    short_log = run(FULL, "logistic", ctx, fresh(ctx, outcomes, budget))
    cols = ["batch", "compound_id", "assay", "passed", "cum_cost", "confirmed"]
    assert short_log[cols].equals(long_log[cols].iloc[:len(short_log)].reset_index(drop=True))
    assert long_log.cum_cost.iloc[len(short_log)] > budget if len(short_log) < len(long_log) else True


# ---- success criterion and freezing --------------------------------------------------------

def _frames(diff, seeds_positive):
    seeds = [1, 2, 3, 4, 5]
    static = pd.DataFrame([{"seed": s, "model": "neural", "first_assay": a, "additional_budget": 100,
                            "confirmed_hits": 50 + (5 if a == "hepg2" else 0)} for s in seeds for a in ASSAYS])
    hits = pd.DataFrame([{"seed": s, "policy": "full", "model": "neural", "additional_budget": 100,
                          "confirmed_hits": 55 + (diff if i < seeds_positive else -diff)}
                         for i, s in enumerate(seeds)])
    return hits, static


def test_criterion_compares_with_the_better_fixed_route_and_needs_four_of_five_seeds():
    hits, static = _frames(3, 5)
    detail, _ = criterion(hits, static, budgets=[100], min_budgets=1)
    row = detail.iloc[0]
    assert row.reference == "hepg2" and row.mean_diff == pytest.approx(3.0) and row.counts
    detail, _ = criterion(*_frames(3, 3), budgets=[100], min_budgets=1)
    assert not detail.iloc[0].counts  # positive mean (3 vs 2 seeds) but only three seeds ahead
    detail, verdict = criterion(*_frames(3, 5), budgets=[100], min_budgets=2)
    assert not verdict.iloc[0].meets_criterion


def _project(tmp_path):
    for name, text in {"tcams/scheduler.py": "code\n", "SCHEDULER_PROTOCOL.md": "protocol\n",
                       "reports/development_summary.json": "{}\n"}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    return tmp_path


def test_candidate_pool_is_gated_on_an_unchanged_freeze(tmp_path):
    root = _project(tmp_path)
    with pytest.raises(RuntimeError, match="freeze"):
        benchmark(root, pool="candidate")
    freeze(root)
    require_frozen(root)
    with pytest.raises(RuntimeError, match="already frozen"):
        freeze(root)
    (root / "SCHEDULER_PROTOCOL.md").write_text("protocol, quietly edited\n")
    with pytest.raises(RuntimeError, match="changed"):
        require_frozen(root)
    with pytest.raises(RuntimeError, match="changed"):
        benchmark(root, pool="candidate")


def test_freeze_survives_a_change_of_line_endings(tmp_path):
    root = _project(tmp_path)
    freeze(root)
    (root / "SCHEDULER_PROTOCOL.md").write_bytes(b"protocol\r\n")
    require_frozen(root)
    assert "scheduler_sha256" in json.loads((root / "reports/scheduler_frozen.json").read_text())


# ---- comparator 7 and threshold sensitivity (Amendment 2) ---------------------------------

UCB = Policy("uncertainty_ucb", mode="compound_only", exploration=0.0, kappa=1.0)


def test_uncertainty_bonus_lifts_uncertain_compounds_in_compound_only_scoring():
    p = np.array([[.4, .2, .1, .3], [.4, .2, .1, .3]])
    obs, val = np.zeros((2, 2), bool), np.full((2, 2), -1)
    plain, _ = action_scores("compound_only", p, obs, val, COSTS)
    boosted, _ = action_scores("compound_only", p, obs, val, COSTS, bonus=np.array([0., .2]))
    assert plain[0] == plain[1] and np.isclose(boosted[1] - boosted[0], .2)
    tested = np.array([[True, True], [False, False]])
    scores, _ = action_scores("compound_only", p, tested, np.array([[1, 1], [-1, -1]]), COSTS, bonus=np.array([9., 9.]))
    assert np.isinf(scores[0]) and scores[0] < 0  # a bonus never revives a tested compound


def test_spread_is_nonnegative_and_only_offered_for_the_ensemble():
    ctx, _ = make_ctx(n=40)
    obs, val = np.zeros((40, 2), bool), np.full((40, 2), -1)
    probs, spread = fit_predict(FULL, "neural", ctx, obs, val, with_spread=True)
    assert probs.shape == (40, 4) and spread.shape == (40,) and (spread >= 0).all() and spread.max() > 0
    with pytest.raises(ValueError, match="ensemble"):
        fit_predict(FULL, "logistic", ctx, obs, val, with_spread=True)


def test_uncertainty_policy_buys_both_assays_and_is_neural_only():
    ctx, outcomes = make_ctx(n=80)
    log = run(UCB, "neural", ctx, fresh(ctx, outcomes, 96))
    assert (log.groupby("compound_id").size() == 2).all() and log.batch.nunique() == 3
    with pytest.raises(ValueError, match="ensemble"):
        run(UCB, "logistic", ctx, fresh(ctx, outcomes, 40))


def test_core_policies_are_a_subset_of_all_runs_and_selection_is_validated():
    assert CORE <= {(p.name, m) for p, m in RUNS}
    assert {(p.name, m) for p, m in select_runs("core")} == CORE
    assert len(select_runs("all")) == len(RUNS)
    with pytest.raises(ValueError):
        select_runs("nonsense")


def _table():
    return pd.DataFrame({"PCT_INHB_DD2": [95., 85., 75., 65.], "PCT_INHIB_HEPG2": [5., 15., 25., 35.],
                         "pXC50_3D7": [7.0, 6.7, 6.4, 6.3]})


def test_relabel_applies_each_cutoff_independently_and_primary_is_the_default():
    y, keep = relabel(_table())
    assert y.tolist() == [[1, 1], [1, 1], [0, 0], [0, 0]] and keep.all()
    assert relabel(_table(), {"dd2": 70.})[0][:, 0].tolist() == [1, 1, 1, 0]
    assert relabel(_table(), {"dd2": 90.})[0][:, 0].tolist() == [1, 0, 0, 0]
    assert relabel(_table(), {"hepg2": 10.})[0][:, 1].tolist() == [1, 0, 0, 0]
    assert relabel(_table(), {"hepg2": 30.})[0][:, 1].tolist() == [1, 1, 1, 0]
    assert relabel(_table(), {"potency": 6.6})[1].tolist() == [True, True, False, False]
    assert relabel(_table(), {"dd2": 70.})[0][:, 1].tolist() == relabel(_table())[0][:, 1].tolist()  # others untouched


def test_potency_cutoffs_below_the_eligibility_cut_are_refused():
    with pytest.raises(ValueError, match="out of scope"):
        relabel(_table(), {"potency": 6.0})


def test_threshold_suffix_names_only_what_changed():
    assert threshold_suffix(None) == "" and threshold_suffix({"dd2": 80.}) == ""
    assert threshold_suffix({"dd2": 70.}) == "_dd270" and threshold_suffix({"potency": 6.6}) == "_potency6.6"


@pytest.mark.skipif(not Path("data/processed/features.npz").exists(), reason="Run data preparation first")
def test_primary_thresholds_reproduce_the_frozen_labels_on_the_real_table():
    table, _ = load(Path("."))
    y, keep = relabel(table)
    assert (y == labels(table)).all() and keep.all()
