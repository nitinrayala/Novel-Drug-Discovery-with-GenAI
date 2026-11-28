import numpy as np

from tcams.ceilings import run_oracle_order, simulate
from tcams.replay import ASSAYS, AssayReplay, Candidate, run_fixed_route


def _pool(n=60, seed=3):
    rng = np.random.default_rng(seed)
    ids = [f"c{i:03}" for i in range(n)]
    return ids, {c: {"dd2": bool(rng.random() < .7), "hepg2": bool(rng.random() < .5)} for c in ids}


def test_oracle_order_runs_the_failing_assay_first():
    outcomes = {"a": {"dd2": True, "hepg2": False}, "b": {"dd2": False, "hepg2": True},
                "c": {"dd2": True, "hepg2": True}}
    replay = AssayReplay(outcomes, {"dd2": 1, "hepg2": 1}, 4)
    run_oracle_order(replay, ["a", "b", "c"], outcomes, {"dd2": 1, "hepg2": 1})
    # a costs 1 (HepG2 fails), b costs 1 (Dd2 fails), c costs 2: exactly the 4-unit budget.
    assert replay.spent == 4 and replay.confirmed == {"c"} and replay.unfinished == 0


def test_ceilings_dominate_fixed_routes_at_every_budget():
    ids, outcomes = _pool()
    frame = simulate(ids, outcomes, seeds=[1, 2, 3], budgets=[10, 40, 80], cost_ratios=[(1, 1), (1, 3), (3, 1)])
    wide = frame.pivot_table(index=["cost_dd2", "cost_hepg2", "seed", "additional_budget"],
                             columns="policy", values="confirmed_hits")
    best_fixed = wide[["random_dd2_first", "random_hepg2_first"]].max(axis=1)
    assert (wide.oracle_order >= wide[["random_dd2_first", "random_hepg2_first"]].min(axis=1)).all()
    assert (wide.oracle_rank >= best_fixed).all()
    assert (wide.oracle_rank >= wide.oracle_order).all()
    total_hits = sum(all(v.values()) for v in outcomes.values())
    assert (wide.max(axis=1) <= total_hits).all()


def test_oracle_rank_matches_the_closed_form_at_equal_cost():
    ids, outcomes = _pool()
    total_hits = sum(all(v.values()) for v in outcomes.values())
    frame = simulate(ids, outcomes, seeds=[5], budgets=[20, 60, 400], cost_ratios=[(1, 1)])
    got = frame[frame.policy == "oracle_rank"].set_index("additional_budget").confirmed_hits
    # A hit costs both assays, so equal-cost hits-first spends two units per hit until none remain.
    for budget, hits in got.items():
        assert hits == min(total_hits, budget // 2)


def test_random_policies_use_the_same_ranking_as_run_fixed_route():
    ids, outcomes = _pool()
    frame = simulate(ids, outcomes, seeds=[7], budgets=[30], cost_ratios=[(1, 1)])
    shuffled = [ids[i] for i in np.random.default_rng(7).permutation(len(ids))]
    replay = AssayReplay(outcomes, {"dd2": 1, "hepg2": 1}, 30)
    run_fixed_route(replay, [Candidate(c, 0.) for c in shuffled], "dd2")
    got = frame[frame.policy == "random_dd2_first"].confirmed_hits.iloc[0]
    assert got == len(replay.confirmed)
    assert set(ASSAYS) == {"dd2", "hepg2"}
