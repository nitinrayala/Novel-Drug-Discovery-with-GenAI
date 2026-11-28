import pytest

from tcams.replay import AssayReplay, Candidate, run_fixed_route


def test_reveal_charges_only_successful_requests_and_requires_both_passes():
    replay = AssayReplay({"a": {"dd2": True, "hepg2": True}},
                        {"dd2": 1, "hepg2": 2}, total_budget=8, starting_cost=5)
    assert replay.reveal("a", "dd2") is True
    assert replay.spent == 6
    assert replay.unfinished == 1
    assert not replay.confirmed
    with pytest.raises(ValueError, match="already purchased"):
        replay.reveal("a", "dd2")
    assert replay.spent == 6
    assert replay.reveal("a", "hepg2") is True
    assert replay.confirmed == {"a"}
    assert replay.unfinished == 0
    with pytest.raises(ValueError, match="Unknown"):
        replay.reveal("unknown", "dd2")
    assert replay.spent == 8


def test_fixed_route_stops_on_failure_and_leaves_unaffordable_followup_hidden():
    replay = AssayReplay({
        "fails": {"dd2": False, "hepg2": True},
        "passes": {"dd2": True, "hepg2": True},
    }, {"dd2": 1, "hepg2": 2}, total_budget=3)
    run_fixed_route(replay, [Candidate("fails", 7.5), Candidate("passes", 7)], "dd2")
    assert replay.actions == 2
    assert replay.remaining == 1
    assert replay.unfinished == 1
    assert not replay.confirmed
    with pytest.raises(ValueError, match="exceeds"):
        replay.reveal("passes", "hepg2")
    assert replay.remaining == 1
