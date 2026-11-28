import numpy as np

from tcams.routes import rank, route_scores


def test_route_scores_use_expected_cost_of_the_chosen_first_assay():
    # classes: (dd2,hepg2) = 00, 01, 10, 11
    p = np.array([[.1, .1, .2, .6]])
    # pD = .8, pH = .7, pBoth = .6
    assert np.isclose(route_scores(p, "dd2")[0], .6 / (1 + .8))
    assert np.isclose(route_scores(p, "hepg2")[0], .6 / (1 + .7))
    costs = {"dd2": 1, "hepg2": 3}
    assert np.isclose(route_scores(p, "dd2", costs)[0], .6 / (1 + .8 * 3))
    assert np.isclose(route_scores(p, "hepg2", costs)[0], .6 / (3 + .7 * 1))


def test_rank_is_descending_and_breaks_ties_by_id():
    assert rank(["b", "a", "c"], np.array([.5, .5, .9])) == ["c", "a", "b"]
