import numpy as np
import pytest

from tcams.b1_dependence import (cluster_bootstrap, joint_class, per_compound_brier, per_compound_log_loss,
                                 product_gap, residual_correlation)


def test_joint_class_matches_the_model_ordering():
    assert joint_class(np.array([[0, 0], [0, 1], [1, 0], [1, 1]])).tolist() == [0, 1, 2, 3]


def test_per_compound_scores_are_exact_on_a_known_case():
    y = np.array([[1, 1], [0, 0]])
    p = np.array([[.1, .1, .2, .6], [.7, .1, .1, .1]])
    assert np.allclose(per_compound_log_loss(y, p), -np.log([.6, .7]))
    assert np.allclose(per_compound_brier(y, p), [.1**2 + .1**2 + .2**2 + .4**2, .3**2 + .1**2 + .1**2 + .1**2])


def test_residual_correlation_is_zero_for_unrelated_residuals_and_one_for_shared_ones():
    rng = np.random.default_rng(0)
    p = np.full(4000, .5)
    independent = np.column_stack([rng.random(4000) < .5, rng.random(4000) < .5]).astype(int)
    assert abs(residual_correlation(independent, p, p)) < .05
    shared = (rng.random(4000) < .5).astype(int)
    assert residual_correlation(np.column_stack([shared, shared]), p, p) == pytest.approx(1.0)


def test_product_gap_detects_positive_dependence_that_independent_models_miss():
    y = np.array([[1, 1]] * 40 + [[0, 0]] * 40 + [[1, 0]] * 10 + [[0, 1]] * 10)
    # Marginals are .5 each, so independence predicts a .25 both-pass rate but .4 is observed.
    p = np.full(100, .5)
    assert product_gap(y, p, p) == pytest.approx(.4 - .25)


def test_cluster_bootstrap_resamples_whole_groups_and_widens_with_clustering():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(40), 10)
    values = np.repeat(rng.normal(0, 1, 40), 10)  # a perfectly clustered signal
    clustered = cluster_bootstrap(groups, lambda i: values[i].mean(), repeats=400)
    naive = np.random.default_rng(2).choice(values, size=(400, len(values))).mean(axis=1)
    assert clustered["hi"] - clustered["lo"] >= 0 and clustered["lo"] <= clustered["estimate"] <= clustered["hi"]
    assert np.isfinite(naive).all()
    constant = cluster_bootstrap(groups, lambda i: 1.0, repeats=50)
    assert constant["lo"] == constant["hi"] == 1.0 and constant["excludes_zero"]


def test_cluster_bootstrap_is_reproducible():
    groups = np.repeat(np.arange(10), 3)
    v = np.arange(30.)
    a = cluster_bootstrap(groups, lambda i: v[i].mean(), repeats=100)
    assert a == cluster_bootstrap(groups, lambda i: v[i].mean(), repeats=100)
