"""Tests for reglab.py. Run with: python -m pytest -v"""
import numpy as np
import pytest
from sklearn.linear_model import ElasticNet, Lasso, Ridge

from reglab import (
    elastic_net_fit, lasso_fit, penalty_l1, penalty_l2, predict, ridge_fit,
    soft_threshold, standardize_fit,
)


def make_data(seed=0, n=200, p=6):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    true_w = np.array([5.0, -3.0, 0.0, 0.0, 2.0, 0.0])[:p]
    y = x @ true_w + 10 + rng.normal(0, 1, n)
    return x, y


def test_penalties_book_example():
    # Chapter 43, question 2: w = [2, -3]
    w = np.array([2.0, -3.0])
    assert penalty_l2(w) == 13.0     # 4 + 9
    assert penalty_l1(w) == 5.0      # 2 + 3


def test_soft_threshold():
    # Move toward zero by t; anything closer to zero than t becomes exactly 0.
    v = np.array([5.0, -5.0, 0.3, -0.3])
    assert soft_threshold(v, 1.0).tolist() == [4.0, -4.0, 0.0, 0.0]


def test_ridge_zero_lambda_is_plain_least_squares():
    x, y = make_data()
    w = ridge_fit(x, y, lam=0.0)
    plain, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)
    assert w == pytest.approx(plain)


def test_ridge_matches_scikit_learn():
    x, y = make_data(1)
    w = ridge_fit(x, y, lam=50.0)
    sk = Ridge(alpha=50.0).fit(x, y)
    assert w[0] == pytest.approx(sk.intercept_)
    assert w[1:] == pytest.approx(sk.coef_)


def test_bigger_lambda_gives_smaller_weights():
    x, y = make_data(2)
    sizes = [penalty_l2(ridge_fit(x, y, lam)[1:]) for lam in (0, 10, 100, 1000)]
    assert sizes == sorted(sizes, reverse=True)


def test_lasso_matches_scikit_learn_and_makes_zeros():
    x, y = make_data(3)
    w = lasso_fit(x, y, alpha=0.5, steps=5000)
    sk = Lasso(alpha=0.5).fit(x, y)
    assert w[1:] == pytest.approx(sk.coef_, abs=1e-3)
    assert w[0] == pytest.approx(sk.intercept_, abs=1e-3)
    assert np.sum(w[1:] == 0) >= 2          # the useless columns are switched off exactly


def test_elastic_net_matches_scikit_learn():
    x, y = make_data(4)
    w = elastic_net_fit(x, y, alpha=0.5, l1_ratio=0.5, steps=5000)
    sk = ElasticNet(alpha=0.5, l1_ratio=0.5).fit(x, y)
    assert w[1:] == pytest.approx(sk.coef_, abs=1e-3)


def test_standardize_and_predict():
    x = np.array([[0.0], [10.0]])
    mean, std = standardize_fit(x)
    assert (mean[0], std[0]) == (5.0, 5.0)
    assert predict(np.array([[2.0, 3.0]]), np.array([1.0, 10.0, 100.0]))[0] == pytest.approx(321.0)


def test_ridge_fit_many_gives_the_same_answers():
    from reglab import ridge_fit_many
    x, y = make_data(5)
    lams = [0.1, 10, 1000]
    for lam, w in zip(lams, ridge_fit_many(x, y, lams)):
        assert w == pytest.approx(ridge_fit(x, y, lam), rel=1e-6, abs=1e-6)
