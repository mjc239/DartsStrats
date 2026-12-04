"""Tests for darts.surrogate: the value surrogate of notebook 28."""
import numpy as np
import pytest

from darts.adaptive import ModelSet
from darts.surrogate import (E_MAX, LOG_S, TABLES, TAU, ValueSurrogate, design, from_throw,
                             solve_throw, tables_from_vector, to_throw, value_mask,
                             value_vector, with_values)


def test_throw_parameters_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        e = rng.uniform(0.05, E_MAX)
        a = rng.uniform(0, 2 * np.pi)
        u = np.array([rng.uniform(*LOG_S), e * np.cos(a), e * np.sin(a), rng.uniform(0.01, 0.44)])
        Sigma, nu = to_throw(u)
        assert np.allclose(from_throw(Sigma, nu), u, atol=1e-9)


def test_a_round_throw_has_no_shape_and_a_gaussian_no_nu():
    Sigma, nu = to_throw([np.log(10.0), 0.0, 0.0, 0.0])
    assert np.allclose(Sigma, 100.0 * np.eye(2)) and nu is None


def test_tall_is_tall():
    """e1 < 0 puts the long axis vertical (phi = 90 degrees), along the 20-3 line."""
    Sigma, _ = to_throw([np.log(10.0), -0.4, 0.0, 0.0])
    assert Sigma[1, 1] > Sigma[0, 0] and abs(Sigma[0, 1]) < 1e-9


def test_design_covers_the_region_and_keeps_its_gaussian_share():
    D = design(64)
    assert (D[:, 0] >= LOG_S[0]).all() and (D[:, 0] <= LOG_S[1]).all()
    assert (np.hypot(D[:, 1], D[:, 2]) <= E_MAX + 1e-12).all()
    assert (D[:, 3] >= TAU[0]).all() and (D[:, 3] <= TAU[1]).all()
    assert (D[:32, 3] == 0).mean() == 0.125 and (D[:, 3] == 0).mean() == 0.125


def test_surrogate_recovers_a_smooth_function():
    """Fit on a smooth synthetic map from inputs to 'tables'; predict held-out points."""
    rng = np.random.default_rng(1)
    basis = rng.normal(size=(3, 200))
    f = lambda U: (np.c_[np.sin(U[:, 0]), U[:, 1] * U[:, 2], np.exp(-U[:, 3])] @ basis) + 5.0
    U = design(128, seed=2)
    sur = ValueSurrogate(n_components=6, restarts=0).fit(U, f(U))
    Ut = design(16, seed=3)
    pred, sd = sur.predict(Ut, return_std=True)
    assert np.abs(pred - f(Ut)).max() < 0.05 and (sd >= 0).all()


@pytest.fixture(scope="module")
def solved():
    return solve_throw(np.array([np.log(12.0), 0.2, 0.1, 0.0]))


def test_value_vector_round_trips_the_tables(solved):
    tr, m = solved
    mask = value_mask(m)
    shapes = {t: getattr(m, t).shape for t in TABLES}
    T = tables_from_vector(value_vector(m, mask), mask, shapes)
    for t in TABLES:
        assert np.array_equal(np.isfinite(T[t]), np.isfinite(getattr(m, t)) | (t == "V1"))
        ok = np.isfinite(getattr(m, t))
        assert np.allclose(T[t][ok], -getattr(m, t)[ok])


def test_with_values_uses_the_new_tables(solved):
    tr, m = solved
    exact = ModelSet([(tr, m)])
    mask = value_mask(m)
    shapes = {t: getattr(m, t).shape for t in TABLES}
    same = with_values(exact, tables_from_vector(value_vector(m, mask), mask, shapes))
    for (u, d, s) in [(501, 1, 501), (40, 1, 40), (2, 3, 4), (32, 2, 52)]:
        assert np.allclose(same.q(u, d, s), exact.q(u, d, s), atol=1e-9)


def test_cross_validated_truncation_is_out_of_sample():
    """The cross-validated truncation variance is at least the in-sample one, on average."""
    rng = np.random.default_rng(4)
    basis = rng.normal(size=(8, 120))
    U = design(64, seed=5)
    Y = np.c_[np.sin(3 * U[:, 0]), U[:, 1], U[:, 2], U[:, 3], U[:, 0] ** 2, U[:, 1] * U[:, 3],
              np.cos(U[:, 2] * 4), U[:, 0] * U[:, 1]] @ basis
    a = ValueSurrogate(n_components=3, restarts=0).fit(U, Y)
    b = ValueSurrogate(n_components=3, restarts=0, truncation="cv").fit(U, Y)
    assert np.allclose(a.predict(U[:3]), b.predict(U[:3]))          # the means do not change
    assert b.truncation_var_.mean() > a.truncation_var_.mean()
    c = ValueSurrogate(n_components=3, restarts=0, truncation="loo").fit(U, Y)
    # leave-one-out learns each throw's components from more data than 5-fold, so it sits between
    assert a.truncation_var_.mean() < c.truncation_var_.mean() <= b.truncation_var_.mean() * 1.05
    with pytest.raises(ValueError):
        ValueSurrogate(truncation="other")
