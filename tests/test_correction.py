"""
Tests for correcting after a miss (darts.correction): the closed forms against
simulation, the Student-t step against brute-force integration, and the claim the
notebook rests on -- a Kalman-corrected player is the ordinary game at a wider spread.
"""

import numpy as np
import pytest

from darts import correction as C
from darts.mdp_3turn import ThreeDartMDP
from darts.transitions import transition_arrays, transition_maps


def acf1(z):
    return (z[:, 1:] * z[:, :-1]).mean() / (z ** 2).mean()


@pytest.mark.parametrize("gain", [0.1, 0.4, 1.0])
def test_fixed_gain_closed_forms(gain):
    e, z = C.track(10.0, 1.0, "fixed", gain=gain, n=4000, T=200, burn=200)
    assert e.var() == pytest.approx(C.fixed_gain_variance(10.0, 1.0, gain), rel=0.02)
    assert acf1(z) == pytest.approx(C.fixed_gain_acf1(10.0, 1.0, gain), abs=0.005)


def test_kalman_is_the_best_fixed_gain_and_whitens_the_errors():
    P, K = C.kalman_steady(10.0, 1.0)
    g = np.linspace(0.01, 1.0, 400)
    v = C.fixed_gain_variance(10.0, 1.0, g)
    assert C.fixed_gain_variance(10.0, 1.0, K) == pytest.approx(P)
    assert v.min() >= P - 1e-12
    assert C.fixed_gain_acf1(10.0, 1.0, K) == pytest.approx(0.0, abs=1e-12)
    assert C.gain_from_acf1(10.0, 1.0, 0.0) == pytest.approx(K)
    # no drift: the correlation is minus half the gain
    assert C.fixed_gain_acf1(10.0, 0.0, 0.3) == pytest.approx(-0.15)
    e, _ = C.track(10.0, 1.0, "bayes", n=4000, T=200, burn=200)
    assert e.var() == pytest.approx(P, rel=0.02)


def test_ignoring_wild_darts_can_lose_the_pull_for_good():
    """At a large drift the plain cut-off rule locks out; believing two in a row does not."""
    kw = dict(nu=2.25, gain=C.kalman_steady(1.0, 0.5)[1], cut=3.0, n=400, T=100, burn=1500)
    lost = {r: (np.hypot(*np.moveaxis(C.track(1.0, 0.5, r, **kw)[0], -1, 0)).min(axis=1) > 5).mean()
            for r in ("ignore-wild", "one-wild")}
    assert lost["ignore-wild"] > 0.2 and lost["one-wild"] < 0.01


@pytest.mark.parametrize("miss", [0.5, 5.0, 20.0, 80.0])
def test_t_step_against_brute_force(miss):
    """Posterior mean and variance of the pull, integrated over the plane."""
    P, s, nu = 9.0, 6.0, 2.25
    x = np.linspace(-24, 24, 1201)
    bx, by = np.meshgrid(x, x)
    q = ((miss - bx) ** 2 + by ** 2) / s ** 2
    w = np.exp(-(bx ** 2 + by ** 2) / (2 * P)) * (1 + q / nu) ** (-(nu + 2) / 2)
    dens = w.sum() * (x[1] - x[0]) ** 2 / (2 * np.pi * P) / (2 * np.pi * s ** 2)
    w /= w.sum()
    mean = (w * bx).sum()
    var = 0.5 * ((w * bx ** 2).sum() - mean ** 2 + (w * by ** 2).sum())
    g, Pn, logp = C._bayes_step(miss ** 2, P, s ** 2, nu, C._LOGW)
    assert g * miss == pytest.approx(mean, rel=1e-3)
    assert Pn == pytest.approx(var, rel=1e-3)
    assert logp == pytest.approx(np.log(dens), abs=1e-3)


def test_t_step_tends_to_kalman():
    a = C._bayes_step(100.0, 9.0, 36.0, 1e5, np.linspace(-0.2, 0.2, 2001))
    b = C._bayes_step(100.0, 9.0, 36.0, np.inf, C._LOGW)
    np.testing.assert_allclose(a, b, rtol=1e-3)


def test_t_correction_redescends():
    r = np.array([2.0, 10.0, 15.0, 40.0, 100.0])
    move = r * C.bayes_gain(r, 9.0, 6.0, 2.25)
    assert move[1] > move[0] and move[4] < move[3] < move[2]


def test_custom_kernel_matches_the_built_in_one():
    from darts.dartboards import generate_dartboard
    from darts.transitions import gaussian_kernel
    board, co = generate_dartboard(128)
    S = 9.0 * np.eye(2)
    a = transition_maps(board, co, S)[0]
    b = transition_maps(board, co, None, kernel=gaussian_kernel(256, S))[0]
    np.testing.assert_allclose(a, b, atol=1e-12)
    with pytest.raises(ValueError):
        transition_maps(board, co, S, kernel=gaussian_kernel(128, S))


def test_landing_kernel_of_gaussian_pull_is_a_wider_gaussian():
    from darts.transitions import gaussian_kernel
    e = np.random.default_rng(0).normal(0, 6.0, (400000, 2))
    k = C.landing_kernel(8.0, np.inf, e, 1.0, 64)
    want = gaussian_kernel(128, 100.0 * np.eye(2))
    assert np.abs(k - want).sum() < 0.03
    assert np.unravel_index(k.argmax(), k.shape) == pytest.approx((64, 64), abs=2)


def _solve(sigma, G=181):
    a = transition_arrays(512, sigma, point_stride=6, throw_away=True)
    m = ThreeDartMDP(a["probs"], a["checkout_probs"], a["allowed_scores"], G,
                     dart_cost=0.0, turn_cost=1.0).solve()
    return m, a


def test_separation_a_corrected_player_is_the_wider_player():
    """The Kalman player's legs average the MDP's value at sqrt(sigma^2 + P)."""
    sigma, drift = 14.0, 2.0
    P, _ = C.kalman_steady(sigma, drift)
    m, a = _solve(np.sqrt(sigma ** 2 + P))
    v = C.play_sessions(m, a, sigma, drift, "bayes", sessions=20000, legs=5)
    se = v.mean(axis=1).std() / np.sqrt(len(v))
    assert abs(v.mean() + m.V1[181]) < 4 * se
    # and the oracle, playing the tight game with its own policy
    m0, a0 = _solve(sigma)
    v0 = C.play_sessions(m0, a0, sigma, drift, "oracle", sessions=20000, legs=5)
    se0 = v0.mean(axis=1).std() / np.sqrt(len(v0))
    assert abs(v0.mean() + m0.V1[181]) < 4 * se0
