"""Tests for darts.continuous: the continuous belief of notebook 29."""
import numpy as np
import pytest

from darts.continuous import (E_MAX, LOG_S, OutcomeModel, ParticleBelief, PixelLikelihood,
                              Stack, TAU_MIN, clip_theta, sigma_points, throw_matrices,
                              truth_model)
from darts.surrogate import TABLES, from_throw, to_throw
from darts.throw_shape import rotated_sigma
from darts.transitions import transition_maps


@pytest.fixture(scope="module")
def om():
    return OutcomeModel()


THROWS = [(rotated_sigma(14, 8, 30), None), (rotated_sigma(9, 6, -50), 3.0), (np.eye(2) * 25.0, 2.3)]


@pytest.mark.parametrize("Sigma,nu", THROWS)
@pytest.mark.parametrize("pull", [(0, 0), (3, -2), (-5, 7)])
def test_outcome_tables_match_the_reference_maps(om, Sigma, nu, pull):
    P, CP = om.tables(Sigma, nu, pull)
    pm, cm, S = transition_maps(om.board, om.checkouts, Sigma / om.mm_per_pixel ** 2, nu)
    pts = om.points + np.array(pull)
    assert np.array_equal(S, om.S)
    assert np.abs(P - pm[:, pts[:, 0], pts[:, 1]].T).max() < 1e-12
    assert np.abs(CP - cm[:, pts[:, 0], pts[:, 1]].T).max() < 1e-12


def test_single_precision_tables_are_close(om):
    fast = OutcomeModel(single=True)
    for Sigma, nu in THROWS:
        assert np.abs(fast.tables(Sigma, nu, (2, 1))[0] - om.tables(Sigma, nu, (2, 1))[0]).max() < 1e-5


def test_throw_matrices_invert_the_throw():
    th = np.array([[np.log(12.0), 0.3, -0.2, 0.0, 0, 0], [np.log(7.0), -0.1, 0.45, 0.3, 1, 2]])
    P, lognorm, nu = throw_matrices(th, 1.0)
    for i in range(2):
        Sigma, nu_i = to_throw(th[i, :4])
        inv = np.linalg.inv(Sigma)
        assert np.allclose([inv[0, 0], inv[0, 1], inv[1, 1]], P[:, i])
        assert np.isclose(lognorm[i], np.log(2 * np.pi * np.sqrt(np.linalg.det(Sigma))))
        assert (nu_i is None and np.isinf(nu[i])) or np.isclose(nu_i, nu[i])


def test_pixel_likelihood_matches_the_tables_on_the_board(om):
    """Aims on the board: the tables' edge artefacts (kernel window, Gaussian wrap) do not reach."""
    lik = PixelLikelihood(om)
    rng = np.random.default_rng(0)
    on_board = np.flatnonzero(np.hypot(*(om.points - om.n // 2).T) < 150)
    for th in [np.array([np.log(9.0), 0.3, -0.2, 0.0, 3, -2]), np.array([np.log(14.0), -0.4, 0.1, 0.35, -5, 7])]:
        P, CP = om.tables(*to_throw(th[:4]), pull_px=th[4:].astype(int))
        for a in rng.choice(on_board, 5, replace=False):
            for j in range(len(om.S)):
                for dbl in (False, True):
                    if (j, dbl) not in lik.cats and not (om.S[j] == 0 and not dbl):
                        continue
                    ref = CP[a, j] if dbl else P[a, j] - CP[a, j]
                    assert abs(lik(a, j, dbl, th[None])[0] - ref) < 1e-4


def test_clip_keeps_particles_in_the_surrogate_region():
    th = np.array([[np.log(80.0), 2.0, 2.0, 0.9, 40, -40], [np.log(1.0), 0.0, 0.0, 0.001, 0, 0],
                   [np.log(10.0), 0.1, 0.1, 0.0, 0, 0]])
    c = clip_theta(th)
    assert c[0, 0] == LOG_S[1] and c[1, 0] == LOG_S[0]
    assert np.hypot(c[0, 1], c[0, 2]) <= E_MAX + 1e-12
    assert c[1, 3] == TAU_MIN and c[2, 3] == 0.0       # a Gaussian stays Gaussian
    assert np.abs(c[:, 4:]).max() <= 12.0


def test_belief_learns_and_keeps_its_families():
    rng = np.random.default_rng(3)
    b = ParticleBelief(16.0, rng, n=256, mm_per_pixel=0.88)
    gauss0 = (b.theta[:, 3] == 0).sum()
    assert gauss0 == 128
    # a likelihood that prefers small Gaussian throws
    for _ in range(12):
        b.update(np.exp(-4 * (b.theta[:, 0] - np.log(9.0)) ** 2 - 20 * b.theta[:, 3]))
    assert b.resamples > 0
    assert ((b.theta[:, 3] == 0) | (b.theta[:, 3] >= TAU_MIN)).all()
    s = b.summary()
    assert 7.0 < s["size_mm"] < 12.0 and s["heavy_prob"] < 0.5


def test_sigma_points_reproduce_the_moments():
    mu = np.array([1.0, -0.5, 0.2])
    A = np.array([[0.3, 0.1, 0.0], [0.0, 0.2, 0.05], [0.0, 0.0, 0.1]])
    C = A @ A.T
    pts, w = sigma_points(mu, C)
    assert np.isclose(w.sum(), 1.0) and (w > 0).all()
    assert np.allclose(w @ pts, mu)
    d = pts - mu
    assert np.allclose((w[:, None] * d).T @ d, C)


class _ExactValues:
    """Stands in for the surrogate: returns one solved throw's exact value vector."""
    def __init__(self, v):
        self.v = v

    def predict(self, U):
        return np.repeat(self.v[None], len(np.atleast_2d(U)), axis=0)


def test_a_stack_at_the_truth_reproduces_its_values(om):
    u = from_throw(rotated_sigma(13.0, 9.0, 20.0), None)
    truth = truth_model(om, u)
    mask = {t: np.isfinite(getattr(truth, t)[0]) for t in TABLES}
    shapes = {t: getattr(truth, t).shape[1:] for t in TABLES}
    shapes.update(u2=truth.u2, u3=truth.u3)
    v = np.concatenate([getattr(truth, t)[0][mask[t]] for t in TABLES])
    st = Stack(om, _ExactValues(v), mask, shapes, [u], (0, 0))
    for x in [(501, 1, 501), (170, 1, 170), (40, 1, 40), (32, 2, 52), (16, 3, 36)]:
        assert np.allclose(st.qbar(*x), truth.q(*x, [0])[0], atol=1e-9)


def test_an_uncertain_pull_blurs_like_extra_spread(om):
    """For a Gaussian, pricing with N(0, C) uncertainty in the pull is a throw with Sigma + C."""
    Sigma = rotated_sigma(14, 8, 30)
    C_px = np.array([[4.0, 1.0], [1.0, 6.0]])                               # (row, col)
    C_mm = np.array([[C_px[1, 1], C_px[0, 1]], [C_px[0, 1], C_px[0, 0]]]) * om.mm_per_pixel ** 2
    assert np.abs(om.tables(Sigma, None, (0.0, 0.0), C_px)[0] - om.tables(Sigma + C_mm)[0]).max() < 1e-12


def test_a_fractional_pull_path_agrees_with_the_lattice_shift(om):
    for Sigma, nu in THROWS[:2]:
        a = om.tables(Sigma, nu, (3, -2))[0]
        b = om.tables(Sigma, nu, (3.0, -2.0), np.zeros((2, 2)))[0]
        assert np.abs(a - b).max() < 1e-12


def test_a_size_only_belief_stays_round_and_unpulled():
    b = ParticleBelief(16.0, np.random.default_rng(4), n=128, mm_per_pixel=0.88,
                       learn_shape=False, learn_pull=False)
    for _ in range(10):
        b.update(np.exp(-4 * (b.theta[:, 0] - np.log(9.0)) ** 2))
    assert b.resamples > 0 and np.all(b.theta[:, [1, 2, 4, 5]] == 0)
    assert len(b.families()[False][1]) == 1 and len(b.families()[True][1]) == 2
