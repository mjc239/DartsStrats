"""
Tests for the race model (darts.race).

The visit-count distributions are checked against the one-player solver's own
expected visits, and the race probabilities against a dart-by-dart simulation
that shares no code with the visit kernel.
"""

import numpy as np
import pytest

from darts.mdp_3turn import ThreeDartMDP
from darts.race import race, visit_kernel, visit_pmf

G = 30


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(1)
    S = np.array([0, 1, 2, 3, 4, 5, 6, 8, 10, 12], dtype=np.int64)
    P = rng.random((10, len(S))) ** 2 + 1e-2
    P /= P.sum(axis=1, keepdims=True)
    CP = P * ((S % 2 == 0) & (S > 0)) * rng.random((10, len(S)))
    m = ThreeDartMDP(P, CP, S, G, dart_cost=0.0, turn_cost=1.0).solve()
    f = visit_pmf(visit_kernel(P, CP, S, m, G), n_max=3000)
    return P, CP, S, m, f


def test_kernel_rows_are_distributions(toy):
    P, CP, S, m, _ = toy
    T = visit_kernel(P, CP, S, m, G)
    np.testing.assert_allclose(T[2:].sum(axis=1), 1.0, atol=1e-12)
    assert (T >= -1e-15).all()
    # a visit never ends above the score it started on
    assert all(T[s, s + 1:].sum() == 0 for s in range(2, G + 1))


def test_visit_counts_match_the_solver(toy):
    """sum_n f[n, s] = 1, and sum_n n f[n, s] is the solver's expected visits."""
    _, _, _, m, f = toy
    n = np.arange(f.shape[0])[:, None]
    np.testing.assert_allclose(f[:, 2:].sum(axis=0), 1.0, atol=1e-9)
    np.testing.assert_allclose((n * f)[:, 2:].sum(axis=0), -m.V1[2:G + 1], rtol=1e-8)


def test_race_identities(toy):
    """P(A <= B) + P(B <= A) = 1 + P(tie), with A and B independent."""
    f = toy[4]
    W = race(f, f)
    tie = f.T @ f
    np.testing.assert_allclose((W + W.T)[2:, 2:], 1.0 + tie[2:, 2:], atol=1e-9)
    assert (W[2:, 2:] > 0).all() and (W <= 1 + 1e-12).all()


def _visits(P, CP, S, m, s0, rng):
    """Visits to check out from s0, simulated dart by dart."""
    s, n = s0, 0
    while True:
        n += 1
        u = s
        for d in (1, 2, 3):
            i = m.policy(u, d, s)
            j = rng.choice(len(S), p=P[i])
            t = S[j]
            if t == u and rng.random() < CP[i, j] / P[i, j]:
                return n                                         # checked out
            if t > u - 2:                                        # bust (or a non-double finish)
                u = s
                break
            u -= t
        s = u


def test_race_matches_simulation(toy):
    P, CP, S, m, f = toy
    W = race(f, f)
    rng = np.random.default_rng(0)
    for u, v in [(G, G), (17, 9), (6, 25)]:
        k = 4000
        wins = sum(_visits(P, CP, S, m, u, rng) <= _visits(P, CP, S, m, v, rng) for _ in range(k))
        se = np.sqrt(W[u, v] * (1 - W[u, v]) / k)
        assert abs(wins / k - W[u, v]) < 4 * se, (u, v, wins / k, W[u, v])
