"""
The race model: a two-player leg from two one-player visit-count distributions.

Each player plays the one-player visits-objective policy (``ThreeDartMDP`` with
``turn_cost=1``) and ignores the other, so a leg is a race between two
independent visit counts. If ``N_A(u)`` is the number of visits player A needs
from ``u`` and A throws first,

    W_race[u, v] = P(N_A(u) <= N_B(v)) = sum_n P(N_A(u) = n) P(N_B(v) >= n).

The visit-count distributions are exact under that policy: a visit is a Markov
step from the score it starts on to the score the next visit starts on (or to
0, checked out), and ``visit_kernel`` builds that step from the policy and the
outcome probabilities, busts and wasted visits included.

``W_race`` is what the full two-player game (``darts.mdp_2player``) gives if no
one ever changes their aim because of the opponent's score, which notebook 30's
roadmap note found to be within 0.001 win probability on average. It needs only
one-player solves, so it handles two players of different standards directly.
"""

import numpy as np


def visit_kernel(P, CP, S, m, game_start=501):
    """
    T[s, s']: from a visit starting on s, the probability the next visit starts
    on s' (column 0: checked out during the visit).

    P, CP: (n_points, n_scores) outcome and checkout probabilities, columns in
    the order of the board scores S; m: the solved ``ThreeDartMDP`` whose
    policy indexes the rows of P.
    """
    G = int(game_start)
    S = np.asarray(S, dtype=np.int64)
    T = np.zeros((G + 1, G + 1))
    jco = {int(c): j for j, c in enumerate(S)}
    for s in range(2, G + 1):
        dist, stay = {s: 1.0}, 0.0
        for d in (1, 2, 3):
            nxt = {}
            for u, w in dist.items():
                i = m.policy(u, d, s)
                co = CP[i, jco[u]] if u in jco else 0.0
                valid = S <= u - 2
                stay += w * max(0.0, 1.0 - P[i, valid].sum() - co)      # bust: back to s
                T[s, 0] += w * co
                for t, p in zip(S[valid], P[i, valid]):
                    if p > 0:
                        nxt[u - t] = nxt.get(u - t, 0.0) + w * p
            dist = nxt
        for u, w in dist.items():
            T[s, u] += w
        T[s, s] += stay
    return T


def visit_pmf(T, n_max=400):
    """f[n, s] = P(exactly n visits to finish from a visit starting on s), n = 0..n_max (f[0] = 0)."""
    G = T.shape[0] - 1
    f = np.zeros((n_max + 1, G + 1))
    f[1] = T[:, 0]
    Tm = T[:, 1:]                                   # the visit continues
    for n in range(2, n_max + 1):
        f[n] = Tm @ f[n - 1, 1:]
    return f


def race(fA, fB):
    """W[u, v]: P(A, on u and about to throw, checks out no later than B on v)."""
    FB = np.cumsum(fB, axis=0)                                          # P(N_B <= n)
    surv = np.vstack([np.ones((1, fB.shape[1])), 1.0 - FB[:-1]])        # P(N_B >= n)
    return fA.T @ surv


def visit_distribution(P, CP, S, m, game_start=501, n_max=400):
    """The visit-count distribution f[n, s] of a solved one-player model."""
    return visit_pmf(visit_kernel(P, CP, S, m, game_start), n_max)
