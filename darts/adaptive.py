"""
Learning a player's throw during a game: which decision rule should pick the aim?

Notebook 11 built the loop (prior from a stated band, exact update after every
dart, act under the posterior) with one decision rule. This module puts several
rules side by side on equal terms, so that notebook 27 can compare them:

    oracle      knows the true throw. The yardstick: its loss is zero by definition.
    fixed       never learns: the strategy for the standard the player stated.
    plugin      the strategy of the grid model nearest the posterior-mean sigma.
    bayes       the aim minimising the posterior-weighted expected visits,
                argmin_a sum_k w_k Q_k(x, a) (notebook 11's rule).
    ts_leg, ts_visit, ts_dart
                Thompson sampling: draw one model from the posterior and follow
                its strategy, redrawing every leg, every visit or every dart.
    ids         information-directed sampling, applied dart by dart: minimise
                expected regret squared over information gained about the model.
    info_tie    "explore only when it is nearly free": among aims within a
                tolerance of the bayes aim's value (eps visits, shrinking as the
                belief settles), take the one that teaches most.

Everything is exact on a common aiming grid:

* the belief is a weight vector over K solved throw models (a sigma grid);
* the likelihood of a dart is read straight off each model's transition table,
  P_k(score, double? | aim), so an update costs K multiplies;
* the cost of a decision is measured under the *true* throw model:
  loss = Q_true(x, a) - V_true(x), in visits. Summed along a leg, that is exactly
  the extra visits the policy expects to need over the oracle (the
  performance-difference identity), with far less noise than counting visits.

The observation of a dart is its score and whether it landed in a double (or
the inner bull), which is what a player sees for checkouts; trebles and singles
of the same value are not told apart. Every rule sees the same information.
"""

import time
from dataclasses import dataclass, field

import numpy as np

from darts.mdp_3turn import ThreeDartMDP
from darts.transitions import transition_arrays

BOARD_PIXELS = 512
POINT_STRIDE = 4      # the Aim Advisor's 3.52 mm grid
MARGIN_MM = 20.0      # aiming points up to 20 mm beyond the double ring


# --------------------------------------------------------------------------
# A stack of solved models on one aiming grid
# --------------------------------------------------------------------------


class ModelSet:
    """
    K solved throw models sharing one aiming grid, stacked so that the value of
    every aiming point under every model is one tensor contraction.

    Values are positive expected visits (the visits objective), following
    darts.mdp_3turn.ThreeDartMDP exactly.
    """

    def __init__(self, solved, labels=None):
        """
        Args:
            solved: list of (transitions dict, ThreeDartMDP) pairs on the same grid.
            labels: optional names, one per model.
        """
        pts0 = solved[0][0]["points"]
        S0 = solved[0][0]["allowed_scores"].astype(np.int64)
        order = np.argsort(S0)
        self.S = S0[order]
        self.points = pts0
        self.mm_per_pixel = solved[0][0]["mm_per_pixel"]
        for tr, _ in solved:
            assert np.array_equal(tr["points"], pts0), "models must share an aiming grid"
        self.P = np.stack([tr["probs"][:, order] for tr, _ in solved])
        self.CP = np.stack([tr["checkout_probs"][:, order] for tr, _ in solved])
        ms = [m for _, m in solved]
        self.V1 = -np.stack([m.V1 for m in ms])
        self.V2tab = -np.stack([m.V2tab for m in ms])
        self.V3tab = -np.stack([m.V3tab for m in ms])
        self.V2low = -np.stack([m.V2low for m in ms])
        self.V3low = -np.stack([m.V3low for m in ms])
        self.pol1 = np.stack([m.pol1 for m in ms])
        self.pol2tab = np.stack([m.pol2tab for m in ms])
        self.pol3tab = np.stack([m.pol3tab for m in ms])
        self.pol2low = np.stack([m.pol2low for m in ms])
        self.pol3low = np.stack([m.pol3low for m in ms])
        self.u2, self.u3 = ms[0].u2_indep, ms[0].u3_indep
        self.K, self.n = self.P.shape[:2]
        self.labels = labels or [str(k) for k in range(self.K)]
        self._co_col = {int(c): int(np.searchsorted(self.S, c))
                        for c in self.S[self.CP.max(axis=(0, 1)) > 0]}
        # Observation categories: (score j, in a double) and (score j, not).
        obs = np.concatenate([self.CP, self.P - self.CP], axis=2)
        self.obs = np.clip(obs, 0.0, 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.H = -np.where(self.obs > 0, self.obs * np.log(self.obs), 0.0).sum(axis=2)

    # -- values --------------------------------------------------------------

    def value(self, u, d, s, ks=slice(None)):
        """Expected further visits from (u, d, s), per model."""
        if u == 0:
            return np.zeros(self.K)[ks]
        if d == 1:
            return self.V1[ks, u]
        if d == 2:
            return self.V2tab[ks, u] if u >= self.u2 else self.V2low[ks, s, u]
        return self.V3tab[ks, u] if u >= self.u3 else self.V3low[ks, s, u]

    def _next_values(self, u, d, s, ks):
        legal = self.S[self.S <= u - 2]
        nxt = u - legal
        if d == 3:
            return self.V1[ks][:, nxt]
        if d == 2:  # next is dart 3
            hi = nxt >= self.u3
            out = np.empty((self.V1[ks].shape[0], len(nxt)))
            out[:, hi] = self.V3tab[ks][:, nxt[hi]]
            if (~hi).any():  # only scores below 62 need the visit start
                out[:, ~hi] = self.V3low[ks][:, s, nxt[~hi]]
            return out
        hi = nxt >= self.u2  # next is dart 2
        out = np.empty((self.V1[ks].shape[0], len(nxt)))
        out[:, hi] = self.V2tab[ks][:, nxt[hi]]
        if (~hi).any():  # only scores below 122 need the visit start
            out[:, ~hi] = self.V2low[ks][:, s, nxt[~hi]]
        return out

    def q(self, u, d, s, ks=None):
        """
        Expected further visits after aiming at each point from (u, d, s), per
        model: shape (len(ks), n). Counts the current visit at dart 1 only,
        like the solver.
        """
        ks = np.arange(self.K) if ks is None else np.asarray(ks)
        W = self._next_values(u, d, s, ks)
        nl = W.shape[1]
        P = self.P[ks][:, :, :nl]
        acc = np.einsum("knj,kj->kn", P, W)
        bust = 1.0 - P.sum(axis=2)
        if u in self._co_col:
            bust -= self.CP[ks][:, :, self._co_col[u]]
        return (1.0 if d == 1 else 0.0) + acc + bust * self.V1[ks, s][:, None]

    def policy(self, k, u, d, s):
        """Model k's own best aim (a point index) at (u, d, s)."""
        if d == 1:
            return int(self.pol1[k, u])
        if d == 2:
            return int(self.pol2tab[k, u] if u >= self.u2 else self.pol2low[k, s, u])
        return int(self.pol3tab[k, u] if u >= self.u3 else self.pol3low[k, s, u])

    # -- observations --------------------------------------------------------

    def likelihood(self, a, j, double):
        """P_k(score index j, double? | aim a), per model."""
        p = self.CP[:, a, j] if double else self.P[:, a, j] - self.CP[:, a, j]
        return np.clip(p, 1e-300, None)

    def sample(self, k, a, rng):
        """Throw one dart for model k at aim a: (score index, landed in a double)."""
        p = self.P[k, a]
        j = int(min(np.searchsorted(np.cumsum(p), rng.random()), len(p) - 1))
        frac = self.CP[k, a, j] / p[j] if p[j] > 0 else 0.0
        return j, bool(rng.random() < frac)

    def information(self, w, ks, aims):
        """
        Mutual information (nats) between the model and one dart's observation,
        for each aim in `aims`, under belief weights w over models ks.
        """
        O = self.obs[ks][:, aims, :]
        M = np.einsum("k,knc->nc", w, O)
        with np.errstate(divide="ignore", invalid="ignore"):
            HM = -np.where(M > 0, M * np.log(M), 0.0).sum(axis=1)
        return np.maximum(HM - w @ self.H[ks][:, aims], 0.0)


def solve_model(sigma_mm=None, nu=None, Sigma_mm=None, throw_away=False):
    """
    Transitions and a visits-objective solve on the shared aiming grid.

    throw_away adds the certain-miss action after the grid (see
    darts.transitions.transition_arrays); the surrogate's solves use it.
    """
    kw = dict(margin_mm=MARGIN_MM, point_stride=POINT_STRIDE, throw_away=throw_away)
    if Sigma_mm is not None:
        kw["Sigma_mm"] = Sigma_mm
    tr = transition_arrays(BOARD_PIXELS, 0.0 if sigma_mm is None else sigma_mm, nu=nu, **kw)
    S0 = tr["allowed_scores"].astype(np.int64)
    o = np.argsort(S0)
    m = ThreeDartMDP(tr["probs"][:, o], tr["checkout_probs"][:, o], S0[o], 501,
                     dart_cost=0.0, turn_cost=1.0).solve()
    return tr, m


def lognormal_prior(sigmas, centre, spread=1.4):
    """A prior over the sigma grid: lognormal around the stated standard (notebook 11)."""
    z = (np.log(sigmas) - np.log(centre)) / np.log(spread)
    w = np.exp(-0.5 * z * z)
    return w / w.sum()


# --------------------------------------------------------------------------
# Decision rules
# --------------------------------------------------------------------------


@dataclass
class Context:
    """What a rule may look at when choosing an aim. Never the truth."""
    models: ModelSet
    sigmas: np.ndarray
    w: np.ndarray
    u: int
    d: int
    s: int
    rng: np.random.Generator
    fixed_k: int
    memory: dict = field(default_factory=dict)


def _active(w, floor=1e-6):
    ks = np.flatnonzero(w > floor)
    ww = w[ks]
    return ks, ww / ww.sum()


def rule_fixed(c):
    return c.models.policy(c.fixed_k, c.u, c.d, c.s)


def rule_plugin(c):
    k = int(np.argmin(np.abs(c.sigmas - float(c.w @ c.sigmas))))
    return c.models.policy(k, c.u, c.d, c.s)


def rule_bayes(c):
    ks, w = _active(c.w)
    return int(np.argmin(w @ c.models.q(c.u, c.d, c.s, ks)))


def _thompson(c, key):
    if key not in c.memory:
        c.memory[key] = int(c.rng.choice(len(c.w), p=c.w))
    return c.models.policy(c.memory[key], c.u, c.d, c.s)


def rule_ts_leg(c):
    return _thompson(c, "leg")


def rule_ts_visit(c):
    return _thompson(c, "visit")


def rule_ts_dart(c):
    c.memory.pop("dart", None)
    return _thompson(c, "dart")


def rule_ids(c, shortlist=300):
    """
    Deterministic information-directed sampling (Russo and Van Roy), dart by dart.
    Regret of an aim is its expected shortfall against each model's own best,
    averaged over the belief; information is about which model is true.
    """
    ks, w = _active(c.w)
    Q = c.models.q(c.u, c.d, c.s, ks)
    regret = w @ (Q - Q.min(axis=1, keepdims=True))
    if len(ks) == 1:
        return int(np.argmin(regret))
    aims = np.argsort(regret)[:shortlist]
    g = c.models.information(w, ks, aims)
    ratio = np.where(g > 1e-12, regret[aims] ** 2 / np.maximum(g, 1e-12), np.inf)
    if not np.isfinite(ratio).any():
        return int(aims[0])
    return int(aims[np.argmin(ratio)])


def rule_info_tie(c, eps=0.005):
    """
    Among aims within a tolerance of the bayes aim's value, take the most
    informative. The tolerance is eps visits while the belief is as uncertain as
    it can be, and shrinks with the belief's entropy, so a settled belief stops
    paying anything for information it no longer needs.
    """
    ks, w = _active(c.w)
    qbar = w @ c.models.q(c.u, c.d, c.s, ks)
    spread = float(-(w * np.log(w)).sum() / np.log(len(c.w))) if len(ks) > 1 else 0.0
    near = np.flatnonzero(qbar <= qbar.min() + eps * spread)
    if len(ks) == 1 or len(near) == 1:
        return int(np.argmin(qbar))
    g = c.models.information(w, ks, near)
    return int(near[np.argmax(g)])


RULES = {
    "fixed": rule_fixed,
    "plugin": rule_plugin,
    "bayes": rule_bayes,
    "ts_leg": rule_ts_leg,
    "ts_visit": rule_ts_visit,
    "ts_dart": rule_ts_dart,
    "ids": rule_ids,
    "info_tie": rule_info_tie,
}


# --------------------------------------------------------------------------
# Playing a session
# --------------------------------------------------------------------------


def play_session(rule, models, sigmas, prior, fixed_k, truth, n_legs, seed,
                 max_visits=300):
    """
    Play n_legs legs of 501 with one rule, carrying the belief across legs.

    `truth` is a one-model ModelSet on the same grid (it may lie outside the
    belief family). `rule` is a key of RULES, or "oracle". Dart outcomes come
    from their own random stream, seeded by `seed`, so every rule faces the same
    sequence of random numbers (common random numbers); a rule's own randomness
    (Thompson draws) has a separate stream.

    Returns one dict per leg: expected extra visits (sum of per-dart losses
    under the true model), realised visits and darts, decisions where the aim
    differed from the true optimum, decision time, and the belief afterwards.
    """
    throw_rng = np.random.default_rng([seed, 0])
    rule_rng = np.random.default_rng([seed, 1])
    w = prior.copy()
    fn = None if rule == "oracle" else RULES[rule]
    rows = []
    for leg in range(n_legs):
        u = s = 501
        d, visits, darts, loss, wrong, t_rule = 1, 1, 0, 0.0, 0, 0.0
        memory = {}
        while True:
            if d == 1:
                memory.pop("visit", None)
            t0 = time.perf_counter()
            if fn is None:
                a = truth.policy(0, u, d, s)
            else:
                a = fn(Context(models, sigmas, w, u, d, s, rule_rng, fixed_k, memory))
            t_rule += time.perf_counter() - t0
            qt = truth.q(u, d, s, [0])[0]
            best = qt.min()
            loss += qt[a] - best
            wrong += qt[a] - best > 1e-9
            j, dbl = truth.sample(0, a, throw_rng)
            darts += 1
            w = w * models.likelihood(a, j, dbl)
            w /= w.sum()
            t = int(models.S[j])
            if t == u and dbl:
                break  # checked out
            if t <= u - 2:
                u -= t
                if d == 3:
                    s, d, visits = u, 1, visits + 1
                else:
                    d += 1
            else:  # bust: back to the start of the visit, which ends
                u, d, visits = s, 1, visits + 1
            if visits > max_visits:
                break
        rows.append(dict(leg=leg + 1, loss=loss, visits=visits, darts=darts,
                         wrong=wrong, rule_seconds=t_rule,
                         sigma_mean=float(w @ sigmas),
                         sigma_sd=float(np.sqrt(w @ (sigmas - w @ sigmas) ** 2))))
    return rows
