"""
Should you adjust after a miss?

Every solver here assumes a throw whose centre stays put. This module lets it
wander: the player carries a **pull** ``b_t`` (mm, x and y) that drifts from dart
to dart, sees where each dart lands, and carries a **correction** ``m_t`` that is
subtracted from the next aim. Aiming at ``a``, the dart lands at

    a + z_t,   z_t = e_t + eps_t,   e_t = b_t - m_t,   b_{t+1} = b_t + w_t

with ``eps_t`` the ordinary spread of the throw (Gaussian of sd ``sigma``, or a
Student-t of scale ``sigma``) and ``w_t`` Gaussian of sd ``drift`` per axis.

Three facts carry the module (notebook 32):

* A pull translates the board, so only the *leftover* pull ``e_t`` matters, and
  what a landing says about the pull does not depend on where it was aimed. The
  best correction is therefore the posterior mean of the pull, whatever the score.
* For a Gaussian throw that is a Kalman filter, its errors ``z_t`` are independent,
  and 501 is *exactly* the ordinary game for a player of spread
  ``sqrt(sigma^2 + P)``.
* For a Student-t throw the correction rises with the size of a miss and then falls.
"""

import math

import numpy as np
from numba import njit, prange

#: rule names understood by :func:`track` and :func:`play_sessions`
RULES = {"oracle": 0, "never": 1, "fixed": 2, "bayes": 3, "ignore-wild": 4, "per-visit": 5,
         "one-wild": 6}

#: a played leg is abandoned after this many visits: a player who has lost their pull
#: for good would otherwise never finish
MAX_VISITS = 2000

# log-spaced quadrature over the t's hidden precision, w ~ Gamma(nu/2, nu/2)
_LOGW = np.linspace(-13.0, 3.5, 56)


# --------------------------------------------------------------------------
# Gaussian throw: closed forms, all per axis and in steady state
# --------------------------------------------------------------------------

def kalman_steady(sigma, drift):
    """(variance of the leftover pull before a dart, the optimal gain)."""
    P = 0.5 * drift ** 2 + np.sqrt(0.25 * drift ** 4 + drift ** 2 * sigma ** 2)
    return P, P / (P + sigma ** 2)


def fixed_gain_variance(sigma, drift, gain):
    """Variance of the leftover pull when every miss is corrected by ``gain``."""
    return (gain ** 2 * sigma ** 2 + drift ** 2) / (gain * (2.0 - gain))


def fixed_gain_acf1(sigma, drift, gain):
    """Correlation between one landing error and the next, for a fixed gain."""
    E = fixed_gain_variance(sigma, drift, gain)
    return ((1.0 - gain) * E - gain * sigma ** 2) / (E + sigma ** 2)


def gain_from_acf1(sigma, drift, acf1):
    """The fixed gain that gives a lag-1 autocorrelation of ``acf1``."""
    from scipy.optimize import brentq
    return brentq(lambda g: fixed_gain_acf1(sigma, drift, g) - acf1, 1e-6, 2 - 1e-6)


# --------------------------------------------------------------------------
# The Bayes correction, Gaussian or Student-t
# --------------------------------------------------------------------------

@njit(cache=True)
def _bayes_step(r2, P, s2, nu, logw):
    """
    One dart: ``(gain, new posterior variance, log predictive density)`` given a squared miss ``r2``, a
    N(0, P) belief about the leftover pull, and a throw of scale^2 ``s2``.

    Given its hidden precision w the t is a Gaussian of variance s2 / w, so every
    posterior moment is a one-dimensional average over w. Exact for the belief
    it starts from; the new belief is then replaced by the round Gaussian with the
    same mean and average variance (assumed-density filtering).
    """
    if np.isinf(nu):
        k = P / (P + s2)
        return k, P * (1.0 - k), -np.log(2 * np.pi * (P + s2)) - 0.5 * r2 / (P + s2)
    # log weights: prior density of log w, times N(z; 0, (P + s2/w) I)
    top = -np.inf
    for lw in logw:
        v = P + s2 * np.exp(-lw)
        l = 0.5 * nu * (lw - np.exp(lw)) - np.log(v) - 0.5 * r2 / v
        if l > top:
            top = l
    a = b = c = 0.0
    for lw in logw:
        v = P + s2 * np.exp(-lw)
        q = np.exp(0.5 * nu * (lw - np.exp(lw)) - np.log(v) - 0.5 * r2 / v - top)
        a += q
        b += q / v
        c += q / (v * v)
    b /= a
    c /= a
    h = 0.5 * nu
    logp = (top + np.log(a * (logw[1] - logw[0])) + h * np.log(h) - math.lgamma(h)
            - np.log(2 * np.pi))
    return P * b, P - P * P * b + 0.5 * P * P * (c - b * b) * r2, logp


def bayes_gain(miss_mm, P, sigma, nu=np.inf):
    """Fraction of a miss of ``miss_mm`` to correct, given belief variance ``P``."""
    r = np.atleast_1d(np.asarray(miss_mm, dtype=np.float64))
    return np.array([_bayes_step(x * x, float(P), float(sigma) ** 2, float(nu), _LOGW)[0] for x in r])


@njit(parallel=True, cache=True)
def drift_loglik(z, m, sigmas, drifts, nu, logw=_LOGW):
    """
    Log-likelihood of landing errors ``z`` thrown with *known* corrections ``m``
    (both (n, T, 2)), for every (sigma, drift): (n, len(sigmas), len(drifts)).

    ``z + m`` is the pull plus the throw, so the corrections drop out: how a player
    corrects makes no difference to what their darts say about the drift, provided it
    is known. The first dart starts from a pull of about one sigma either way.
    """
    n, T, _ = z.shape
    out = np.zeros((n, len(sigmas), len(drifts)))
    for i in prange(n):
        for a in range(len(sigmas)):
            for b in range(len(drifts)):
                s2, q2 = sigmas[a] ** 2, drifts[b] ** 2
                P, mx, my, ll = s2, 0.0, 0.0, 0.0
                for t in range(T):
                    x = z[i, t, 0] + m[i, t, 0] - mx
                    y = z[i, t, 1] + m[i, t, 1] - my
                    g, P, l = _bayes_step(x * x + y * y, P, s2, nu, logw)
                    mx += g * x
                    my += g * y
                    P += q2
                    ll += l
                out[i, a, b] = ll
    return out


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------

@njit(cache=True)
def _throw(sigma, nu):
    # always the same number of draws in the same order, so that rules sharing a
    # seed face the same darts
    x, y = np.random.normal(), np.random.normal()
    if np.isinf(nu):
        return sigma * x, sigma * y
    k = sigma / np.sqrt(np.random.gamma(0.5 * nu, 2.0 / nu))
    return k * x, k * y


@njit(cache=True)
def _correct(rule, zx, zy, st, sigma, nu, drift, gain, cut, last_of_visit, logw):
    """The change in correction after a landing error z. ``st``: [P, x, y, n], the rule's memory."""
    r2 = zx * zx + zy * zy
    if rule == 2:
        return gain * zx, gain * zy
    if rule == 3:
        g, P, _ = _bayes_step(r2, st[0], sigma * sigma, nu, logw)
        st[0] = P + drift * drift
        return g * zx, g * zy
    if rule == 4:
        g = gain if r2 < cut * cut else 0.0
        return g * zx, g * zy
    if rule == 6:
        # ignore a wild dart, unless the one before was wild on the same side
        wild = r2 >= cut * cut
        g = 0.0 if wild and st[1] * zx + st[2] * zy <= 0.0 else gain
        st[1], st[2] = (zx, zy) if wild else (0.0, 0.0)
        return g * zx, g * zy
    if rule == 5:
        st[1] += zx
        st[2] += zy
        st[3] += 1.0
        if last_of_visit:
            dx, dy = gain * st[1] / st[3], gain * st[2] / st[3]
            st[1] = st[2] = st[3] = 0.0
            return dx, dy
    return 0.0, 0.0


@njit(parallel=True, cache=True)
def _track(n, burn, T, sigma, nu, drift, rule, gain, cut, bs, bn, bd, P0, seed, logw):
    e = np.empty((n, T, 2))
    z = np.empty((n, T, 2))
    for i in prange(n):
        np.random.seed(seed + i)
        ex = ey = 0.0
        st = np.array([P0, 0.0, 0.0, 0.0])
        for t in range(burn + T):
            if rule == 0:
                ex = ey = 0.0
            dx, dy = _throw(sigma, nu)
            zx, zy = ex + dx, ey + dy
            if t >= burn:
                e[i, t - burn, 0], e[i, t - burn, 1] = ex, ey
                z[i, t - burn, 0], z[i, t - burn, 1] = zx, zy
            cx, cy = _correct(rule, zx, zy, st, bs, bn, bd, gain, cut, t % 3 == 2, logw)
            ex += drift * np.random.normal() - cx
            ey += drift * np.random.normal() - cy
    return e, z


def _belief(sigma, nu, drift, believed):
    b = dict(sigma=sigma, nu=nu, drift=drift)
    b.update(believed or {})
    return float(b["sigma"]), float(b["nu"]), float(b["drift"])


def track(sigma, drift, rule, nu=np.inf, gain=0.0, cut=np.inf, believed=None,
          n=2000, T=300, burn=300, seed=0):
    """
    Leftover pull ``e`` and landing error ``z``, both (n, T, 2) in mm, for ``n``
    players throwing ``T`` darts after ``burn`` unrecorded ones.

    ``believed`` overrides the ``sigma``, ``nu`` or ``drift`` the Bayes rule thinks
    it is facing. No game is played: what is learnt from a landing does not depend
    on the aim, so it is not needed.
    """
    bs, bn, bd = _belief(sigma, nu, drift, believed)
    P0 = kalman_steady(bs, bd)[0]
    return _track(n, burn, T, float(sigma), float(nu), float(drift), RULES[rule],
                  float(gain), float(cut), bs, bn, bd, P0, seed, _LOGW)


def pull_histogram(e_mm, mm_per_pixel, n):
    """The leftover pull as a (2n, 2n) distribution, (row, col), centred on pixel n."""
    ij = np.rint(e_mm.reshape(-1, 2) / mm_per_pixel).astype(int) + n
    ok = ((ij >= 0) & (ij < 2 * n)).all(axis=1)
    H = np.bincount(ij[ok, 1] * 2 * n + ij[ok, 0], minlength=4 * n * n).reshape(2 * n, 2 * n)
    # both the pull and the throw are round, so average over the board's symmetries
    # (about pixel n) to cut the noise of a finite sample
    c = np.zeros((2 * n + 1, 2 * n + 1))
    c[:2 * n, :2 * n] = H
    c = (c + c[::-1] + c[:, ::-1] + c[::-1, ::-1]) / 4
    c = (c + c.T) / 2
    return c[:2 * n, :2 * n] / len(ij)


def landing_kernel(sigma, nu, e_mm, mm_per_pixel, n):
    """Where a dart lands relative to its aim: the throw, blurred by the leftover pull."""
    from scipy.signal import fftconvolve
    from darts.transitions import gaussian_kernel, student_t_kernel
    S = np.eye(2) * (sigma / mm_per_pixel) ** 2
    k = gaussian_kernel(2 * n, S) if np.isinf(nu) else student_t_kernel(2 * n, S, nu)
    full = fftconvolve(k, pull_histogram(e_mm, mm_per_pixel, n))
    return np.clip(full[n:3 * n, n:3 * n], 0.0, None)


def dense_policy(m):
    """``pol[dart - 1, visit_start, score]``: the solved policy as one array."""
    G = m.game_start
    pol = np.zeros((3, G + 1, G + 1), dtype=np.int32)
    for s in range(2, G + 1):
        pol[0, s, s] = m.pol1[s]
        for u in range(2, s + 1):
            for d in (2, 3):
                # only a score a visit can reach has an entry
                if s - u <= m.max_dart * (d - 1):
                    pol[d - 1, s, u] = m.policy(u, d, s)
    return pol


@njit(parallel=True, cache=True)
def _play(n, legs, burn, G, pol, pts, miss, board, co, mm, sigma, nu, drift,
          rule, gain, cut, bs, bn, bd, P0, seed, logw):
    out = np.zeros((n, legs), dtype=np.int64)
    size = board.shape[0]
    for i in prange(n):
        np.random.seed(seed + i)
        ex = ey = 0.0
        st = np.array([P0, 0.0, 0.0, 0.0])
        for t in range(burn):
            if rule == 0:
                ex = ey = 0.0
            dx, dy = _throw(sigma, nu)
            cx, cy = _correct(rule, ex + dx, ey + dy, st, bs, bn, bd, gain, cut, t % 3 == 2, logw)
            ex += drift * np.random.normal() - cx
            ey += drift * np.random.normal() - cy
        st[1] = st[2] = st[3] = 0.0
        for leg in range(legs):
            s = u = G
            d = 0
            visits = 1
            while visits <= MAX_VISITS:
                if rule == 0:
                    ex = ey = 0.0
                a = pol[d, s, u]
                dx, dy = _throw(sigma, nu)
                zx, zy = ex + dx, ey + dy
                v, dbl = 0, False
                if a != miss:
                    r = int(np.rint(pts[a, 0] + zy / mm))
                    c = int(np.rint(pts[a, 1] + zx / mm))
                    if 0 <= r < size and 0 <= c < size:
                        v, dbl = board[r, c], co[r, c]
                won = v == u and dbl
                bust = not won and v > u - 2
                last = won or bust or d == 2
                cx, cy = _correct(rule, zx, zy, st, bs, bn, bd, gain, cut, last, logw)
                ex += drift * np.random.normal() - cx
                ey += drift * np.random.normal() - cy
                if won:
                    break
                if bust:
                    u = s
                else:
                    u -= v
                if last:
                    s, d, visits = u, 0, visits + 1
                else:
                    d += 1
            out[i, leg] = visits
    return out


def play_sessions(model, arrays, sigma, drift, rule, nu=np.inf, gain=0.0, cut=np.inf,
                  believed=None, sessions=2000, legs=10, burn=200, seed=0, policy=None):
    """
    Visits taken for each leg, (sessions, legs; at most ``MAX_VISITS + 1``), playing 501 for real: the pull
    drifts dart by dart and carries over between visits and legs, and the player aims
    by ``model``'s policy. ``arrays`` is what :func:`transition_arrays` returned for it.
    The same seed gives every rule the same throws and the same drift.
    """
    bs, bn, bd = _belief(sigma, nu, drift, believed)
    P0 = kalman_steady(bs, bd)[0]
    miss = arrays["throw_away"]
    return _play(sessions, legs, burn, model.game_start,
                 dense_policy(model) if policy is None else policy,
                 arrays["points"].astype(np.float64), -1 if miss is None else miss,
                 arrays["board"].astype(np.int64), arrays["checkouts"].astype(np.bool_),
                 arrays["mm_per_pixel"], float(sigma), float(nu), float(drift),
                 RULES[rule], float(gain), float(cut), bs, bn, bd, P0, seed, _LOGW)
