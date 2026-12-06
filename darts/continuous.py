"""
Learning a player's throw with a continuous belief (notebook 29).

Notebook 27 compared decision rules with the belief on a grid of solved throws.
This module removes the grid. The belief is a cloud of particles over every
parameter of a throw:

    theta = (log s, e1, e2, tau, b_row, b_col)

size, shape and lean (darts.surrogate's coordinates), tail weight tau = 1/nu,
and a pull b in pixels. Two pieces make that affordable:

* **Exact outcome probabilities for any throw, fast** (:class:`OutcomeModel`).
  The board, its score regions and their Fourier transforms are computed once;
  a new throw costs one kernel transform and the inverse transforms, and only
  the aiming lattice (every 4th pixel) is ever read back, by folding the
  spectrum before inverting. A pull is a phase and a lattice shift. The result
  matches darts.transitions.transition_arrays to rounding error.
* **Values for any throw, fast**: the notebook 28 surrogate.

The belief is updated after every dart with the exact likelihood of what was
seen (:class:`PixelLikelihood`): the throw's density summed over the pixels of
the observed region, per particle. Decisions use "route 2": exact outcome
probabilities at a handful of sigma points of the belief, values from the
surrogate, recomputed only when the belief has moved.
"""

import time

import numpy as np
import scipy.fft as sf

from darts.dartboards import DARTBOARD_CONSTANTS, generate_dartboard
from darts.transitions import aim_points, gaussian_kernel, student_t_kernel

BOARD_PIXELS = 512
POINT_STRIDE = 4
MARGIN_MM = 20.0


# --------------------------------------------------------------------------
# Exact outcome probabilities for any throw
# --------------------------------------------------------------------------


class OutcomeModel:
    """
    P(score, checkout | aim) for any Gaussian or Student-t throw, with any pull,
    on the shared aiming grid (stride 4, 20 mm margin), computed exactly as
    darts.transitions.transition_arrays does but several times faster.
    """

    def __init__(self, board_pixels=BOARD_PIXELS, margin_mm=MARGIN_MM, stride=POINT_STRIDE,
                 single=False):
        """
        single=True keeps the region spectra in single precision: half the memory
        and about twice the speed, with outcome probabilities accurate to ~1e-6
        rather than ~1e-15. Fine for deciding; the experiment's true throws use
        double precision.
        """
        n = board_pixels
        self.n, self.stride = n, stride
        self.board, self.checkouts = generate_dartboard(n)
        self.mm_per_pixel = 2 * DARTBOARD_CONSTANTS["DARTBOARD_RADIUS_MM"] / n
        self.S = np.unique(self.board).astype(np.int64)
        self.points = aim_points(n, margin_mm / self.mm_per_pixel, stride)
        self.lattice = self.points // stride
        masks = np.stack([(self.board == s) for s in self.S]).astype(np.float64)
        co = masks * self.checkouts[None]
        self.co_cols = np.flatnonzero(co.reshape(len(self.S), -1).max(axis=1) > 0)
        stack = np.concatenate([masks, co[self.co_cols]])
        self.n_scores = len(self.S)
        # spectra of every region, zero-padded to twice the board: a dart that
        # leaves the array is a miss, for a Gaussian as for a Student-t
        ct = np.complex64 if single else np.complex128
        self.spec = {}
        for M in (2 * n,):
            F = sf.rfft2(stack, s=(M, M), workers=1).astype(ct)
            # rows grouped by their residue block, for the fold in _lattice_maps
            self.spec[M] = np.ascontiguousarray(F.reshape(len(stack), stride, M // stride, -1))
        self.ctype = ct
        self.zero = int(np.searchsorted(self.S, 0))

    def kernel_spectrum(self, Sigma_px, nu):
        n = self.n
        if nu is None:
            # twice the board's width, centred on pixel n: never cut off
            return sf.rfft2(np.roll(gaussian_kernel(2 * n, Sigma_px), (-n, -n), axis=(0, 1)), workers=1)
        m, c = 2 * n, n // 2
        padded = np.zeros((m, m))
        padded[:n, :n] = student_t_kernel(n, Sigma_px, nu)
        return sf.rfft2(np.roll(padded, (-c, -c), axis=(0, 1)), workers=1)

    def _lattice_maps(self, K, M, r_row, r_col, rows_needed):
        """
        Every region's correlation with the kernel whose spectrum is K, read only
        at pixels (stride i + r_row, stride j + r_col).

        Reading every stride-th row of an inverse transform of length M is an
        inverse transform of length M / stride of the spectrum folded onto itself
        (the stride blocks of rows summed, each with a phase for the offset), so
        the region spectra are multiplied by the kernel and folded in one pass.
        """
        st = self.stride
        L = M // st
        spec = self.spec[M]
        phase = np.exp(2j * np.pi * (np.arange(st)[:, None] * L + np.arange(L)[None, :]) * r_row / M)
        Kw = (K.reshape(st, L, -1) * phase[:, :, None]).astype(self.ctype)
        H = spec[:, 0] * Kw[0]
        for r in range(1, st):
            H += spec[:, r] * Kw[r]
        g1 = sf.ifft(H, axis=1, workers=1)[:, :rows_needed] / st
        # columns: an ordinary inverse, then every stride-th column from the offset
        g = sf.irfft(g1, n=M, axis=2, workers=1)[:, :, r_col::st]
        return g

    def tables(self, Sigma_mm, nu=None, pull_px=(0, 0), pull_cov_px=None):
        """
        Outcome tables on the aiming grid: (probs, checkout_probs), each
        (n_points, n_scores) with columns in the order of self.S (sorted), for a
        throw with covariance (or t scale) Sigma_mm in (x, y) order and a pull of
        pull_px = (rows, cols) pixels: aiming at p lands as though aimed at
        p + pull with no pull.

        A whole-pixel pull is exact (a lattice shift and a phase). A fractional
        pull, or an uncertain one, N(pull_px, pull_cov_px) in (row, col) pixel
        units, is applied to the kernel instead: the dart then lands with the
        throw's density convolved with the pull's distribution, which in the
        Fourier domain is one Gaussian factor and one phase. That is the
        predictive distribution of a dart when the pull is only known up to a
        posterior, and it is what a Bayes-optimal aim should be priced with.
        """
        Sigma_px = np.asarray(Sigma_mm, dtype=np.float64) / self.mm_per_pixel ** 2
        M = 2 * self.n
        K = self.kernel_spectrum(Sigma_px, nu)
        b = np.asarray(pull_px, dtype=np.float64)
        if pull_cov_px is None and np.allclose(b, np.rint(b)):
            q, r = np.divmod(np.rint(b).astype(np.int64), self.stride)
        else:
            fr = np.fft.fftfreq(M)[:, None]
            fc = np.fft.rfftfreq(M)[None, :]
            arg = 2j * np.pi * (fr * b[0] + fc * b[1])
            if pull_cov_px is not None:
                C = np.asarray(pull_cov_px, dtype=np.float64)
                arg = arg - 2 * np.pi ** 2 * (fr * fr * C[0, 0] + 2 * fr * fc * C[0, 1] + fc * fc * C[1, 1])
            K = K * np.exp(arg)
            q, r = np.zeros(2, dtype=np.int64), np.zeros(2, dtype=np.int64)
        idx = self.lattice + q[None]
        rows_needed = int(idx[:, 0].max()) + 1
        g = self._lattice_maps(K, M, int(r[0]), int(r[1]), rows_needed)
        vals = g[:, idx[:, 0], idx[:, 1]].T          # (n_points, n_maps)
        k = self.n_scores
        probs = np.clip(vals[:, :k], 0.0, None)
        cp = np.zeros_like(probs)
        cp[:, self.co_cols] = np.clip(vals[:, k:], 0.0, None)
        np.minimum(cp, probs, out=cp)
        probs[:, self.zero] += np.clip(1.0 - probs.sum(axis=1), 0.0, None)
        return probs, cp

    def transitions(self, Sigma_mm, nu=None, pull_px=(0, 0)):
        """The dict darts.adaptive.ModelSet and the solvers take."""
        P, CP = self.tables(Sigma_mm, nu, pull_px)
        return {"probs": P, "checkout_probs": CP, "allowed_scores": self.S.copy(),
                "points": self.points, "mm_per_pixel": self.mm_per_pixel}


# --------------------------------------------------------------------------
# The exact likelihood of one dart, for a cloud of throws
# --------------------------------------------------------------------------


def throw_matrices(theta, mm_per_pixel):
    """
    Per particle: the inverse covariance (or t scale) in pixel units as
    (Pxx, Pxy, Pyy) in (x, y) = (column, row) order, log of 2 pi sqrt(det), and
    nu (inf for a Gaussian). theta columns: log s, e1, e2, tau, b_row, b_col.
    """
    s = np.exp(theta[:, 0]) / mm_per_pixel
    e = np.hypot(theta[:, 1], theta[:, 2])
    phi = 0.5 * np.arctan2(theta[:, 2], theta[:, 1])
    a2, b2 = (s * np.exp(e / 2)) ** 2, (s * np.exp(-e / 2)) ** 2     # major, minor variances
    c, sn = np.cos(phi), np.sin(phi)
    Sxx = a2 * c * c + b2 * sn * sn
    Syy = a2 * sn * sn + b2 * c * c
    Sxy = (a2 - b2) * c * sn
    det = a2 * b2
    P = np.stack([Syy / det, -Sxy / det, Sxx / det])
    lognorm = np.log(2 * np.pi) + 0.5 * np.log(det)
    tau = theta[:, 3]
    nu = np.where(tau > 1e-9, 1.0 / np.maximum(tau, 1e-9), np.inf)
    return P, lognorm, nu


class PixelLikelihood:
    """
    P(observation | aim, theta) for many throws theta at once, summed exactly over
    the board's pixels: the same sum the outcome tables are built from.

    An observation is (score index j into OutcomeModel.S, landed in a double).
    A miss (score 0) is everything off the scoring disc, so its probability is
    one minus the sum over the disc.
    """

    def __init__(self, om, chunk=96):
        self.om, self.chunk = om, chunk
        board, co = om.board, om.checkouts.astype(bool)
        self.cats = {}
        for j, sc in enumerate(om.S):
            for dbl in (False, True):
                if sc == 0:
                    continue
                r, c = np.nonzero((board == sc) & (co == dbl))
                if len(r):
                    self.cats[(j, dbl)] = (r.astype(np.float64), c.astype(np.float64))
        r, c = np.nonzero(board > 0)
        self.scoring = (r.astype(np.float64), c.astype(np.float64))
        self.half = om.n // 2

    def _mass(self, rows, cols, aim, theta):
        """Sum of each particle's density over the given pixels, aim at pixel `aim`."""
        X, Y = cols - aim[1], rows - aim[0]
        # the outcome tables' kernel stops half a board from its centre
        keep = (np.abs(X) < self.half) & (np.abs(Y) < self.half)
        X, Y = X[keep], Y[keep]
        F = np.stack([X * X, 2 * X * Y, Y * Y, X, Y, np.ones_like(X)], axis=1).astype(np.float32)
        P, lognorm, nu = throw_matrices(theta, self.om.mm_per_pixel)
        br, bc = theta[:, 4], theta[:, 5]
        coef = np.stack([P[0], P[1], P[2],
                         -2 * (P[0] * bc + P[1] * br), -2 * (P[2] * br + P[1] * bc),
                         P[0] * bc * bc + 2 * P[1] * bc * br + P[2] * br * br])
        # single precision for the pixel sums (a relative error of ~1e-6, far
        # below the table artefacts), with the Gaussian and Student-t particles
        # in separate blocks so each block is one vectorised expression
        coef = coef.astype(np.float32)
        out = np.empty(len(theta))
        for idx in (np.flatnonzero(np.isinf(nu)), np.flatnonzero(~np.isinf(nu))):
            for lo in range(0, len(idx), self.chunk):
                ii = idx[lo:lo + self.chunk]
                q = F @ coef[:, ii]
                np.maximum(q, 0.0, out=q)
                if np.isinf(nu[ii[0]]):
                    q *= -0.5
                else:
                    t = nu[ii].astype(np.float32)
                    q /= t
                    np.log1p(q, out=q)
                    q *= -0.5 * (t + 2.0)
                np.exp(q, out=q)
                out[ii] = q.sum(axis=0, dtype=np.float64) * np.exp(-lognorm[ii])
        return out

    def __call__(self, a, j, dbl, theta):
        aim = self.om.points[a].astype(np.float64)
        if (j, dbl) in self.cats:
            p = self._mass(*self.cats[(j, dbl)], aim, theta)
        else:   # a miss
            p = 1.0 - self._mass(*self.scoring, aim, theta)
        return np.clip(p, 1e-300, 1.0)


# --------------------------------------------------------------------------
# The belief: particles over every parameter of a throw
# --------------------------------------------------------------------------

from darts.surrogate import E_MAX, LOG_S, TAU, tables_from_vector, to_throw  # noqa: E402

PULL_MAX = 12.0     # px; a belief never entertains a pull beyond ~10.5 mm per axis
TAU_MIN = 0.02      # heavy-tailed particles stay distinguishable from the Gaussian edge
DIMS = {False: [0, 1, 2, 4, 5], True: [0, 1, 2, 3, 4, 5]}   # free dimensions per family
SHAPE_DIMS = {False: [0, 1, 2], True: [0, 1, 2, 3]}          # what the surrogate sees


def clip_theta(theta):
    """Keep particles inside the region the surrogate was built for."""
    th = theta.copy()
    th[:, 0] = np.clip(th[:, 0], *LOG_S)
    e = np.hypot(th[:, 1], th[:, 2])
    scale = np.where(e > E_MAX, E_MAX / np.maximum(e, 1e-12), 1.0)
    th[:, 1:3] *= scale[:, None]
    heavy = th[:, 3] > 0
    th[heavy, 3] = np.clip(th[heavy, 3], TAU_MIN, TAU[1])
    th[:, 4:6] = np.clip(th[:, 4:6], -PULL_MAX, PULL_MAX)
    return th


class ParticleBelief:
    """
    A weighted cloud of throws, half Gaussian (tau = 0 exactly) and half
    heavy-tailed, so the belief can put real weight on either. Updated exactly
    after every dart; resampled and moved (Liu and West's shrinkage kernel, per
    family) when the effective sample size halves.
    """

    def __init__(self, stated_mm, rng, n=512, size_spread=1.4, shape_sd=0.2,
                 pull_sd_mm=4.0, heavy_shift=None, mm_per_pixel=None, delta=0.95,
                 learn_shape=True, learn_pull=True):
        """
        learn_shape / learn_pull = False pin the shape round / the pull at zero,
        leaving a belief over size and tail weight alone: the continuous
        counterpart of notebook 27's wide grid.
        """
        self.rng = rng
        drop = ([] if learn_shape else [1, 2]) + ([] if learn_pull else [4, 5])
        self.dims = {f: [d for d in DIMS[f] if d not in drop] for f in DIMS}
        self.shape_dims = {f: [d for d in SHAPE_DIMS[f] if d not in drop] for f in SHAPE_DIMS}
        h = n // 2
        theta = np.zeros((n, 6))
        theta[:, 0] = np.log(stated_mm) + np.log(size_spread) * rng.standard_normal(n)
        theta[:, 1:3] = shape_sd * rng.standard_normal((n, 2))
        theta[h:, 3] = rng.uniform(0.05, TAU[1], n - h)
        if heavy_shift is not None:   # a t of the same standard has a smaller scale
            theta[h:, 0] += heavy_shift(theta[h:, 3])
        theta[:, 4:6] = (pull_sd_mm / mm_per_pixel) * rng.standard_normal((n, 2))
        theta[:, drop] = 0.0
        self.theta = clip_theta(theta)
        self.logw = np.zeros(n)
        self.a = (3 * delta - 1) / (2 * delta)     # Liu-West shrinkage
        self.resamples = 0

    @property
    def w(self):
        w = np.exp(self.logw - self.logw.max())
        return w / w.sum()

    def ess(self):
        w = self.w
        return 1.0 / (w * w).sum()

    def update(self, lik):
        self.logw += np.log(lik)
        self.logw -= self.logw.max()
        if self.ess() < 0.5 * len(self.logw):
            self._resample_move()

    def _resample_move(self):
        w, n = self.w, len(self.logw)
        heavy = self.theta[:, 3] > 0
        moments = {}
        for fam in (False, True):
            m = heavy == fam
            if w[m].sum() > 0:
                moments[fam] = self._moments(self.theta[m][:, self.dims[fam]], w[m] / w[m].sum())
        u = (self.rng.random() + np.arange(n)) / n
        idx = np.minimum(np.searchsorted(np.cumsum(w), u), n - 1)
        th = self.theta[idx].copy()
        for fam, (mu, C) in moments.items():
            m = (th[:, 3] > 0) == fam
            d = self.dims[fam]
            L = np.linalg.cholesky(C + 1e-9 * np.eye(len(d)))
            z = self.rng.standard_normal((m.sum(), len(d))) @ L.T
            th[np.ix_(m, d)] = self.a * th[np.ix_(m, d)] + (1 - self.a) * mu + np.sqrt(1 - self.a ** 2) * z
        self.theta = clip_theta(th)
        self.logw = np.zeros(n)
        self.resamples += 1

    @staticmethod
    def _moments(x, w):
        mu = w @ x
        dx = x - mu
        return mu, (w[:, None] * dx).T @ dx

    def families(self):
        """Per family: weight, and the mean and covariance of what the surrogate sees."""
        w = self.w
        heavy = self.theta[:, 3] > 0
        out = {}
        for fam in (False, True):
            m = heavy == fam
            W = float(w[m].sum())
            if W <= 0:
                continue
            mu, C = self._moments(self.theta[m][:, self.shape_dims[fam]], w[m] / W)
            out[fam] = (W, mu, C)
        return out

    def pull(self):
        return self.w @ self.theta[:, 4:6]

    def pull_moments(self):
        return self._moments(self.theta[:, 4:6], self.w)

    def summary(self):
        w, th = self.w, self.theta
        heavy = th[:, 3] > 0
        e = np.hypot(th[:, 1], th[:, 2])
        return dict(size_mm=float(np.exp(w @ th[:, 0])), heavy_prob=float(w[heavy].sum()),
                    tau_mean=float(w[heavy] @ th[heavy, 3] / max(w[heavy].sum(), 1e-300)),
                    ratio=float(np.exp(w @ e)), e1=float(w @ th[:, 1]), e2=float(w @ th[:, 2]),
                    pull_row=float(w @ th[:, 4]), pull_col=float(w @ th[:, 5]),
                    size_sd=float(np.sqrt(w @ (th[:, 0] - w @ th[:, 0]) ** 2)),
                    ess=float(self.ess()))


def gaussian_kl(m1, C1, m0, C0):
    """KL( N(m1, C1) || N(m0, C0) )."""
    k = len(m1)
    # a family that has collapsed onto a few identical particles has a singular
    # covariance; a small ridge keeps the comparison finite
    C0 = C0 + 1e-6 * np.eye(k)
    C1 = C1 + 1e-6 * np.eye(k)
    C0i = np.linalg.inv(C0)
    d = m0 - m1
    _, ld0 = np.linalg.slogdet(C0)
    _, ld1 = np.linalg.slogdet(C1)
    return 0.5 * (np.trace(C0i @ C1) + d @ C0i @ d - k + ld0 - ld1)


# --------------------------------------------------------------------------
# Route 2: exact outcome probabilities at sigma points, surrogate values
# --------------------------------------------------------------------------


def sigma_points(mu, C, kappa=1.0):
    """Unscented-transform points and weights for N(mu, C): 2k + 1 of them."""
    k = len(mu)
    L = np.linalg.cholesky(C + 1e-10 * np.eye(k))
    r = np.sqrt(k + kappa)
    pts = [mu] + [mu + r * L[:, i] for i in range(k)] + [mu - r * L[:, i] for i in range(k)]
    w = np.r_[kappa / (k + kappa), np.full(2 * k, 0.5 / (k + kappa))]
    return np.array(pts), w


def to_u(shape_point, heavy, dims=None):
    """
    A point in a family's free shape dimensions `dims` (default: all of them)
    as the surrogate's (log s, e1, e2, tau), clipped to its region.
    """
    dims = SHAPE_DIMS[bool(heavy)] if dims is None else dims
    u = np.zeros(4)
    u[dims] = shape_point
    if not heavy:
        u[3] = 0.0
    th = np.zeros((1, 6))
    th[0, :4] = u
    if heavy:
        th[0, 3] = max(u[3], TAU_MIN)
    return clip_theta(th)[0, :4]


class Stack:
    """
    A few throws on the shared aiming grid, exact outcome probabilities and
    surrogate values, in the layout darts.adaptive.ModelSet.q reads.
    """

    def __init__(self, om, sur, mask, shapes, U, pull_px, weights=None, pull_cov_px=None):
        from darts.adaptive import ModelSet
        self.U, self.pull = np.atleast_2d(U), np.asarray(pull_px, dtype=np.float64)
        Ps, CPs = zip(*[om.tables(*to_throw(u), pull_px=self.pull, pull_cov_px=pull_cov_px)
                        for u in self.U])
        Vs = sur.predict(self.U)
        tabs = [tables_from_vector(v, mask, shapes) for v in Vs]
        m = ModelSet.__new__(ModelSet)
        m.S, m.points = om.S, om.points
        m.P, m.CP = np.stack(Ps), np.stack(CPs)
        for t in ("V1", "V2tab", "V3tab", "V2low", "V3low"):
            setattr(m, t, np.stack([tb[t] for tb in tabs]))
        m.u2, m.u3 = shapes["u2"], shapes["u3"]
        m.K, m.n = m.P.shape[:2]
        m._co_col = {int(om.S[c]): int(c) for c in om.co_cols}
        self.models = m
        self.weights = np.full(m.K, 1.0 / m.K) if weights is None else np.asarray(weights)

    def qbar(self, u, d, s):
        return self.weights @ self.models.q(u, d, s)

    def aim(self, u, d, s):
        return int(np.argmin(self.qbar(u, d, s)))


class Route2:
    """
    Builds a Stack from a belief and decides when to rebuild it: at the start of
    a visit, if a family's weight has moved by more than `dw`, or a family's
    Gaussian summary or the pull's has moved by more than `kl` nats.

    The pull is not given sigma points. Values do not depend on it, so averaging
    an aim's value over the pull's posterior is the same as pricing it with the
    throw's density blurred by that posterior (OutcomeModel.tables), which costs
    nothing extra. Plug-in uses the mean pull alone.
    """

    def __init__(self, om, sur, mask, shapes, kappa=1.0, min_family=0.01, kl=0.25, dw=0.1):
        self.om, self.sur, self.mask, self.shapes = om, sur, mask, shapes
        self.kappa, self.min_family, self.kl, self.dw = kappa, min_family, kl, dw
        self.builds, self.build_seconds = 0, 0.0
        self._last, self.stack = None, None

    def _moved(self, fams, pull):
        if self._last is None:
            return True
        old, old_pull = self._last
        if gaussian_kl(pull[0], pull[1], old_pull[0], old_pull[1]) > self.kl:
            return True
        for fam in (False, True):
            W = fams.get(fam, (0.0,))[0]
            W0 = old.get(fam, (0.0,))[0]
            if abs(W - W0) > self.dw:
                return True
            if W > self.min_family and fam in old and gaussian_kl(fams[fam][1], fams[fam][2], old[fam][1], old[fam][2]) > self.kl:
                return True
        return False

    def maybe_build(self, belief, mode="bayes"):
        fams = belief.families()
        pull = belief.pull_moments()
        if not self._moved(fams, pull):
            return False
        t0 = time.perf_counter()
        U, W = [], []
        if mode == "bayes":
            for fam, (Wf, mu, C) in fams.items():
                if Wf < self.min_family:
                    continue
                pts, w = sigma_points(mu, C, self.kappa)
                U += [to_u(p, fam, belief.shape_dims[fam]) for p in pts]
                W += list(Wf * w)
        else:   # plug-in: the posterior mean of the more probable family
            fam = max(fams, key=lambda f: fams[f][0])
            U, W = [to_u(fams[fam][1], fam, belief.shape_dims[fam])], [1.0]
        W = np.array(W) / np.sum(W)
        self.stack = Stack(self.om, self.sur, self.mask, self.shapes, np.array(U), pull[0], W,
                           pull_cov_px=pull[1] if mode == "bayes" else None)
        self._last = (fams, pull)
        self.builds += 1
        self.build_seconds += time.perf_counter() - t0
        return True


# --------------------------------------------------------------------------
# Playing a session with a continuous belief
# --------------------------------------------------------------------------

CONTINUOUS_RULES = ("cont_bayes", "cont_bayes_size", "cont_plugin", "cont_ts_leg")


def play_continuous(rule, om, sur, mask, shapes, truth, stated_mm, n_legs, seed,
                    heavy_shift=None, n_particles=512, lik=None, max_visits=300):
    """
    Play n_legs legs of 501 with a continuous-belief rule, carrying the belief
    across legs. Mirrors darts.adaptive.play_session: the darts come from the
    stream seeded [seed, 0], so these rules face the same random numbers as the
    grid rules of the same session, and the loss is measured identically.

    rule: "cont_bayes"   Route 2: sigma points of each family, weighted
          "cont_bayes_size"  the same, with a belief over size and tail only
          "cont_plugin"  the posterior mean of the more probable family
          "cont_ts_leg"  Thompson sampling: one particle per leg, its own best aims
    """
    throw_rng = np.random.default_rng([seed, 0])
    rule_rng = np.random.default_rng([seed, 1])
    full = rule != "cont_bayes_size"
    belief = ParticleBelief(stated_mm, np.random.default_rng([seed, 2]), n=n_particles,
                            heavy_shift=heavy_shift, mm_per_pixel=om.mm_per_pixel,
                            learn_shape=full, learn_pull=full)
    lik = lik or PixelLikelihood(om)
    r2 = Route2(om, sur, mask, shapes)
    rows = []
    for leg in range(n_legs):
        u = s = 501
        d, visits, darts, loss, wrong, t_rule, t_update = 1, 1, 0, 0.0, 0, 0.0, 0.0
        if rule == "cont_ts_leg":
            t0 = time.perf_counter()
            i = int(rule_rng.choice(len(belief.logw), p=belief.w))
            th = belief.theta[i]
            heavy = bool(th[3] > 0)
            stack = Stack(om, sur, mask, shapes, [to_u(th[SHAPE_DIMS[heavy]], heavy)], th[4:6])
            r2.builds += 1
            t_rule += time.perf_counter() - t0
        while True:
            t0 = time.perf_counter()
            if rule != "cont_ts_leg":
                if d == 1:
                    r2.maybe_build(belief, "plugin" if rule == "cont_plugin" else "bayes")
                stack = r2.stack
            a = stack.aim(u, d, s)
            t_rule += time.perf_counter() - t0
            qt = truth.q(u, d, s, [0])[0]
            best = qt.min()
            loss += qt[a] - best
            wrong += qt[a] - best > 1e-9
            j, dbl = truth.sample(0, a, throw_rng)
            darts += 1
            t0 = time.perf_counter()
            belief.update(lik(a, j, dbl, belief.theta))
            t_update += time.perf_counter() - t0
            t = int(truth.S[j])
            if t == u and dbl:
                break
            if t <= u - 2:
                u -= t
                if d == 3:
                    s, d, visits = u, 1, visits + 1
                else:
                    d += 1
            else:
                u, d, visits = s, 1, visits + 1
            if visits > max_visits:
                break
        rows.append(dict(leg=leg + 1, loss=loss, visits=visits, darts=darts, wrong=wrong,
                         rule_seconds=t_rule, update_seconds=t_update, builds=r2.builds,
                         resamples=belief.resamples, **belief.summary()))
    return rows


def truth_model(om, u, pull_px=(0, 0)):
    """An exactly solved true throw (surrogate coordinates u, whole-pixel pull) as a one-model ModelSet."""
    from darts.adaptive import ModelSet
    from darts.mdp_3turn import ThreeDartMDP
    tr = om.transitions(*to_throw(u), pull_px=pull_px)
    m = ThreeDartMDP(tr["probs"], tr["checkout_probs"], tr["allowed_scores"], 501,
                     dart_cost=0.0, turn_cost=1.0).solve()
    return ModelSet([(tr, m)])
