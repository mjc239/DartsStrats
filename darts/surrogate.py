"""
A surrogate for the solved game: values for any throw, without solving it.

Every decision in this project reads

    Q_theta(x, a) = c(x) + sum_o P_theta(o | a) V_theta(x'(x, o)),

and of the two theta-dependent pieces, the value tables V_theta are the
expensive one: an MDP solve of several seconds per throw. They are also small
(about 16,000 reachable entries) and smooth in theta. So this module learns
theta -> V_theta from a set of exact solves, and leaves P_theta to the physics
(darts.transitions), which is exact for any throw.

**The throw** is four numbers, u = (log s, e1, e2, tau):

* s, the size: the geometric mean of the throw's two axis spreads, in mm
  (for a Student-t, of its scale matrix);
* (e1, e2) = log(major / minor) * (cos 2 phi, sin 2 phi), the shape and its
  lean phi (notebook 25's coordinates, with no degenerate point at a round group);
* tau = 1 / nu, the tail weight: 0 is a Gaussian, 0.44 a Student-t with nu = 2.27.

A pull b is not a parameter: aiming at a with pull b lands where aiming at a + b
would land without one, so Q_{Sigma,b}(x, a) = Q_{Sigma,0}(x, a + b) exactly
(notebook 13). The surrogate covers everything else.

**Compress, then regress.** The value tables of the design throws are stacked
into a matrix, centred, and compressed by their principal components; each
component's score is then a smooth function of u, fitted by a Gaussian process
with one length scale per input. A prediction is the mean table plus the
predicted scores times the components, and it carries an uncertainty: the
processes' predictive variances pushed through the components, plus the
per-entry variance the kept components leave unexplained in the design.
"""

import numpy as np

from darts.adaptive import solve_model
from darts.throw_shape import rotated_sigma

# The region the surrogate is built for.
LOG_S = (np.log(5.0), np.log(36.0))   # size, mm
E_MAX = np.log(1.8)                   # shape: up to a 1.8 : 1 group, at any lean
TAU = (0.0, 0.44)                     # tail weight 1/nu: Gaussian to nu = 2.27
NAMES = ["log_size", "e1", "e2", "tau"]
TABLES = ["V1", "V2tab", "V3tab", "V2low", "V3low"]


def to_throw(u):
    """(log s, e1, e2, tau) -> (Sigma_mm in (x, y) order, nu or None)."""
    log_s, e1, e2, tau = map(float, u)
    s = np.exp(log_s)
    e = float(np.hypot(e1, e2))
    phi = 0.5 * np.arctan2(e2, e1) if e > 0 else 0.0
    Sigma = rotated_sigma(s * np.exp(e / 2), s * np.exp(-e / 2), np.degrees(phi))
    return Sigma, (None if tau <= 1e-9 else 1.0 / tau)


def from_throw(Sigma, nu=None):
    """Inverse of to_throw."""
    w, V = np.linalg.eigh(np.asarray(Sigma, dtype=float))
    minor, major = np.sqrt(w)
    phi = np.arctan2(V[1, 1], V[0, 1])
    e = np.log(major / minor)
    return np.array([np.log(np.sqrt(major * minor)), e * np.cos(2 * phi),
                     e * np.sin(2 * phi), 0.0 if nu is None else 1.0 / nu])


def to_unit(U):
    """Inputs scaled to roughly [0, 1] for the regression."""
    U = np.atleast_2d(U)
    return np.c_[(U[:, 0] - LOG_S[0]) / (LOG_S[1] - LOG_S[0]),
                 (U[:, 1] + E_MAX) / (2 * E_MAX), (U[:, 2] + E_MAX) / (2 * E_MAX),
                 (U[:, 3] - TAU[0]) / (TAU[1] - TAU[0])]


def design(n, seed=0, gaussian_share=0.125):
    """
    A space-filling design over the region: a scrambled Sobol sequence for the
    size, the shape (uniform over the disc of radius E_MAX) and the tail, with a
    share of the points (every 8th by default) put exactly on tau = 0 so the
    Gaussian edge is pinned.
    """
    from scipy.stats import qmc
    q = qmc.Sobol(d=4, scramble=True, seed=seed).random(n)
    r = E_MAX * np.sqrt(q[:, 1])
    ang = 2 * np.pi * q[:, 2]
    tau = TAU[0] + (TAU[1] - TAU[0]) * q[:, 3]
    # every k-th point Gaussian, so any prefix of the design keeps the same share
    tau[:: max(1, int(round(1 / gaussian_share)))] = 0.0
    return np.c_[LOG_S[0] + (LOG_S[1] - LOG_S[0]) * q[:, 0], r * np.cos(ang), r * np.sin(ang), tau]


def solve_throw(u):
    """Exact transitions and solve for one throw on the shared aiming grid."""
    Sigma, nu = to_throw(u)
    return solve_model(Sigma_mm=Sigma, nu=nu, throw_away=True)


def value_mask(m):
    """Which entries of the solver's value tables are reachable states."""
    return {t: np.isfinite(getattr(m, t)) for t in TABLES}


def value_vector(m, mask):
    """The reachable value-table entries, as positive expected visits, in one vector."""
    return np.concatenate([-getattr(m, t)[mask[t]] for t in TABLES])


def tables_from_vector(v, mask, shapes):
    """Inverse of value_vector: positive value tables with NaN where unreachable."""
    out, i = {}, 0
    for t in TABLES:
        arr = np.full(shapes[t], np.nan)
        k = int(mask[t].sum())
        arr[mask[t]] = v[i:i + k]
        i += k
        out[t] = arr
    out["V1"][0] = 0.0
    return out


class ValueSurrogate:
    """theta -> value tables, by principal components and a Gaussian process per component."""

    def __init__(self, n_components=40, restarts=2, seed=0, truncation="in-sample", folds=5):
        """
        truncation: how to estimate the per-entry variance the kept components
        cannot represent. "in-sample" (the default, notebook 28) uses the design's
        own residuals, which is optimistic, by more the fewer the throws: about
        right for a large space-filling design, too narrow for a small one or one
        chosen by active learning. "cv" uses out-of-fold residuals (components
        learned on the other folds), which gets 2-sd coverage right in every design
        notebook 30 tried; it over-covers at 1 sd because the errors are peaked and
        heavy-tailed, not because of the smaller folds. "loo" is the same with one
        fold per throw, at one SVD per throw, and is no different from 5 folds.
        """
        if truncation not in ("in-sample", "cv", "loo"):
            raise ValueError("truncation must be 'in-sample', 'cv' or 'loo'")
        self.k = n_components
        self.restarts = restarts
        self.seed = seed
        self.truncation = truncation
        self.folds = folds

    def fit(self, U, Y):
        """U: (n, 4) design inputs; Y: (n, p) value vectors from value_vector."""
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
        X = to_unit(U)
        self.mean_ = Y.mean(axis=0)
        Uc, sv, Vt = np.linalg.svd(Y - self.mean_, full_matrices=False)
        k = min(self.k, len(sv))
        self.components_ = Vt[:k]                       # (k, p), orthonormal rows
        self.explained_ = sv[:k] ** 2 / (sv ** 2).sum()
        Z = Uc[:, :k] * sv[:k]                          # (n, k) scores
        # what the kept components cannot represent, per entry: part of every prediction's error
        if self.truncation == "in-sample":
            self.truncation_var_ = ((Y - self.mean_ - Z @ self.components_) ** 2).mean(axis=0)
        else:
            self.truncation_var_ = self._cv_truncation(Y, k, len(Y) if self.truncation == "loo" else self.folds)
        self.gps_ = []
        for j in range(k):
            kern = (ConstantKernel(1.0, (1e-6, 1e6))
                    * Matern(length_scale=[0.5] * 4, length_scale_bounds=(1e-2, 1e2), nu=2.5)
                    + WhiteKernel(1e-6, (1e-12, 1e-1)))
            gp = GaussianProcessRegressor(kern, normalize_y=True, n_restarts_optimizer=self.restarts,
                                          random_state=self.seed + j)
            gp.fit(X, Z[:, j])
            self.gps_.append(gp)
        return self

    def _cv_truncation(self, Y, k, folds=None):
        """Per-entry mean squared residual of each throw projected on components learned without it."""
        folds = self.folds if folds is None else folds
        rng = np.random.default_rng(self.seed)
        fold = rng.permutation(len(Y)) % folds
        acc = np.zeros(Y.shape[1])
        for f in range(folds):
            tr, te = fold != f, fold == f
            mu = Y[tr].mean(axis=0)
            _, _, W = np.linalg.svd(Y[tr] - mu, full_matrices=False)
            W = W[:k]
            R = Y[te] - mu
            acc += ((R - (R @ W.T) @ W) ** 2).sum(axis=0)
        return acc / len(Y)

    def predict(self, U, return_std=False):
        """Predicted value vectors (n, p), and optionally their standard deviations."""
        X = to_unit(U)
        mus, sds = [], []
        for gp in self.gps_:
            mu, sd = gp.predict(X, return_std=True)
            mus.append(mu)
            sds.append(sd)
        Z = np.stack(mus, axis=1)
        Yhat = self.mean_ + Z @ self.components_
        if not return_std:
            return Yhat
        S = np.stack(sds, axis=1)
        return Yhat, np.sqrt((S ** 2) @ (self.components_ ** 2) + self.truncation_var_)


def with_values(models, tables):
    """A copy of a one-throw ModelSet (darts.adaptive) with its value tables replaced."""
    import copy
    out = copy.copy(models)
    for t in TABLES:
        setattr(out, t, np.asarray(tables[t])[None])
    return out
