#!/usr/bin/env python
"""
What each habit of correcting after a miss costs, in visits per leg (notebook 32).

Five parts, all written to results/correction/:

  ability  the ordinary game at 26 spreads -> ability.csv. A Gaussian player who
           corrects is the ordinary game at a wider spread, so this and the closed
           forms in darts/correction.py price every Gaussian habit.
  habits   heavy-tailed (Student-t, nu = 2.25) and Gaussian players of three standards,
           five drifts, eight habits -> habits.csv. Each habit is priced twice: by the
           MDP, at the spread of landings that habit produces, and by playing legs
           with the pull drifting dart by dart.
  gains    the cost of every fixed gain, with and without ignoring wild darts, for a
           league player -> gains.csv (MDP price only).
  lockout  how often "ignore the wild ones" loses the pull for good -> lockout.csv
  measure  how well a session of known corrections pins down the drift
           -> measure.csv

    python scripts/aim_correction.py [--parts ability habits gains lockout measure] [--jobs 4]
"""
import argparse
import os
import sys
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "correction")

from darts import correction as C
from darts.dartboards import DARTBOARD_CONSTANTS
from darts.mdp_3turn import ThreeDartMDP
from darts.players import ABILITY_BANDS, BOARD_PIXELS, GAME_START
from darts.transitions import matched_scale, transition_arrays

NU = 2.25
STRIDE = 4
MM = 2 * DARTBOARD_CONSTANTS["DARTBOARD_RADIUS_MM"] / BOARD_PIXELS
BANDS = ("elite", "league", "pub")
RATIOS = (0.02, 0.05, 0.1, 0.2, 0.5)      # drift per dart / spread of the throw
SESSIONS, LEGS = 10000, 10
CUT = 3.0                                  # "wild" = beyond this many core widths


def solve(sigma, kernel=None):
    # one aiming grid for every row: the margin is fixed, not a share of sigma
    a = transition_arrays(BOARD_PIXELS, sigma, margin_mm=10.0, point_stride=STRIDE,
                          throw_away=True, kernel=kernel)
    m = ThreeDartMDP(a["probs"], a["checkout_probs"], a["allowed_scores"], GAME_START,
                     dart_cost=0.0, turn_cost=1.0).solve()
    return m, a


def priced(sigma, nu, drift, rule, **kw):
    """The MDP's price of a habit, the pull it leaves, and the solved game."""
    e, z = C.track(sigma, drift, rule, nu=nu, n=4000, T=300, burn=300, seed=1, **kw)
    m, a = solve(sigma, C.landing_kernel(sigma, nu, e, MM, BOARD_PIXELS))
    acf = (z[:, 1:] * z[:, :-1]).mean() / (z ** 2).mean()
    small = np.hypot(z[:, :-1, 0], z[:, :-1, 1]) < 2 * sigma
    x, y = z[:, :-1][small], z[:, 1:][small]
    acf_small = (x * y).sum(-1).mean() / np.sqrt((x ** 2).sum(-1).mean() * (y ** 2).sum(-1).mean())
    r = np.hypot(e[..., 0], e[..., 1])
    return dict(mdp=-m.V1[GAME_START], pull_rms=np.sqrt((e ** 2).mean()), pull_median=np.median(r),
                pull_p95=np.quantile(r, 0.95), acf1=acf, acf1_small=acf_small), m, a


def ability_row(sigma):
    m, _ = solve(sigma)
    return dict(sigma=sigma, visits=-m.V1[GAME_START])


def habit_row(job):
    band, tail, ratio, habit = job
    nu = NU if tail == "heavy" else np.inf
    sigma = matched_scale(ABILITY_BANDS[band], NU) if tail == "heavy" else ABILITY_BANDS[band]
    drift = ratio * sigma
    K = C.kalman_steady(sigma, drift)[1]
    rule, kw = {
        "oracle": ("oracle", {}),
        "bayes": ("bayes", {}),
        "kalman": ("bayes", dict(believed=dict(nu=np.inf))),
        "ignore-wild": ("ignore-wild", dict(gain=K, cut=CUT * sigma)),
        "one-wild": ("one-wild", dict(gain=K, cut=CUT * sigma)),
        "10%": ("fixed", dict(gain=0.1)),
        "30%": ("fixed", dict(gain=0.3)),
        "full": ("fixed", dict(gain=1.0)),
    }[habit]
    row, m, a = priced(sigma, nu, drift, rule, **kw)
    v = C.play_sessions(m, a, sigma, drift, rule, nu=nu, sessions=SESSIONS, legs=LEGS, seed=7, **kw)
    s = v.mean(axis=1)
    return dict(band=band, tail=tail, ratio=ratio, habit=habit, sigma=sigma, drift=drift, gain=K,
                played=s.mean(), se=s.std() / np.sqrt(len(s)), **row)


def gain_row(job):
    ratio, cut, gain = job
    sigma = matched_scale(ABILITY_BANDS["league"], NU)
    rule = "fixed" if np.isinf(cut) else "ignore-wild"
    row, _, _ = priced(sigma, NU, ratio * sigma, rule, gain=gain, cut=cut * sigma)
    return dict(ratio=ratio, cut=cut, gain=gain, **row)


def lockout_row(job):
    """Share of players whose pull has wandered beyond recovery after 2,000 darts."""
    ratio, habit = job
    kw = {} if habit == "bayes" else dict(gain=C.kalman_steady(1.0, ratio)[1], cut=CUT)
    e, _ = C.track(1.0, ratio, habit, nu=NU, n=1000, T=300, burn=2000, seed=5, **kw)
    r = np.hypot(e[..., 0], e[..., 1])
    return dict(ratio=ratio, habit=habit, pull_median=np.median(r), lost=np.mean(r.min(axis=1) > 5))


def measure_row(job):
    """Repeat a session of T darts at a true drift ratio; fit (sigma, drift) by grid MLE."""
    tail, ratio, T, n = job
    nu = NU if tail == "heavy" else np.inf
    grid = np.array([0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1, 0.14, 0.2, 0.3, 0.4, 0.5, 0.7])
    sig = np.exp(np.linspace(np.log(0.75), np.log(1.33), 9))
    # an uncorrected pull starting anywhere within a spread or so
    _, z = C.track(1.0, ratio, "never", nu=nu, n=n, T=T, burn=0, seed=11)
    z = z + np.random.default_rng(3).normal(size=(n, 1, 2))
    ll = np.stack([_ratio_loglik(z, sig, g, nu) for g in grid], axis=2)
    prof = ll.max(axis=1)
    hat = grid[prof.argmax(axis=1)]
    inside = prof > prof.max(axis=1, keepdims=True) - 1.92
    lo = np.array([grid[i].min() for i in inside])
    hi = np.array([grid[i].max() for i in inside])
    return dict(tail=tail, ratio=ratio, darts=T, sessions=n, estimate_median=np.median(hat),
                estimate_q10=np.quantile(hat, 0.1), estimate_q90=np.quantile(hat, 0.9),
                interval_low=np.median(lo), interval_high=np.median(hi),
                coverage=np.mean((lo <= ratio) & (ratio <= hi)), drift_detected=np.mean(lo > 0))


def _ratio_loglik(z, sig, g, nu):
    m = np.zeros_like(z)
    return np.stack([C.drift_loglik(z, m, np.array([s]), np.array([g * s]), nu)[:, 0, 0] for s in sig], axis=1)


def main():
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["ability", "habits", "gains", "lockout", "measure"])
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    habits = ("oracle", "bayes", "kalman", "ignore-wild", "one-wild", "10%", "30%", "full")
    jobs = {
        "ability": (ability_row, list(np.round(np.geomspace(5, 100, 26), 3))),
        "habits": (habit_row, [(b, "heavy", r, h) for b in BANDS for r in RATIOS for h in habits
                                if (r, h) != (0.5, "ignore-wild")]   # has no steady state: see lockout
                   + [(b, "gaussian", r, h) for b in BANDS for r in (0.05, 0.2) for h in ("oracle", "bayes", "full")]),
        "gains": (gain_row, [(r, c, g) for r in (0.05, 0.2) for c in (CUT, np.inf)
                             for g in (0.01, 0.02, 0.035, 0.05, 0.08, 0.12, 0.2, 0.35)]),
        "lockout": (lockout_row, [(r, h) for r in RATIOS for h in ("bayes", "ignore-wild", "one-wild")]),
        "measure": (measure_row, [(t, r, T, 150) for t in ("gaussian", "heavy") for T in (200, 500, 1000)
                                  for r in (0.0, 0.02, 0.05, 0.1, 0.2)]),
    }
    with mp.get_context("spawn").Pool(args.jobs) as pool:
        for part in args.parts:
            t0 = time.perf_counter()
            fn, todo = jobs[part]
            rows = []
            for row in pool.imap(fn, todo):
                rows.append(row)
                df = pd.DataFrame(rows)
                df.to_csv(os.path.join(OUT, f"{part}.csv"), index=False, float_format="%.6g")
                if len(rows) % 10 == 0:
                    print(f"  {part} {len(rows)}/{len(todo)}, {time.perf_counter() - t0:.0f} s", flush=True)
            print(f"{part}: {len(df)} rows in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
