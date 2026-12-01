#!/usr/bin/env python
"""
Notebook 29's experiment: notebook 27 again, with a continuous belief.

The belief is a particle cloud over size, shape, lean, tail weight and pull
(darts.continuous); decisions use exact outcome probabilities at sigma points of
the belief and the notebook 28 surrogate's values ("route 2"). It is compared
with notebook 27's grid rules and the oracle, on players the grid cannot
describe: heavy-tailed, tall, leaning, pulled, all of those at once, and one who
misjudges their standard. Every rule in a session faces the same random darts.

Writes:
    results/continuous/legs.csv.gz   one row per scenario x rule x session x leg
    results/continuous/manifest.json settings, truths and timings

Usage:
    python scripts/continuous_experiment.py --pilot          # one short session each, timed
    python scripts/continuous_experiment.py --sessions 16 --legs 8
"""
import os

# one thread per worker: the pool supplies the parallelism (see build_surrogate.py)
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import argparse
import json
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore", message=".*close to the specified (upper|lower) bound.*")

from darts.adaptive import ModelSet, lognormal_prior, play_session
from darts.continuous import (CONTINUOUS_RULES, OutcomeModel, PixelLikelihood,
                              play_continuous, truth_model)
from darts.mdp_3turn import ThreeDartMDP
from darts.surrogate import TABLES, TAU, ValueSurrogate, from_throw
from darts.throw_shape import rotated_sigma
from darts.transitions import matched_scale

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(ROOT, "results", "continuous")

# notebook 27's belief grid, for its rules
GRID = np.unique(np.round(np.r_[np.geomspace(5.0, 36.0, 20), 10.0, 16.0, 28.0], 3))
NU_GRID = 2.25


def _ellipse(size, ratio, lean_deg):
    return rotated_sigma(size * np.sqrt(ratio), size / np.sqrt(ratio), lean_deg)


# True throws: (Sigma_mm or sigma, nu, pull in whole pixels (rows, cols)). 1 px = 0.88 mm.
TRUTHS = {
    "round 15 mm": dict(sigma=15.0),
    "heavy-tailed 15 mm (nu 2.3)": dict(sigma=15.0, nu=2.3),
    "tall 15 mm (1.5 : 1)": dict(Sigma=np.diag([15.0 ** 2 / 1.5, 15.0 ** 2 * 1.5]).tolist()),
    "leaning 9 mm (1.6 : 1 at 45 degrees)": dict(Sigma=_ellipse(9.0, 1.6, 45).tolist()),
    "round 9 mm, pulled 3.2 mm": dict(sigma=9.0, pull=[3, -2]),
    "awkward: 13 mm scale, 1.5 : 1 at 70 degrees, nu 3.3, pulled 3.2 mm":
        dict(Sigma=_ellipse(13.0, 1.5, 70).tolist(), nu=1 / 0.3, pull=[-2, 3]),
    "round 20 mm": dict(sigma=20.0),
}

SCENARIOS = [
    ("league, says league", "round 15 mm", 16.0),
    ("heavy-tailed league, says league", "heavy-tailed 15 mm (nu 2.3)", 16.0),
    ("tall league, says league", "tall 15 mm (1.5 : 1)", 16.0),
    ("leaning county, says county", "leaning 9 mm (1.6 : 1 at 45 degrees)", 10.0),
    ("pulled county, says county", "round 9 mm, pulled 3.2 mm", 10.0),
    ("awkward league, says league", "awkward: 13 mm scale, 1.5 : 1 at 70 degrees, nu 3.3, pulled 3.2 mm", 16.0),
    ("club, says county", "round 20 mm", 10.0),
]

GRID_RULES = ["oracle", "fixed", "grid_bayes", "grid_bwide"]
RULES = GRID_RULES + list(CONTINUOUS_RULES)

# globals, built in the parent and shared with the workers by fork
OM, OM_FAST, LIK, SUR, MASK, SHAPES = None, None, None, None, None, None
MODELS, MODELS_WIDE, TRUTH_SETS, SHIFTS = None, None, {}, {}


def truth_u(spec):
    """A true throw in the surrogate's coordinates (a t is matched to its standard's average)."""
    nu = spec.get("nu")
    if "sigma" in spec:
        s = spec["sigma"] if nu is None else matched_scale(spec["sigma"], nu)
        return from_throw(s * s * np.eye(2), nu)
    return from_throw(np.array(spec["Sigma"]), nu)


def _solve_grid(args):
    sigma, nu = args
    s = sigma if nu is None else matched_scale(sigma, nu)
    tr = OM.transitions(s * s * np.eye(2), nu)
    m = ThreeDartMDP(tr["probs"], tr["checkout_probs"], tr["allowed_scores"], 501,
                     dart_cost=0.0, turn_cost=1.0).solve()
    return tr, m


def _solve_truth(name):
    spec = TRUTHS[name]
    return name, truth_model(OM, truth_u(spec), spec.get("pull", (0, 0)))


def _shift_table(stated):
    """log(t scale / Gaussian sigma) at equal three-dart average, over the prior's tau range."""
    taus = np.linspace(0.05, TAU[1], 8)
    return stated, taus, np.log([matched_scale(stated, 1 / t) / stated for t in taus])


def build(jobs):
    global OM, OM_FAST, LIK, SUR, MASK, SHAPES, MODELS, MODELS_WIDE
    t0 = time.perf_counter()
    OM = OutcomeModel()                 # double precision: the truths and the grid
    with Pool(jobs) as pool:
        grid = pool.map_async(_solve_grid, [(float(s), None) for s in GRID] + [(float(s), NU_GRID) for s in GRID],
                              chunksize=1)
        truths = pool.map_async(_solve_truth, list(TRUTHS), chunksize=1)
        shifts = pool.map_async(_shift_table, sorted({st for _, _, st in SCENARIOS}), chunksize=1)
        # meanwhile, in the parent: the surrogate (notebook 28's design and settings)
        z = np.load(os.path.join(ROOT, "results", "surrogate", "solves.npz"))
        man = json.load(open(os.path.join(ROOT, "results", "surrogate", "manifest.json")))
        MASK = {t: z[f"mask_{t}"] for t in TABLES}
        SHAPES = {t: tuple(man["shapes"][t]) for t in TABLES}
        SUR = ValueSurrogate(40).fit(z["U_train"], z["Y_train"].astype(np.float64))
        solved = grid.get()
        TRUTH_SETS.update(dict(truths.get()))
        for stated, taus, logr in shifts.get():
            SHIFTS[stated] = (taus, logr)
    k = len(GRID)
    MODELS = ModelSet(solved[:k], labels=[f"{s:g}" for s in GRID])
    MODELS_WIDE = ModelSet(solved, labels=[f"{s:g}" for s in GRID] + [f"t{s:g}" for s in GRID])
    any_truth = next(iter(TRUTH_SETS.values()))
    SHAPES.update(u2=any_truth.u2, u3=any_truth.u3)
    OM_FAST = OutcomeModel(single=True)  # single precision: the belief's own sigma points
    LIK = PixelLikelihood(OM)
    return time.perf_counter() - t0


def run_one(task):
    i, rule, session, n_legs = task
    name, truth, stated = SCENARIOS[i]
    seed = 10_000 * (i + 1) + session
    fixed_k = int(np.argmin(np.abs(GRID - stated)))
    t0 = time.perf_counter()
    if rule in CONTINUOUS_RULES:
        taus, logr = SHIFTS[stated]
        rows = play_continuous(rule, OM_FAST, SUR, MASK, SHAPES, TRUTH_SETS[truth], stated, n_legs,
                               seed, heavy_shift=lambda t: np.interp(t, taus, logr), lik=LIK)
    elif rule == "grid_bwide":
        prior = np.r_[lognormal_prior(GRID, stated), lognormal_prior(GRID, stated)] / 2
        rows = play_session("bayes", MODELS_WIDE, np.r_[GRID, GRID], prior, fixed_k,
                            TRUTH_SETS[truth], n_legs, seed=seed)
    else:
        r = {"grid_bayes": "bayes"}.get(rule, rule)
        rows = play_session(r, MODELS, GRID, lognormal_prior(GRID, stated), fixed_k,
                            TRUTH_SETS[truth], n_legs, seed=seed)
    for r in rows:
        r.update(scenario=name, truth=truth, stated=stated, rule=rule, session=session)
    return rows, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=16)
    ap.add_argument("--legs", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--pilot", action="store_true", help="one session of every scenario x rule, timed")
    args = ap.parse_args()

    secs = build(args.jobs)
    print(f"built the grid ({2 * len(GRID)} solves), {len(TRUTH_SETS)} truths and the surrogate "
          f"in {secs:.0f}s", flush=True)
    n_sessions = 1 if args.pilot else args.sessions
    # the slow rules first, so the pool is not left waiting on them at the end
    tasks = [(i, r, s, args.legs) for r in reversed(RULES) for i in range(len(SCENARIOS))
             for s in range(n_sessions)]
    t0 = time.perf_counter()
    out, cost = [], []
    with Pool(args.jobs) as pool:
        for k, (rows, sec) in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1)):
            out.extend(rows)
            cost.append((rows[0]["rule"], sec))
            if (k + 1) % max(1, len(tasks) // 20) == 0:
                print(f"  {k + 1}/{len(tasks)} sessions, {time.perf_counter() - t0:.0f}s", flush=True)
    elapsed = time.perf_counter() - t0

    import pandas as pd
    df = pd.DataFrame(out)
    if args.pilot:
        print(df.pivot_table(index="scenario", columns="rule", values="loss", aggfunc="sum")[RULES].round(3).to_string())
        c = pd.DataFrame(cost, columns=["rule", "seconds"]).groupby("rule").seconds.agg(["mean", "max"])
        print(c.round(1).to_string())
        print(f"pilot: {elapsed:.0f}s for {len(tasks)} sessions of {args.legs} legs")
        return
    os.makedirs(OUTDIR, exist_ok=True)
    df.sort_values(["scenario", "rule", "session", "leg"]).to_csv(os.path.join(OUTDIR, "legs.csv.gz"), index=False)
    manifest = dict(
        truths={k: {kk: vv for kk, vv in v.items()} for k, v in TRUTHS.items()},
        truth_u={k: [float(x) for x in truth_u(v)] for k, v in TRUTHS.items()},
        scenarios=[dict(name=n, truth=t, stated=s) for n, t, s in SCENARIOS],
        rules=RULES, sessions=args.sessions, legs=args.legs, grid_mm=[float(x) for x in GRID],
        grid_heavy_nu=NU_GRID, particles=512,
        prior="size lognormal around the stated standard (spread 1.4); shape e1, e2 ~ N(0, 0.2^2); "
              "half Gaussian, half tau ~ U(0.05, 0.44) with size matched to the stated average; "
              "pull ~ N(0, 4 mm) per axis",
        route2="unscented points (kappa 1) per family above 1% weight, priced with the throw density "
               "blurred by the pull's posterior; rebuilt at visit starts when a family weight moves > 0.1, "
               "or a family's or the pull's Gaussian summary moves > 0.25 nats",
        build_seconds=round(secs, 1), play_seconds=round(elapsed, 1))
    with open(os.path.join(OUTDIR, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"wrote {len(df)} rows to results/continuous/legs.csv.gz in {elapsed:.0f}s")


if __name__ == "__main__":
    main()
