#!/usr/bin/env python
"""
Notebook 28's data: exact solves for a value surrogate, and a held-out test of it.

1. Solves a space-filling design of throws (darts.surrogate.design) and stores
   their value tables.
2. Fits the surrogate (principal components + a Gaussian process per component)
   on all of them, and on smaller variants for comparison.
3. Solves an independent set of held-out throws and, for each, prices every
   variant's decisions under the exact model in 2,500 situations: the aim each
   variant's values would choose (with the exact outcome probabilities), costed
   by the exact values.

Writes:
    results/surrogate/solves.npz       design and held-out inputs and value vectors
    results/surrogate/test_metrics.csv one row per held-out throw x variant
    results/surrogate/manifest.json

scripts/surrogate_test_values.py then adds the held-out throws' exact value
vectors to solves.npz, for notebook 28's direct checks.

Usage:
    python scripts/build_surrogate.py --train 256 --test 48 --jobs 4
"""
import os
# one thread per worker: four workers each running multithreaded FFTs and linear
# algebra on four cores run about as fast as one (48 s a solve against 11 s)
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import argparse
import json
import sys
import time
from multiprocessing import Pool

import warnings

import numpy as np

warnings.filterwarnings("ignore", message=".*close to the specified (upper|lower) bound.*")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from darts.adaptive import ModelSet
from darts.surrogate import (TABLES, ValueSurrogate, design, solve_throw, tables_from_vector,
                             to_unit, value_mask, value_vector, with_values, LOG_S, E_MAX, TAU)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(ROOT, "results", "surrogate")

MASK = SHAPES = None
VARIANTS = {}      # name -> fitted ValueSurrogate, or the training set for nearest-neighbour
U_TRAIN = Y_TRAIN = None


def states(rng, n=2500):
    out = [(u, 1, u) for u in range(2, 502)]
    while len(out) < n:
        d = int(rng.integers(2, 4))
        u = int(rng.integers(2, 182))
        s = int(min(501, u + rng.integers(0, 60 * (d - 1) + 1)))
        out.append((u, d, s))
    return out


STATES = states(np.random.default_rng(0))


def solve_one(u):
    t0 = time.perf_counter()
    _, m = solve_throw(u)
    return value_vector(m, value_mask(m)), time.perf_counter() - t0, value_mask(m), \
        {t: getattr(m, t).shape for t in TABLES}


def test_one(task):
    i, u = task
    t0 = time.perf_counter()
    tr, m = solve_throw(u)
    solve_s = time.perf_counter() - t0
    exact = ModelSet([(tr, m)])
    y = value_vector(m, MASK)
    rows = []
    for name, model in VARIANTS.items():
        t1 = time.perf_counter()
        if name == "nearest solved throw":
            j = int(np.argmin(((to_unit(U_TRAIN) - to_unit(u)) ** 2).sum(axis=1)))
            yhat, sd = Y_TRAIN[j].astype(np.float64), None
        else:
            yhat, sd = model.predict(u[None], return_std=True)
            yhat, sd = yhat[0], sd[0]
        pred_s = time.perf_counter() - t1
        sur = with_values(exact, tables_from_vector(yhat, MASK, SHAPES))
        loss = []
        for (a, d, s) in STATES:
            q = exact.q(a, d, s)[0]
            qs = sur.q(a, d, s)[0]
            loss.append(q[int(np.argmin(qs))] - q.min())
        loss = np.array(loss)
        err = yhat - y
        row = dict(test=i, variant=name, log_size=u[0], e1=u[1], e2=u[2], tau=u[3],
                   v_err_max=float(np.abs(err).max()), v_err_mean=float(np.abs(err).mean()),
                   v501_err=float(err[int(MASK["V1"][:501].sum())]),
                   loss_mean=float(loss.mean()), loss_max=float(loss.max()),
                   loss_dart1_mean=float(loss[:500].mean()),
                   solve_seconds=solve_s, predict_seconds=pred_s)
        if sd is not None:
            z = err / np.maximum(sd, 1e-12)
            row.update(z_abs_median=float(np.median(np.abs(z))), within_2sd=float((np.abs(z) < 2).mean()),
                       sd_mean=float(sd.mean()))
        rows.append(row)
    return rows


def main():
    global MASK, SHAPES, U_TRAIN, Y_TRAIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=256)
    ap.add_argument("--test", type=int, default=48)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)

    U_TRAIN = design(args.train, seed=0)
    # held-out throws: independent of the design, uniform over the same region
    rng = np.random.default_rng(1)
    r = E_MAX * np.sqrt(rng.random(args.test))
    ang = 2 * np.pi * rng.random(args.test)
    tau = rng.uniform(*TAU, args.test)
    tau[::8] = 0.0
    U_TEST = np.c_[rng.uniform(*LOG_S, args.test), r * np.cos(ang), r * np.sin(ang), tau]

    t0 = time.perf_counter()
    with Pool(args.jobs) as pool:
        res = pool.map(solve_one, list(U_TRAIN), chunksize=1)
    MASK, SHAPES = res[0][2], res[0][3]
    Y_TRAIN = np.stack([r_[0] for r_ in res])
    solve_secs = np.array([r_[1] for r_ in res])
    print(f"solved {len(U_TRAIN)} design throws in {time.perf_counter() - t0:.0f}s "
          f"(median {np.median(solve_secs):.1f}s each); {Y_TRAIN.shape[1]} values per throw", flush=True)

    t0 = time.perf_counter()
    VARIANTS["surrogate, 256 throws, 40 components"] = ValueSurrogate(40).fit(U_TRAIN, Y_TRAIN)
    VARIANTS["surrogate, 256 throws, 20 components"] = ValueSurrogate(20).fit(U_TRAIN, Y_TRAIN)
    VARIANTS["surrogate, 128 throws, 40 components"] = ValueSurrogate(40).fit(U_TRAIN[:128], Y_TRAIN[:128])
    VARIANTS["surrogate, 64 throws, 40 components"] = ValueSurrogate(40).fit(U_TRAIN[:64], Y_TRAIN[:64])
    VARIANTS["nearest solved throw"] = None
    fit_s = time.perf_counter() - t0
    main_sur = VARIANTS["surrogate, 256 throws, 40 components"]
    print(f"fitted {len(VARIANTS) - 1} surrogates in {fit_s:.0f}s; top components explain "
          f"{100 * main_sur.explained_[:5].round(4)} % of the variance", flush=True)

    t0 = time.perf_counter()
    with Pool(args.jobs) as pool:
        out = pool.map(test_one, list(enumerate(U_TEST)), chunksize=1)
    rows = [r_ for rr in out for r_ in rr]
    print(f"tested {len(U_TEST)} held-out throws in {time.perf_counter() - t0:.0f}s", flush=True)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTDIR, "test_metrics.csv"), index=False)
    np.savez_compressed(os.path.join(OUTDIR, "solves.npz"), U_train=U_TRAIN,
                        Y_train=Y_TRAIN.astype(np.float32), U_test=U_TEST,
                        solve_seconds=solve_secs,
                        **{f"mask_{t}": MASK[t] for t in TABLES})
    manifest = dict(train=args.train, test=args.test, states=len(STATES),
                    region=dict(size_mm=[float(np.exp(LOG_S[0])), float(np.exp(LOG_S[1]))],
                                max_ratio=float(np.exp(E_MAX)), tau=list(TAU)),
                    values_per_throw=int(Y_TRAIN.shape[1]), fit_seconds=round(fit_s, 1),
                    explained_top10=[float(x) for x in main_sur.explained_[:10]],
                    shapes={t: list(SHAPES[t]) for t in TABLES})
    json.dump(manifest, open(os.path.join(OUTDIR, "manifest.json"), "w"), indent=1)
    print(df.groupby("variant")[["v_err_max", "v_err_mean", "loss_mean", "loss_max"]].mean().round(5).to_string())


if __name__ == "__main__":
    main()
