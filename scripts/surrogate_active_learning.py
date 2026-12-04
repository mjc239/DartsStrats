#!/usr/bin/env python
"""
Does choosing the surrogate's training throws with its own uncertainty beat a
space-filling design?

Notebook 28 fitted the value surrogate (darts.surrogate) to a fixed design: the
first 256 points of a scrambled Sobol sequence. Its error halved with each doubling
of the design, so where the next solves go matters. This compares three ways of
growing the design from the same 64 throws to 256, in batches of 32:

    passive      continue the Sobol sequence (the solves notebook 28 already has)
    max-var      the candidates whose predicted values are most uncertain
    imse         the candidates whose solves most reduce the uncertainty averaged
                 over the whole region (integrated mean squared error)

The active strategies choose a whole batch before solving any of it. For a
Gaussian process with fixed hyperparameters the posterior variance does not
depend on the observed values, so adding a chosen point and recomputing the
variances is exact: each batch is a greedy sequence of such updates, for every
component's process at once, with the uncertainty summed over components (in
visits^2, since the components are orthonormal).

After each batch, the surrogate is refitted from scratch and scored on notebook
28's 48 held-out throws (value error, calibration). The final designs are also
scored by decision loss, as notebook 28 did.

Writes results/surrogate/active/ (seed 0) or results/surrogate/active/seed{n}/:
rounds.csv, designs.npz and manifest.json. A design is built by appending, so
the design at any size is a prefix of the final one; designs.npz stores only the
throws each active rule added (the first 64, and the passive design, are
notebook 28's, in results/surrogate/solves.npz).

    python scripts/surrogate_active_learning.py [--jobs 4] [--seed 1] [--strategies max-var imse]
"""
import os
import sys

import argparse
import json
import time
import warnings
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore", message=".*close to the specified (upper|lower) bound.*")

from darts.surrogate import (TABLES, ValueSurrogate, design, solve_throw, to_unit,
                             value_mask, value_vector)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "surrogate", "active")
START, STEP, END = 64, 32, 256
N_CAND, N_REF = 1024, 512


def _limit_threads():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    os.environ["OMP_NUM_THREADS"] = "1"


def _solve(u):
    t0 = time.perf_counter()
    _, m = solve_throw(np.asarray(u))
    return value_vector(m, value_mask(m)), value_mask(m), time.perf_counter() - t0


def posterior_cov(gp, A, B=None):
    """Posterior covariance of one fitted process between input sets A and B
    (scaled inputs), in the units of its targets; noise-free (the signal only)."""
    k = gp.kernel_.k1                                      # constant * Matern
    KA = k(A) if B is None else k(A, B)
    KxA = k(gp.X_train_, A)
    KxB = KxA if B is None else k(gp.X_train_, B)
    from scipy.linalg import cho_solve
    V = cho_solve((gp.L_, True), KxB)
    C = KA - KxA.T @ V
    return C * gp._y_train_std ** 2


def choose_batch(sur, U_have, cand, ref, n, kind):
    """Greedy batch: n candidate indices, with every process's variance updated
    exactly after each pick (hyperparameters fixed)."""
    Xc, Xr = to_unit(cand), to_unit(ref)
    Ccc, Crc, eta = [], [], []
    for gp in sur.gps_:
        Ccc.append(posterior_cov(gp, Xc))
        if kind == "imse":
            Crc.append(posterior_cov(gp, Xr, Xc))
        eta.append(gp.kernel_.k2.noise_level * gp._y_train_std ** 2)
    chosen = []
    for _ in range(n):
        if kind == "max-var":
            score = sum(np.diag(C) for C in Ccc)
        else:   # integrated variance reduction over the reference set
            score = sum((R ** 2).sum(axis=0) / (np.diag(C) + e) for C, R, e in zip(Ccc, Crc, eta))
        score[chosen] = -np.inf
        j = int(np.argmax(score))
        chosen.append(j)
        for i in range(len(Ccc)):
            c = Ccc[i][:, j].copy()
            d = c[j] + eta[i]
            if kind == "imse":
                r = Crc[i][:, j].copy()
                Crc[i] -= np.outer(r, c) / d
            Ccc[i] -= np.outer(c, c) / d
    return np.array(chosen)


def score(sur, Ut, Yt):
    P, S = sur.predict(Ut, return_std=True)
    e = P - Yt
    return dict(rms=float(np.sqrt((e ** 2).mean())), mean_abs=float(np.abs(e).mean()),
                worst=float(np.abs(e).max()), within_2sd=float(np.mean(np.abs(e) < 2 * S)),
                mean_sd=float(S.mean()))


def save(outdir, rows, designs, args, cand_seed, ref_seed, t_start):
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "rounds.csv"), index=False)
    active = {k: v for k, v in designs.items() if k != "passive"}
    np.savez_compressed(os.path.join(outdir, "designs.npz"),
                        **{f"U_{k}": v[0][START:] for k, v in active.items()},
                        **{f"Y_{k}": v[1][START:] for k, v in active.items()})
    json.dump(dict(start=START, step=STEP, end=END, candidates=N_CAND, reference=N_REF,
                   candidate_seed=cand_seed, reference_seed=ref_seed, components=40, restarts=args.restarts,
                   strategies=args.strategies, stored="the throws each active rule added after the first 64",
                   seconds=round(time.perf_counter() - t_start)),
              open(os.path.join(outdir, "manifest.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0, help="seed for the candidate and reference pools")
    ap.add_argument("--strategies", nargs="*", default=["passive", "max-var", "imse"])
    ap.add_argument("--resume", action="store_true",
                    help="continue from the designs already saved for this seed (the batches are deterministic)")
    args = ap.parse_args()
    outdir = OUT if args.seed == 0 else os.path.join(OUT, f"seed{args.seed}")
    os.makedirs(outdir, exist_ok=True)

    z = np.load(os.path.join(ROOT, "results", "surrogate", "solves.npz"))
    U0, Y0 = z["U_train"], z["Y_train"].astype(np.float64)
    Ut, Yt = z["U_test"], z["Y_test"].astype(np.float64)
    mask = {t: z[f"mask_{t}"] for t in TABLES}
    cand_seed, ref_seed = 11 + 10 * args.seed, 12 + 10 * args.seed
    cand = design(N_CAND, seed=cand_seed)
    ref = design(N_REF, seed=ref_seed)

    rows, designs, t_start = [], {}, time.perf_counter()
    saved = {}
    if args.resume and os.path.exists(os.path.join(outdir, "designs.npz")):
        import pandas as pd
        d = np.load(os.path.join(outdir, "designs.npz"))
        for k in ("max-var", "imse"):
            if f"U_{k}" in d:
                saved[k] = (np.vstack([U0[:START], d[f"U_{k}"]]), np.vstack([Y0[:START], d[f"Y_{k}"].astype(np.float64)]))
                designs[k] = (saved[k][0], saved[k][1].astype(np.float32))
        rows = pd.read_csv(os.path.join(outdir, "rounds.csv")).to_dict("records")
        print("resuming from " + ", ".join(f"{k} at {v[0].shape[0]} throws" for k, v in saved.items()), flush=True)
    pool = Pool(args.jobs, initializer=_limit_threads)

    for kind in args.strategies:
        U, Y = U0[:START].copy(), Y0[:START].copy()
        used = np.zeros(N_CAND, bool)
        if kind in saved:
            U, Y = saved[kind]
            for x in U[START:]:                     # mark the candidates already taken
                used[int(np.argmin(np.abs(cand - x).sum(axis=1)))] = True
            assert used.sum() == len(U) - START
            if len(U) >= END:
                continue
            rows = [r for r in rows if not (r["strategy"] == kind and r["n"] >= len(U))]
        while True:
            t0 = time.perf_counter()
            sur = ValueSurrogate(40, restarts=args.restarts).fit(U, Y)
            fit_s = time.perf_counter() - t0
            r = dict(seed=args.seed, strategy=kind, n=len(U), fit_seconds=round(fit_s, 1), **score(sur, Ut, Yt))
            rows.append(r)
            print(f"{kind:8s} n={len(U):3d}  rms {r['rms']:.4f}  mean|e| {r['mean_abs']:.4f}  "
                  f"within 2 sd {r['within_2sd']:.3f}  ({time.perf_counter() - t_start:.0f}s)", flush=True)
            if len(U) >= END:
                break
            if kind == "passive":
                U, Y = U0[:len(U) + STEP], Y0[:len(U) + STEP]
                continue
            avail = np.flatnonzero(~used)
            pick = avail[choose_batch(sur, U, cand[avail], ref, STEP, kind)]
            used[pick] = True
            solved = pool.map(_solve, [cand[i] for i in pick], chunksize=1)
            for (_, m_, _) in solved:
                assert all(np.array_equal(m_[t], mask[t]) for t in TABLES)
            U = np.vstack([U, cand[pick]])
            Y = np.vstack([Y, np.stack([o[0] for o in solved])])
            designs[kind] = (U, Y.astype(np.float32))
            save(outdir, rows, designs, args, cand_seed, ref_seed, t_start)    # after every batch
        designs[kind] = (U, Y.astype(np.float32))

    save(outdir, rows, designs, args, cand_seed, ref_seed, t_start)
    print(f"wrote {outdir} in {time.perf_counter() - t_start:.0f}s")
    pool.close()


if __name__ == "__main__":
    main()
