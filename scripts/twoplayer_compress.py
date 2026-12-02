#!/usr/bin/env python
"""
Phase 2 of the two-player pilot (docs/twoplayer-pilot.md): does the correction
D = W - W_race compress across throws, and is a compressed correction good
enough to decide with?

Over the solved throws (results/twoplayer/pilot/throw_{id}.npz):

* principal components of the D tables (all 250,000 states), and of the W
  tables themselves for comparison;
* leave-one-out: each throw's D (or W) reconstructed from the mean and the
  first k components of the *other* throws' tables. This is what a perfect
  regression on those components could achieve, so it bounds a correction
  surrogate built on them;
* the decisions such a reconstruction leads to: turn regret (as in
  scripts/twoplayer_analysis.py) of planning with W_race + D_hat, at every
  thrower's score up to 181 and every --v-stride-th opponent score.

Writes results/twoplayer/pilot/compress.csv (one row per held-out throw and k)
and compress_spectrum.csv.

    python scripts/twoplayer_compress.py [--jobs 4] [--ks 0 1 3 6 9] [--v-stride 4]
"""
import argparse
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

from twoplayer_pilot import G, OUT, PILOT, path              # noqa: E402
from twoplayer_analysis import U_LOW, _limit_threads, setup, turn_regret   # noqa: E402

TABLES = {}


def load():
    ids, D, Wf = [], [], []
    for tid, *_ in PILOT:
        if os.path.exists(path(tid)):
            z = np.load(path(tid))
            ids.append(tid)
            D.append((z["W"] - z["W_race"])[2:, 2:].ravel())
            Wf.append(z["W"][2:, 2:].ravel())
    return ids, np.array(D), np.array(Wf)


def loo(X, i, k):
    """Row i of X reconstructed from the mean and first k components of the other rows."""
    rest = np.delete(X, i, axis=0)
    mu = rest.mean(axis=0)
    if k == 0:
        return mu
    _, _, Vt = np.linalg.svd(rest - mu, full_matrices=False)
    V = Vt[:k]
    return mu + ((X[i] - mu) @ V.T) @ V


def decisions(job):
    tid, D_hat, ks, v_stride = job
    z, _, _, turn = setup(tid)
    W, Wr = z["W"], z["W_race"]
    full = lambda d: np.pad(d.reshape(G - 1, G - 1), ((2, 0), (2, 0)))
    plans = {f"k{k}": Wr + full(D_hat[k]) for k in ks}
    plans["race"] = Wr
    us = list(range(2, U_LOW + 1))
    vs = np.arange(2, G + 1, v_stride)
    R, check = turn_regret(turn, W, plans, us, vs)
    out = {}
    for name, Rk in R.items():
        sub = Rk[2:U_LOW + 1][:, vs]
        out[name] = (float(np.nanmean(sub)), float(np.nanmax(sub)))
    return tid, out, check


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--ks", type=int, nargs="*", default=[0, 1, 3, 6, 9])
    ap.add_argument("--v-stride", type=int, default=4)
    args = ap.parse_args()
    t0 = time.perf_counter()
    ids, D, Wf = load()
    n = len(ids)
    ks = [k for k in args.ks if k <= n - 2]
    print(f"{n} throws: {', '.join(ids)}; components {ks}", flush=True)

    spec = []
    for name, X in (("D", D), ("W", Wf)):
        s = np.linalg.svd(X - X.mean(axis=0), compute_uv=False) ** 2
        spec += [dict(table=name, component=j + 1, share=float(v / s.sum()), rms=float(np.sqrt(v / X.size)))
                 for j, v in enumerate(s)]
    pd.DataFrame(spec).to_csv(os.path.join(OUT, "compress_spectrum.csv"), index=False)

    rows, jobs = [], []
    for i, tid in enumerate(ids):
        d_norm = np.sqrt((D[i] ** 2).mean())
        D_hat = {}
        for k in ks:
            D_hat[k] = loo(D, i, k)
            W_hat = loo(Wf, i, k)
            rows.append(dict(id=tid, k=k, rms_D=d_norm, rms_err_D=float(np.sqrt(((D_hat[k] - D[i]) ** 2).mean())),
                             max_err_D=float(np.abs(D_hat[k] - D[i]).max()),
                             rms_err_W_direct=float(np.sqrt(((W_hat - Wf[i]) ** 2).mean())),
                             max_err_W_direct=float(np.abs(W_hat - Wf[i]).max())))
        jobs.append((tid, D_hat, ks, args.v_stride))
    df = pd.DataFrame(rows)
    with Pool(args.jobs, initializer=_limit_threads) as pool:
        for tid, out, check in pool.imap_unordered(decisions, jobs):
            for k in ks:
                m = (df.id == tid) & (df.k == k)
                df.loc[m, "regret_mean"], df.loc[m, "regret_max"] = out[f"k{k}"]
            m = df.id == tid
            df.loc[m, "race_regret_mean"], df.loc[m, "race_regret_max"] = out["race"]
            df.loc[m, "check"] = check
            print(f"[{tid}] race regret {out['race'][0]:.2e} (max {out['race'][1]:.4f}); "
                  + "; ".join(f"k={k}: {out[f'k{k}'][0]:.2e} (max {out[f'k{k}'][1]:.4f})" for k in ks)
                  + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)
            df.to_csv(os.path.join(OUT, "compress.csv"), index=False)
    print(df.groupby("k")[["rms_D", "rms_err_D", "rms_err_W_direct", "regret_mean", "race_regret_mean"]]
          .mean().to_string())


if __name__ == "__main__":
    main()
