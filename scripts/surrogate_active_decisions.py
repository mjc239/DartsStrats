#!/usr/bin/env python
"""
Score the designs from scripts/surrogate_active_learning.py by the decisions they
lead to, and recheck their calibration with a cross-validated truncation variance.

For every strategy and seed, at 128 and 256 throws, the surrogate is refitted on
that prefix of the design and scored on notebook 28's 48 held-out throws:

* value error (rms and mean absolute, in visits);
* calibration, with the truncation variance estimated in-sample (notebook 28) and
  by cross-validation (ValueSurrogate(truncation="cv"));
* decision loss, as in notebook 28: in 2,500 situations per held-out throw (every
  start-of-visit score, and 2,000 random mid-visit low scores), the aim chosen with
  the exact outcome probabilities and the surrogate's values, priced in visits
  against the best aim under the exact solution.

Writes results/surrogate/active/decisions.csv.

    python scripts/surrogate_active_decisions.py [--jobs 4]
"""
import os
import sys

import argparse
import time
import warnings
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from darts.adaptive import ModelSet
from darts.surrogate import TABLES, ValueSurrogate, solve_throw, tables_from_vector, with_values

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACTIVE = os.path.join(ROOT, "results", "surrogate", "active")
SIZES = (128, 256)
START = 64


def states(rng, n=2500):
    """notebook 28's situations (scripts/build_surrogate.py)"""
    out = [(u, 1, u) for u in range(2, 502)]
    while len(out) < n:
        d = int(rng.integers(2, 4))
        u = int(rng.integers(2, 182))
        s = int(min(501, u + rng.integers(0, 60 * (d - 1) + 1)))
        out.append((u, d, s))
    return out


STATES = states(np.random.default_rng(0))
MASK = SHAPES = None


def _limit_threads():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def decision_losses(task):
    """Exact solve of one held-out throw; decision loss of every variant's values there."""
    i, u, preds = task
    tr, m = solve_throw(u)
    exact = ModelSet([(tr, m)])
    qs = [exact.q(a, d, s)[0] for (a, d, s) in STATES]
    out = {}
    for name, yhat in preds.items():
        sur = with_values(exact, tables_from_vector(yhat, MASK, SHAPES))
        loss = np.array([q[int(np.argmin(sur.q(a, d, s)[0]))] - q.min() for q, (a, d, s) in zip(qs, STATES)])
        out[name] = (float(loss.mean()), float(loss.max()))
    return i, out


def designs():
    """(strategy, seed) -> (U, Y) of the full design in order of addition."""
    z = np.load(os.path.join(ROOT, "results", "surrogate", "solves.npz"))
    U0, Y0 = z["U_train"], z["Y_train"].astype(np.float64)
    out = {("passive", 0): (U0, Y0)}
    for seed in (0, 1, 2):
        path = os.path.join(ACTIVE if seed == 0 else os.path.join(ACTIVE, f"seed{seed}"), "designs.npz")
        if not os.path.exists(path):
            continue
        d = np.load(path)
        for k in ("max-var", "imse"):
            if f"U_{k}" in d:
                out[(k, seed)] = (np.vstack([U0[:START], d[f"U_{k}"]]),
                                  np.vstack([Y0[:START], d[f"Y_{k}"].astype(np.float64)]))
    return out


def main():
    global MASK, SHAPES
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    import json
    import pandas as pd
    z = np.load(os.path.join(ROOT, "results", "surrogate", "solves.npz"))
    man = json.load(open(os.path.join(ROOT, "results", "surrogate", "manifest.json")))
    MASK = {t: z[f"mask_{t}"] for t in TABLES}
    SHAPES = {t: tuple(man["shapes"][t]) for t in TABLES}
    Ut, Yt = z["U_test"], z["Y_test"].astype(np.float64)

    t0 = time.perf_counter()
    rows, preds = [], {}
    for (kind, seed), (U, Y) in designs().items():
        for n in SIZES:
            name = f"{kind}|{seed}|{n}"
            a = ValueSurrogate(40).fit(U[:n], Y[:n])
            P, S_in = a.predict(Ut, return_std=True)
            b = ValueSurrogate(40, truncation="cv")
            b.__dict__.update({k: v for k, v in a.__dict__.items() if k != "truncation"})
            b.truncation_var_ = b._cv_truncation(Y[:n], len(a.gps_))
            _, S_cv = b.predict(Ut, return_std=True)
            e = P - Yt
            rows.append(dict(strategy=kind, seed=seed, n=n, rms=float(np.sqrt((e ** 2).mean())),
                             mean_abs=float(np.abs(e).mean()),
                             within_2sd_insample=float(np.mean(np.abs(e) < 2 * S_in)),
                             within_1sd_insample=float(np.mean(np.abs(e) < S_in)),
                             within_2sd_cv=float(np.mean(np.abs(e) < 2 * S_cv)),
                             within_1sd_cv=float(np.mean(np.abs(e) < S_cv))))
            preds[name] = P.astype(np.float32)
            print(f"fitted {name} ({time.perf_counter() - t0:.0f}s): rms {rows[-1]['rms']:.4f}, "
                  f"within 2 sd {rows[-1]['within_2sd_insample']:.3f} in-sample, {rows[-1]['within_2sd_cv']:.3f} cv", flush=True)

    tasks = [(i, Ut[i], {k: v[i].astype(np.float64) for k, v in preds.items()}) for i in range(len(Ut))]
    loss = {}
    with Pool(args.jobs, initializer=_limit_threads) as pool:
        for k, (i, out) in enumerate(pool.imap_unordered(decision_losses, tasks)):
            loss[i] = out
            if (k + 1) % 8 == 0:
                print(f"  decisions: {k + 1}/{len(tasks)} held-out throws ({time.perf_counter() - t0:.0f}s)", flush=True)
    for r in rows:
        name = f"{r['strategy']}|{r['seed']}|{r['n']}"
        per = np.array([loss[i][name] for i in range(len(Ut))])
        r.update(loss_mean=float(per[:, 0].mean()), loss_worst_throw=float(per[:, 0].max()), loss_max=float(per[:, 1].max()))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ACTIVE, "decisions.csv"), index=False)
    print(df.round(5).to_string(index=False))
    print(f"wrote results/surrogate/active/decisions.csv in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
