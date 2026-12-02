#!/usr/bin/env python
"""
How should the surrogate estimate what its kept components miss?

The predictive variance of each value is the Gaussian processes' variance pushed
through the components, plus a per-entry truncation variance. Notebook 28
estimated the truncation variance from the design's own residuals (in-sample),
which is calibrated for a space-filling design but too small for a design chosen
by active learning. Cross-validation was suspected of overstating it, because each
fold's components are learned from fewer throws; leave-one-out tests that (it does
not: notebook 30). This compares four estimates on
every design from scripts/surrogate_active_learning.py (Sobol, max-var, imse; three
seeds; 128 and 256 throws): in-sample, 5-fold, 10-fold and leave-one-out.

Writes results/surrogate/active/calibration.csv (coverage at 1 and 2 sd, and the
median standardised error) and coverage.csv (the share of held-out errors within
k sd, for k from 0 to 4).

    python scripts/surrogate_active_calibration.py
"""
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

from darts.surrogate import ValueSurrogate
from surrogate_active_decisions import designs, SIZES, ACTIVE

KS = np.round(np.arange(0, 4.01, 0.1), 2)


def main():
    import pandas as pd
    z = np.load(os.path.join(os.path.dirname(ACTIVE), "solves.npz"))
    Ut, Yt = z["U_test"], z["Y_test"].astype(np.float64)
    rows, curves, t0 = [], [], time.perf_counter()
    for (kind, seed), (U, Y) in designs().items():
        for n in SIZES:
            sur = ValueSurrogate(40).fit(U[:n], Y[:n])
            P, sd_in = sur.predict(Ut, return_std=True)
            var_gp = sd_in ** 2 - sur.truncation_var_
            e = np.abs(P - Yt)
            k = len(sur.gps_)
            truncs = {"in-sample": sur.truncation_var_,
                      "5-fold": sur._cv_truncation(Y[:n], k, 5),
                      "10-fold": sur._cv_truncation(Y[:n], k, 10),
                      "leave-one-out": sur._cv_truncation(Y[:n], k, n)}
            for method, t in truncs.items():
                zz = e / np.sqrt(var_gp + t)
                rows.append(dict(strategy=kind, seed=seed, n=n, truncation=method,
                                 within_1sd=float(np.mean(zz < 1)), within_2sd=float(np.mean(zz < 2)),
                                 median_z=float(np.median(zz)), mean_truncation_sd=float(np.sqrt(t).mean())))
                curves += [dict(strategy=kind, seed=seed, n=n, truncation=method, k=kk, within=float(np.mean(zz < kk)))
                           for kk in KS]
            print(f"{kind}|{seed}|{n} done ({time.perf_counter() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(ACTIVE, "calibration.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(ACTIVE, "coverage.csv"), index=False)
    df = pd.DataFrame(rows)
    print(df.groupby(["truncation", "strategy", "n"])[["within_1sd", "within_2sd", "median_z"]].mean().round(3).to_string())
    print(f"wrote calibration.csv and coverage.csv in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
