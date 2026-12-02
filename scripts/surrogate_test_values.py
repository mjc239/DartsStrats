#!/usr/bin/env python
"""
Exact value vectors for the surrogate's held-out throws, added to
results/surrogate/solves.npz as Y_test, so notebook 28 can check values and the
surrogate's reported uncertainty directly. One thread per worker.

    python scripts/surrogate_test_values.py --jobs 4
"""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(var, "1")
import argparse
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from darts.surrogate import TABLES, solve_throw, value_vector

PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "surrogate", "solves.npz")


def one(u):
    z = np.load(PATH)
    mask = {t: z[f"mask_{t}"] for t in TABLES}
    _, m = solve_throw(u)
    return value_vector(m, mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    z = dict(np.load(PATH))
    t0 = time.perf_counter()
    with Pool(args.jobs) as pool:
        Y = np.stack(pool.map(one, list(z["U_test"]), chunksize=1))
    z["Y_test"] = Y.astype(np.float32)
    np.savez_compressed(PATH, **z)
    print(f"solved {len(Y)} held-out throws in {time.perf_counter() - t0:.0f}s; wrote Y_test")


if __name__ == "__main__":
    main()
