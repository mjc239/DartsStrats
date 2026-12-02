#!/usr/bin/env python
"""
Notebook 27's experiment: which decision rule should learn a player during a game?

Solves a grid of round Gaussian throw models (the belief family) and a set of
true throws, then plays sessions of legs for every scenario x rule, carrying the
belief across the legs of a session. Every rule faces the same random darts in a
given session (common random numbers), so differences between rules are paired.

Writes:
    results/adaptive/legs.csv.gz   one row per scenario x rule x session x leg
    results/adaptive/manifest.json the grid, scenarios, settings and timings

Usage:
    python scripts/adaptive_experiment.py                  # the full run
    python scripts/adaptive_experiment.py --pilot          # one session each, timed
    python scripts/adaptive_experiment.py --sessions 40 --legs 10 --jobs 4
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from darts.adaptive import (RULES, ModelSet, lognormal_prior, play_session,
                            solve_model, BOARD_PIXELS, POINT_STRIDE, MARGIN_MM)
from darts.transitions import matched_scale

# The belief family: round Gaussian throws on a log-spaced sigma grid, plus the
# three stated standards exactly (county 10, league 16, pub 28).
GRID = np.unique(np.round(np.r_[np.geomspace(5.0, 36.0, 20), 10.0, 16.0, 28.0], 3))

# True throws. The last two lie outside the belief family.
TRUTHS = {
    "round 9 mm": dict(sigma_mm=9.0),
    "round 15 mm": dict(sigma_mm=15.0),
    "round 20 mm": dict(sigma_mm=20.0),
    "round 26 mm": dict(sigma_mm=26.0),
    "heavy-tailed, league": dict(student_t=15.0),
    "tall, league": dict(tall=15.0),
}

# (name, true throw, the standard the player states)
SCENARIOS = [
    ("county, says county", "round 9 mm", 10.0),
    ("league, says league", "round 15 mm", 16.0),
    ("pub, says pub", "round 26 mm", 28.0),
    ("club, says county", "round 20 mm", 10.0),
    ("county, says league", "round 9 mm", 16.0),
    ("heavy-tailed league, says league", "heavy-tailed, league", 16.0),
    ("tall league, says league", "tall, league", 16.0),
]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(ROOT, "results", "adaptive")

MODELS = None
MODELS_WIDE = None   # round and heavy-tailed throws, for the "bayes_wide" rule
GRID_WIDE = None     # each wide model's equivalent sigma (same three-dart average)
TRUTH_SETS = None
EXTRA_RULES = ["bayes_wide"]


def build():
    global MODELS, MODELS_WIDE, GRID_WIDE, TRUTH_SETS
    t0 = time.perf_counter()
    round_models = [solve_model(float(s)) for s in GRID]
    MODELS = ModelSet(round_models, labels=[f"{s:g}" for s in GRID])
    # The wider belief: the same standards again as heavy-tailed (Student-t,
    # nu = 2.25) throws, each scaled to the round model's scoring average.
    heavy_models = [solve_model(matched_scale(float(s), 2.25), nu=2.25) for s in GRID]
    MODELS_WIDE = ModelSet(round_models + heavy_models,
                           labels=[f"{s:g}" for s in GRID] + [f"t{s:g}" for s in GRID])
    GRID_WIDE = np.r_[GRID, GRID]
    TRUTH_SETS = {}
    for name, spec in TRUTHS.items():
        if "sigma_mm" in spec:
            solved = solve_model(spec["sigma_mm"])
        elif "student_t" in spec:
            solved = solve_model(matched_scale(spec["student_t"], 2.25), nu=2.25)
        else:
            s = spec["tall"]
            solved = solve_model(Sigma_mm=np.diag([s * s / 1.5, s * s * 1.5]))
        TRUTH_SETS[name] = ModelSet([solved], labels=[name])
    return time.perf_counter() - t0


def run_one(task):
    i, rule, session, n_legs = task
    name, truth, stated = SCENARIOS[i]
    fixed_k = int(np.argmin(np.abs(GRID - stated)))
    if rule == "bayes_wide":
        # half the prior on each family, lognormal over the equivalent sigma
        prior = np.r_[lognormal_prior(GRID, stated), lognormal_prior(GRID, stated)] / 2
        rows = play_session("bayes", MODELS_WIDE, GRID_WIDE, prior, fixed_k,
                            TRUTH_SETS[truth], n_legs, seed=10_000 * (i + 1) + session)
    else:
        prior = lognormal_prior(GRID, stated)
        rows = play_session(rule, MODELS, GRID, prior, fixed_k, TRUTH_SETS[truth],
                            n_legs, seed=10_000 * (i + 1) + session)
    for r in rows:
        r.update(scenario=name, truth=truth, stated=stated, rule=rule, session=session)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=40)
    ap.add_argument("--legs", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--pilot", action="store_true",
                    help="one session of every scenario x rule, timed, nothing written")
    args = ap.parse_args()

    secs = build()
    print(f"solved {MODELS.K} round and {MODELS_WIDE.K - MODELS.K} heavy-tailed belief models "
          f"and {len(TRUTH_SETS)} true throws in {secs:.0f}s "
          f"({MODELS.n} aiming points)", flush=True)
    rules = ["oracle"] + list(RULES) + EXTRA_RULES
    n_sessions = 1 if args.pilot else args.sessions
    tasks = [(i, r, s, args.legs) for i in range(len(SCENARIOS)) for r in rules
             for s in range(n_sessions)]
    t0 = time.perf_counter()
    out = []
    with Pool(args.jobs) as pool:
        for k, rows in enumerate(pool.imap_unordered(run_one, tasks, chunksize=1)):
            out.extend(rows)
            if (k + 1) % max(1, len(tasks) // 20) == 0:
                print(f"  {k + 1}/{len(tasks)} sessions, {time.perf_counter() - t0:.0f}s", flush=True)
    elapsed = time.perf_counter() - t0

    import pandas as pd
    df = pd.DataFrame(out)
    if args.pilot:
        g = df.groupby("rule").agg(loss=("loss", "sum"), seconds=("rule_seconds", "sum"),
                                   darts=("darts", "sum"))
        g["ms_per_dart"] = 1000 * g.seconds / g.darts
        print(g.round(3).to_string())
        print(df.pivot_table(index="scenario", columns="rule", values="loss", aggfunc="sum").round(2).to_string())
        print(df[df.rule == "info_tie"].groupby(["scenario"]).sigma_sd.last().round(2).to_string())
        print(f"pilot: {elapsed:.0f}s for {len(tasks)} sessions of {args.legs} legs")
        return
    os.makedirs(OUTDIR, exist_ok=True)
    cols = ["scenario", "truth", "stated", "rule", "session", "leg", "loss", "visits",
            "darts", "wrong", "rule_seconds", "sigma_mean", "sigma_sd"]
    df[cols].sort_values(["scenario", "rule", "session", "leg"]).to_csv(
        os.path.join(OUTDIR, "legs.csv.gz"), index=False)
    manifest = dict(grid_mm=[float(x) for x in GRID], truths=TRUTHS,
                    wide_family="the round grid plus Student-t (nu 2.25) throws matched on "
                                "scoring average to each grid sigma; prior split evenly",
                    scenarios=[dict(name=n, truth=t, stated=s) for n, t, s in SCENARIOS],
                    rules=rules, sessions=args.sessions, legs=args.legs,
                    board_pixels=BOARD_PIXELS, point_stride=POINT_STRIDE,
                    margin_mm=MARGIN_MM, prior="lognormal around the stated sigma, spread 1.4",
                    solve_seconds=round(secs, 1), play_seconds=round(elapsed, 1))
    with open(os.path.join(OUTDIR, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"wrote {len(df)} rows to results/adaptive/legs.csv.gz in {elapsed:.0f}s")


if __name__ == "__main__":
    main()
