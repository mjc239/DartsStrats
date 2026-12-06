#!/usr/bin/env python
"""
How far is the win probability the app shows from the exact game's?

The app's "Your chance" at the start of a visit (Against an opponent tab) is
the value of the first dart it shows, with the rest of the visit planned
against the race and the visit's end valued by the race:

    shown(u, v) = Q1[a], Q1 from the race-planned visit (darts 2 and 3 optimal),
    a = the race-planned first dart when the switching rule says play the
        opponent (u <= 181 or W_race < 0.5), else the one-player first dart.

This compares shown(u, v), and the plain race W_race(u, v), with the exact
W(u, v), for the twelve Phase 1 throws and both players of each Phase 4 pair,
on a sample of states (every 3rd score up to 181 and every 10th above for the
thrower, every 5th for the opponent; 501 always included). Errors are
reported plain and weighted by how often a leg from 501 v 501 starts a visit
at each state. As a check, the same visit planned against the exact W must
reproduce W up to what the full aiming grid adds over the candidate points
(checked at every 30th of the thrower's scores, to save time).

Writes results/twoplayer/display_check.csv and display/display_check_{case}.npz.

    python scripts/twoplayer_display_check.py --jobs 4
    python scripts/twoplayer_display_check.py --summarise    # the table again, from the saved tables
"""
import argparse
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
warnings.filterwarnings("ignore")

from twoplayer_pilot import G, PILOT  # noqa: E402
from twoplayer_pairs import PAIRS, pair_path, player, occupancy_pair  # noqa: E402
from twoplayer_pilot import path as throw_path  # noqa: E402

OUT = os.path.join(ROOT, "results", "twoplayer")
M, U_LOW, W_CUT = 60, 181, 0.5
VCHUNK = 20


def _limit_threads():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def first_dart_values(turn, u, end):
    """Q1[a, v]: value of each first dart from u, with darts 2 and 3 planned
    to maximise end (G+1, nv), the value of the visit ending on each score."""
    nv = end.shape[1]

    def by_score(vals, ws):
        out = np.zeros((G + 1, nv))
        out[ws] = vals
        return out

    w3 = np.arange(max(2, u - 2 * M), u + 1)
    w2 = np.arange(max(2, u - M), u + 1)
    Q3 = turn._q(w3, end, end[u])
    Q2 = turn._q(w2, by_score(Q3.max(axis=0), w3), end[u])
    return turn._q(np.array([u]), by_score(Q2.max(axis=0), w2), end[u])[:, 0, :]


def cases():
    """(name, thrower id, W_me, W_opp, W_opp_race, W_me_race, occupancy) for every case."""
    for tid, label, _ in PILOT:
        yield dict(name=f"throw {tid}", label=label, me=tid, kind="equal", pair=None)
    for pid, a, b, why in PAIRS:
        yield dict(name=f"pair {pid} A", label=why, me=a, kind="unequal", pair=(pid, "A"))
        yield dict(name=f"pair {pid} B", label=why, me=b, kind="unequal", pair=(pid, "B"))


def tables(case):
    from darts.race import visit_kernel
    from twoplayer_analysis import occupancy
    me = player(case["me"])
    if case["pair"] is None:
        z = np.load(throw_path(case["me"]))
        W, Wr = z["W"], z["W_race"]
        o1, o2 = occupancy(me["T"])
        return me, W, W, Wr, Wr, o1 + o2
    pid, tag = case["pair"]
    z = np.load(pair_path(pid))
    opp = player(str(z["B" if tag == "A" else "A"]))
    occA, occB = occupancy_pair(*( (me["T"], opp["T"]) if tag == "A" else (opp["T"], me["T"]) ))
    if tag == "A":
        return me, z["WA"], z["WB"], z["WB_race"], z["WA_race"], occA
    return me, z["WB"], z["WA"], z["WA_race"], z["WB_race"], occB


def run(case):
    from twoplayer_analysis import Turn
    t0 = time.perf_counter()
    me, W, W_opp, W_opp_race, W_race, occ = tables(case)
    turn, m = Turn(me["P"], me["CP"], me["S"]), me["m"]
    us = sorted(set(range(2, U_LOW + 1, 3)) | set(range(G, U_LOW, -10)))
    vs = np.array(sorted(set(range(G, 1, -5)) | {2, 3, 4}))
    shown = np.full((G + 1, G + 1), np.nan)
    look = np.full((G + 1, G + 1), np.nan)
    exact_plan = np.full((G + 1, G + 1), np.nan)
    for i, u in enumerate(us):
        a_one = int(m.policy(u, 1, u))
        for c in range(0, len(vs), VCHUNK):
            v = vs[c:c + VCHUNK]
            Q1 = first_dart_values(turn, u, 1.0 - W_opp_race.T[:, v])
            use_race = (u <= U_LOW) | (W_race[u, v] < W_CUT)
            look[u, v] = Q1.max(axis=0)
            shown[u, v] = np.where(use_race, Q1.max(axis=0), Q1[a_one])
            if i % 10 == 0:
                exact_plan[u, v] = first_dart_values(turn, u, 1.0 - W_opp.T[:, v]).max(axis=0)
    safe = case["name"].replace(" ", "_")
    np.savez_compressed(os.path.join(OUT, "display", f"display_check_{safe}.npz"), W=W, W_race=W_race,
                        shown=shown, look=look, exact_plan=exact_plan, occ=occ)
    row = summarise(case, W, W_race, shown, look, exact_plan, occ)
    row["seconds"] = round(time.perf_counter() - t0)
    print(f"[{case['name']}] shown wtd |err| {row['shown_weighted_abs']*100:.3f} pt, max reach "
          f"{row['shown_max_reachable']*100:.2f} pt; race {row['race_weighted_abs']*100:.3f} / "
          f"{row['race_max_reachable']*100:.2f}; check gain [{row['check_gain_min']:.1e}, "
          f"{row['check_gain_max']:.1e}] ({row['seconds']}s)", flush=True)
    return row


def summarise(case, W, W_race, shown, look, exact_plan, occ):
    """One row of display_check.csv from a case's tables (NaN off the sample)."""
    mask = np.isfinite(shown)
    mask[:2] = False
    mask[:, :2] = False
    w = np.where(mask, occ, 0.0)
    reach = mask & (occ > 1e-6)

    def stats(X, tag):
        D = np.where(mask, X - W, 0.0)      # unsampled states are NaN, and NaN * 0 is NaN
        a = np.abs(D)
        out = {f"{tag}_501": float(X[G, G]),
               f"{tag}_err_501": float(D[G, G]),
               f"{tag}_mean_abs": float(a[mask].mean()),
               f"{tag}_weighted_abs": float((a * w).sum() / w.sum()),
               f"{tag}_weighted_signed": float((D * w).sum() / w.sum()),
               f"{tag}_p99_reachable": float(np.percentile(a[reach], 99)),
               f"{tag}_max_reachable": float(a[reach].max()),
               f"{tag}_max": float(a[mask].max()),
               f"{tag}_share_over_1pt": float(w[a > 0.01].sum() / w.sum())}
        # Who is ahead, by the exact W: the signed error on the leader's states and the trailer's.
        for side, sel in (("leading", W > 0.5), ("trailing", W <= 0.5)):
            ws = np.where(mask & sel, occ, 0.0)
            out[f"{tag}_signed_{side}"] = float((D * ws).sum() / ws.sum()) if ws.sum() > 0 else np.nan
        return out

    row = dict(case=case["name"], kind=case["kind"], label=case["label"], W_501=float(W[G, G]),
               states=int(mask.sum()))
    for X, tag in ((W_race, "race"), (shown, "shown"), (look, "look")):
        row.update(stats(X, tag))
    g = exact_plan - W
    row["check_gain_max"] = float(np.nanmax(g))
    row["check_gain_min"] = float(np.nanmin(g))
    return row


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--summarise", action="store_true", help="rebuild the table from the saved tables")
    args = ap.parse_args()
    os.makedirs(os.path.join(OUT, "display"), exist_ok=True)
    todo = [c for c in cases() if not args.only or c["name"] in args.only]
    if args.summarise:
        rows = []
        for c in todo:
            f = os.path.join(OUT, "display", f"display_check_{c['name'].replace(' ', '_')}.npz")
            if os.path.exists(f):
                z = np.load(f)
                rows.append(summarise(c, *(z[k] for k in ("W", "W_race", "shown", "look", "exact_plan", "occ"))))
    else:
        with Pool(args.jobs, initializer=_limit_threads) as pool:
            rows = pool.map(run, todo, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "display_check.csv"), index=False)
    cols = ["case", "W_501", "race_err_501", "shown_err_501", "race_weighted_abs", "shown_weighted_abs",
            "shown_weighted_signed", "shown_p99_reachable", "race_max_reachable", "shown_max_reachable",
            "shown_share_over_1pt"]
    pd.set_option("display.width", 250)
    t = df[cols].copy()
    t[cols[1:]] = t[cols[1:]] * 100
    print("\npercentage points (W_501 in %)")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
