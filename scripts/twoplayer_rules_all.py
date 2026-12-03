#!/usr/bin/env python
"""
Phases 2 and 4 of the two-player pilot (docs/twoplayer-pilot.md): one switching
rule for both equal and unequal players.

Phase 2 chose "race plus lookahead at 181 or less, the one-player policy above"
on twelve equal-player legs. Phase 4 found that rule costs an underdog
(pair 04's wide 14 mm player, 0.0056 a leg) almost everything race plus
lookahead had saved, because an underdog must react to the opponent in the
scoring phase too. So rules here may also look at who is behind, from the
race's own win probability (cheap at play time) or from the scores.

Each rule is scored on every case: the twelve Phase 1 throws (one player's
decisions, full_grid_{id}.npz) and both players of each Phase 4 pair
(check_{id}.npz), by loss per leg as in the checks.

Writes results/twoplayer/rules_all.csv.

    python scripts/twoplayer_rules_all.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from twoplayer_pilot import G, PILOT, OUT as PILOT_OUT, path as throw_path  # noqa: E402
from twoplayer_pairs import OUT as PAIRS_OUT, PAIRS, pair_path  # noqa: E402

U_LOW = 181


def cases():
    """(case name, R_race, R_one, occupancy, W_race of the thrower)."""
    for tid, label, _ in PILOT:
        f = os.path.join(PILOT_OUT, f"full_grid_{tid}.npz")
        if os.path.exists(f):
            z, t = np.load(f), np.load(throw_path(tid))
            yield f"throw {tid}", z["R_race"], z["R_one"], z["occ"], t["W_race"]
    for pid, a, b, _ in PAIRS:
        f = os.path.join(PAIRS_OUT, f"check_{pid}.npz")
        if os.path.exists(f):
            z, p = np.load(f), np.load(pair_path(pid))
            yield f"pair {pid} A", z["A_race"], z["A_one"], z["occA"], p["WA_race"]
            yield f"pair {pid} B", z["B_race"], z["B_one"], z["occB"], p["WB_race"]


def rules():
    """name -> function(u, v, W_race) -> where race plus lookahead is used."""
    out = {"one-player always": lambda u, v, w: np.zeros_like(u, bool),
           "race always": lambda u, v, w: np.ones_like(u, bool)}
    for U in (181, 221):
        out[f"u <= {U}"] = lambda u, v, w, U=U: u <= U
        for w0 in (0.3, 0.4, 0.45, 0.5, 0.55, 0.6):
            out[f"u <= {U} or race W < {w0}"] = lambda u, v, w, U=U, w0=w0: (u <= U) | (w < w0)
        for d in (0, 20, 40, 60, 100):
            out[f"u <= {U} or v < u - {d}"] = lambda u, v, w, U=U, d=d: (u <= U) | (v < u - d)
    return out


def per_leg(R, occ):
    tot = 0.0
    for rows in (slice(2, U_LOW + 1), slice(U_LOW + 1, G + 1)):
        Rs, O = R[rows], occ[rows]
        ok = np.isfinite(Rs)
        if ok.any() and O[ok].sum() > 0:
            tot += (Rs[ok] * O[ok]).sum() / O[ok].sum() * O.sum()
    return float(tot)


def main():
    import pandas as pd
    u, v = np.meshgrid(np.arange(G + 1), np.arange(G + 1), indexing="ij")
    rows = []
    for name, R_race, R_one, occ, W_race in cases():
        for rule, f in rules().items():
            R = np.where(f(u, v, W_race), R_race, R_one)
            rows.append(dict(case=name, rule=rule, per_leg=per_leg(R, occ)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", "twoplayer", "rules_all.csv"), index=False)
    t = df.pivot(index="rule", columns="case", values="per_leg")
    sym = [c for c in t.columns if c.startswith("throw")]
    pairs = [c for c in t.columns if c.startswith("pair")]
    s = pd.DataFrame({"equal: mean": t[sym].mean(axis=1), "equal: worst": t[sym].max(axis=1),
                      "unequal: mean": t[pairs].mean(axis=1), "unequal: worst": t[pairs].max(axis=1)})
    s["all: worst"] = t.max(axis=1)
    pd.set_option("display.width", 250)
    print(f"{len(sym)} equal-player cases, {len(pairs)} unequal; loss per leg x 1e4")
    print((s.sort_values("all: worst") * 1e4).round(1).head(15).to_string())
    print("\nper case, for the best rule by worst case and the Phase 2 rule")
    best = s["all: worst"].idxmin()
    print((t.loc[[best, "u <= 181", "race always", "one-player always"]].T * 1e4).round(1).to_string())


if __name__ == "__main__":
    main()
