#!/usr/bin/env python
"""
Phase 2 of the two-player pilot (docs/twoplayer-pilot.md): when should advice
use race plus one-turn lookahead, and when the one-player policy?

Neither wins everywhere: race plus lookahead is far better when a finish is
near, but in the scoring phase its uneven errors across the scores a turn can
end on can make it worse than ignoring the opponent. A *switching rule* uses
race plus lookahead when its condition on (my score u, opponent's score v)
holds, and the one-player policy otherwise.

Each rule is scored on every throw by its loss per leg, from the full-grid turn
regrets stored by `twoplayer_analysis.py --full-grid` (full_grid_{id}.npz),
weighted by occupancy exactly as there (separately below and above 181, each
the occupancy-weighted mean over the sampled states times the turns a leg
spends in that region).

Writes results/twoplayer/pilot/rules.csv (one row per throw and rule).

    python scripts/twoplayer_rules.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from twoplayer_pilot import G, OUT, PILOT  # noqa: E402

U_LOW = 181


def rules():
    """name -> function (u, v grids) -> True where race plus lookahead is used."""
    out = {"one-player always": lambda u, v: np.zeros_like(u, bool),
           "race always": lambda u, v: np.ones_like(u, bool)}
    for U in (60, 100, 130, 160, 181, 201, 221, 241, 261):
        out[f"race if u <= {U}"] = lambda u, v, U=U: u <= U
    for V in (60, 100, 130, 170):
        out[f"race if v <= {V}"] = lambda u, v, V=V: v <= V
        for U in (100, 130, 160, 181):
            out[f"race if u <= {U} or v <= {V}"] = lambda u, v, U=U, V=V: (u <= U) | (v <= V)
            out[f"race if u <= {U} and v <= {V}"] = lambda u, v, U=U, V=V: (u <= U) & (v <= V)
    return out


def per_leg(R, occ):
    total = 0.0
    for rows in (slice(2, U_LOW + 1), slice(U_LOW + 1, G + 1)):
        Rs, O = R[rows], occ[rows]
        ok = np.isfinite(Rs)
        total += (Rs[ok] * O[ok]).sum() / O[ok].sum() * O.sum()
    return float(total)


def main():
    import pandas as pd
    u, v = np.meshgrid(np.arange(G + 1), np.arange(G + 1), indexing="ij")
    rows = []
    for tid, label, _ in PILOT:
        f = os.path.join(OUT, f"full_grid_{tid}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        for name, rule in rules().items():
            use = rule(u, v)
            R = np.where(use, z["R_race"], z["R_one"])
            rows.append(dict(id=tid, label=label, rule=name, per_leg=per_leg(R, z["occ"])))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "rules.csv"), index=False)
    t = df.pivot(index="rule", columns="id", values="per_leg")
    t["mean"], t["worst"] = t.mean(axis=1), t.max(axis=1)
    pd.set_option("display.width", 250)
    print(f"{t.shape[1] - 2} throws; loss per leg (win probability), best rules by mean")
    print((t.sort_values("mean") * 1e4).round(1).head(15).to_string())
    print("\nbest by worst throw")
    print((t.sort_values("worst") * 1e4).round(1).head(5).to_string())


if __name__ == "__main__":
    main()
