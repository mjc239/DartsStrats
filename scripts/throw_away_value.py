#!/usr/bin/env python
"""
What is a deliberate miss worth?

Baird (JORS 2020) lets the player aim far off the board, which scores zero for
certain. The aiming grid here stops a little outside the double ring, so it has
no such action. A bust sends the player back to the score the visit started on,
so a weak player left on a small double, with a big visit start, can do better
throwing the dart away than going for the double: the miss keeps the score for
the next visit, where a bust costs only that visit. Baird's example is a player
of his weakest class (80 mm) on 8 with the visit started on 128.

For each sigma this solves the visit-counting game twice, with and without the
throw-away action (``transition_arrays(..., throw_away=True)``), on the
Darts Aim Advisor's grid (512 pixels, 3.52 mm stride, 20 mm margin), and reports:

    visits     expected visits to finish from 501, with the action
    saved      visits it saves from 501
    states     dart-2 and dart-3 states (u, visit start) where it is the best aim
    best gain  the most it saves in a single state, and where

Every solve uses the padded (linear) convolution, so that a wide dart leaving
the board image is a miss rather than wrapping round to the far side.

Usage:
    python scripts/throw_away_value.py                 # 10 20 33 40 50 65 80
    python scripts/throw_away_value.py --sigmas 50 80
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from darts.mdp_3turn import ThreeDartMDP  # noqa: E402
from darts.transitions import transition_arrays  # noqa: E402

GAME_START = 501


def solve(P, CP, S):
    return ThreeDartMDP(P, CP, S, GAME_START, dart_cost=0.0, turn_cost=1.0).solve()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigmas", type=float, nargs="*", default=[10, 20, 33, 40, 50, 65, 80])
    ap.add_argument("--board-pixels", type=int, default=512)
    args = ap.parse_args()

    print(f"{'sigma':>6} {'visits':>8} {'saved':>7} {'states':>7}  best gain")
    for sigma in args.sigmas:
        t0 = time.perf_counter()
        tr = transition_arrays(args.board_pixels, sigma, margin_mm=20.0, point_stride=4,
                               pad=True, throw_away=True)
        order = np.argsort(tr["allowed_scores"])
        S = tr["allowed_scores"].astype(np.int64)[order]
        P, CP = tr["probs"][:, order], tr["checkout_probs"][:, order]
        miss = tr["throw_away"]
        without = solve(P[:miss], CP[:miss], S)
        with_ = solve(P, CP, S)

        used = []
        for d, tab in ((2, with_.pol2low), (3, with_.pol3low)):
            for s, u in zip(*np.nonzero(np.asarray(tab) == miss)):
                used.append((int(u), d, int(s)))
        for d, tab in ((1, with_.pol1), (2, with_.pol2tab), (3, with_.pol3tab)):
            # never seen: listed so that a change would show up
            used += [(int(u), d, None) for u in np.flatnonzero(np.asarray(tab) == miss)]

        best = (0.0, None)
        for u, d, s in used:
            if s is None:
                continue
            q = with_.q_values(u, d, s)  # negative visits
            best = max(best, (float(q[miss] - q[:miss].max()), (u, d, s)))
        saved = float(with_.V1[GAME_START] - without.V1[GAME_START])
        where = f"{best[0]:.3f} at (u, d, s) = {best[1]}" if best[1] else "-"
        print(f"{sigma:6.1f} {-with_.V1[GAME_START]:8.3f} {saved:7.4f} {len(used):7d}  {where}"
              f"   [{time.perf_counter() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
