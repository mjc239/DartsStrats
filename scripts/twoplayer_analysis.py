#!/usr/bin/env python
"""
Phase 2 of the two-player pilot (docs/twoplayer-pilot.md): how good are cheap
decisions, measured against the full game?

For each solved throw (results/twoplayer/pilot/throw_{id}.npz), and every start
of a turn (u, v) with the thrower on u (all u up to 181, where busts are
possible, and every 20th above), it plans the whole turn, all three darts, with
the full game's rules but an approximate win probability at the end of the turn:

* one-player:  the one-player visits policy, which ignores the opponent;
* race:        the best turn given the race's win probabilities after it
               (race plus one-turn lookahead);
* exact:       the best turn given the exact ones (the solver's own policy).

Each plan is then priced under the exact game. The **turn regret** of a plan is
the win probability it gives up against the exact plan, playing perfectly from
the next turn on. The exact plan priced this way must reproduce the solver's
W[u, v], which checks the whole computation.

Occupancy weights: how often a leg from 501 v 501 starts a turn at (u, v),
from each player's one-player visit kernel (darts.race) as if the two were
independent. Regrets are reported plain and occupancy-weighted.

Writes results/twoplayer/pilot/analysis_{id}.npz (regret and occupancy tables)
and decisions.csv (one row per throw).

    python scripts/twoplayer_analysis.py [--jobs 4] [--only 01 02]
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

from twoplayer_pilot import G, OUT, PILOT, path  # noqa: E402

M = 60            # largest dart
U_LOW = 181       # busts are possible from here down
VCHUNK = 125


def _limit_threads():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


class Turn:
    """Plans and prices one turn on a fixed set of aiming points."""

    def __init__(self, P, CP, S):
        self.P, self.S = P, S
        self.k_valid = np.array([np.searchsorted(S, w - 2, side="right") for w in range(G + 1)])
        self.co = np.zeros((G + 1, P.shape[0]))
        for j, s in enumerate(S):
            if s <= G:
                self.co[s] = CP[:, j]
        cum = np.vstack([np.zeros((1, P.shape[0])), np.cumsum(P.T, axis=0)])
        self.bust = np.stack([1.0 - cum[self.k_valid[w]] for w in range(G + 1)]) - self.co

    def _q(self, ws, nxt, end_u):
        """Q[a, i, v] for a dart thrown from score ws[i], where nxt[w] (by score,
        shape (G+1, nv)) is the value of landing on w, and a bust is worth end_u[v]."""
        S, nv = self.S, nxt.shape[1]
        C = np.zeros((len(S), len(ws), nv))
        for i, w in enumerate(ws):
            k = self.k_valid[w]
            C[:k, i] = nxt[w - S[:k]]
        Q = (self.P @ C.reshape(len(S), -1)).reshape(-1, len(ws), nv)
        return Q + self.co[ws].T[:, :, None] + self.bust[ws].T[:, :, None] * end_u[None, None, :]

    def plan_and_price(self, u, end_plan, end_true, fixed=None):
        """
        The turn from u, planned with end_plan and priced with end_true. Both are
        (G+1, nv): the value of the turn ending on each score, for each opponent
        score. fixed: {(score, dart): aim} to use instead of planning.
        Returns (value of the plan under end_true, optimal value under end_true), each (nv,).
        """
        nv = end_true.shape[1]
        same = end_plan is end_true          # only the optimum is wanted

        def stage(ws, dart, nxt_true, nxt_priced, nxt_plan):
            Qt = self._q(ws, nxt_true, end_true[u])
            Qp = Qt if (same or nxt_priced is nxt_true) else self._q(ws, nxt_priced, end_true[u])
            if same:
                a, vplan = Qt.argmax(axis=0), Qt.max(axis=0)
            elif fixed is None:
                Qplan = self._q(ws, nxt_plan, end_plan[u])
                a, vplan = Qplan.argmax(axis=0), Qplan.max(axis=0)
            else:
                a, vplan = np.array([fixed[(w, dart)] for w in ws])[:, None].repeat(nv, 1), None
            return Qt.max(axis=0), np.take_along_axis(Qp, a[None], 0)[0], vplan

        def by_score(vals, ws):
            if vals is None:
                return None
            out = np.zeros((G + 1, nv))
            out[ws] = vals
            return out

        w3 = np.arange(max(2, u - 2 * M), u + 1)
        w2 = np.arange(max(2, u - M), u + 1)
        t3, p3, l3 = stage(w3, 3, end_true, end_true, end_plan)
        t2, p2, l2 = stage(w2, 2, by_score(t3, w3), by_score(p3, w3), by_score(l3, w3))
        t1, p1, _ = stage(np.array([u]), 1, by_score(t2, w2), by_score(p2, w2), by_score(l2, w2))
        return p1[0], t1[0]


def occupancy(T):
    """occ[u, v]: expected number of turns started at (u, v) by the player on u,
    in a leg from 501 v 501 in which that player throws first (independent visits)."""
    a = np.zeros(G + 1); a[G] = 1.0          # first thrower's n-th visit start
    b = np.zeros(G + 1); b[G] = 1.0          # second thrower's state after n-1 visits
    occ_first = np.zeros((G + 1, G + 1))
    occ_second = np.zeros((G + 1, G + 1))
    Tc = T[:, 1:]
    for _ in range(400):
        occ_first += np.outer(a, b)          # first thrower to throw: a at u, b at v
        a_next = a @ T; a_next[0] = 0.0      # first thrower after n visits, not finished
        occ_second += np.outer(b, a_next)    # second thrower's n-th turn: b at u, a_next at v
        b_next = b @ T; b_next[0] = 0.0
        a, b = a_next, b_next
        if a.sum() < 1e-12 or b.sum() < 1e-12:
            break
    return occ_first, occ_second


def setup(tid):
    """The solved throw, its transitions and one-player model, and a Turn on its candidate points."""
    from darts.surrogate import solve_throw
    z = np.load(path(tid))
    tr, m = solve_throw(z["u"])
    S0 = tr["allowed_scores"].astype(np.int64)
    o = np.argsort(S0)
    P, CP, S = tr["probs"][:, o], tr["checkout_probs"][:, o], S0[o]
    keep = z["keep"]
    turn = Turn(np.ascontiguousarray(P[keep]), np.ascontiguousarray(CP[keep]), S)
    return z, (P, CP, S), m, turn


def turn_regret(turn, W, plans, us, vs, m=None, keep=None):
    """
    Turn regret, under the exact W, of planning each turn with each table in
    plans ({name: W_plan}); with m and keep, also of the one-player policy
    ("one"). Returns ({name: R[u, v]}, worst |exact plan - W|, the check).
    """
    end_exact = 1.0 - W.T[:, vs]          # [w, v]: my turn ends on w, opponent on v to throw
    ends = {k: 1.0 - Wp.T[:, vs] for k, Wp in plans.items()}
    R = {k: np.full((G + 1, G + 1), np.nan) for k in list(plans) + (["one"] if m is not None else [])}
    pos = None if keep is None else {int(k): i for i, k in enumerate(keep)}
    check = 0.0
    for u in us:
        if m is not None:
            fixed = {(w, 3): pos[int(m.policy(w, 3, u))] for w in range(max(2, u - 2 * M), u + 1)}
            fixed.update({(w, 2): pos[int(m.policy(w, 2, u))] for w in range(max(2, u - M), u + 1)})
            fixed[(u, 1)] = pos[int(m.policy(u, 1, u))]
        for c in range(0, len(vs), VCHUNK):
            sl = slice(c, c + VCHUNK)
            best = None
            for k, end in ends.items():
                pr, best = turn.plan_and_price(u, end[:, sl], end_exact[:, sl])
                R[k][u, vs[sl]] = best - pr
            if m is not None:
                po, best = turn.plan_and_price(u, None, end_exact[:, sl], fixed=fixed)
                R["one"][u, vs[sl]] = best - po
            check = max(check, float(np.abs(best - W[u, vs[sl]]).max()))
    return R, check


def analyse(tid):
    from darts.race import visit_kernel
    t0 = time.perf_counter()
    z, (P, CP, S), m, turn = setup(tid)
    W, Wr = z["W"], z["W_race"]
    occ1, occ2 = occupancy(visit_kernel(P, CP, S, m, G))
    occ = occ1 + occ2
    vs = np.arange(2, G + 1)
    us = list(range(2, min(U_LOW, G) + 1)) + list(range(U_LOW + 20, G + 1, 20))
    R, check = turn_regret(turn, W, {"race": Wr}, us, vs, m=m, keep=z["keep"])
    R_race, R_one = R["race"], R["one"]
    np.savez_compressed(os.path.join(OUT, f"analysis_{tid}.npz"), R_race=R_race, R_one=R_one, occ=occ,
                        us=np.array(us))

    def stats(R, rows):
        sub, w = R[rows][:, 2:], occ[rows][:, 2:]
        ok = np.isfinite(sub)
        return float(sub[ok].mean()), float((sub[ok] * w[ok]).sum() / w[ok].sum()), float(sub[ok].max())
    low = np.arange(2, min(U_LOW, G) + 1)
    D = W - Wr
    reach = occ[2:, 2:] > 1e-6
    row = dict(id=tid, check=check, seconds=round(time.perf_counter() - t0),
               race_mean_abs=float(np.abs(D[2:, 2:]).mean()),
               race_weighted_abs=float((np.abs(D) * occ)[2:, 2:].sum() / occ[2:, 2:].sum()),
               race_max_abs_reachable=float(np.abs(D[2:, 2:])[reach].max()))
    for name, R in (("race", R_race), ("one", R_one)):
        a, b, c = stats(R, low)
        row.update({f"{name}_regret_mean": a, f"{name}_regret_weighted": b, f"{name}_regret_max": c})
        row[f"{name}_regret_max_reachable"] = float(np.nanmax(np.where(occ[low][:, 2:] > 1e-6, R[low][:, 2:], np.nan)))
        hi = np.array([u for u in us if u > U_LOW], dtype=int)
        if len(hi):
            row[f"{name}_regret_high_mean"] = float(np.nanmean(R[hi][:, 2:]))
            row[f"{name}_regret_high_max"] = float(np.nanmax(R[hi][:, 2:]))
    print(f"[{tid}] check {check:.1e}; race regret mean {row['race_regret_mean']:.2e} weighted "
          f"{row['race_regret_weighted']:.2e} max {row['race_regret_max']:.4f}; one-player mean "
          f"{row['one_regret_mean']:.2e} weighted {row['one_regret_weighted']:.2e} max {row['one_regret_max']:.4f} "
          f"({row['seconds']}s)", flush=True)
    return row


def turn_aims(turn, u, end):
    """Every aim the best turn from u uses (any dart, any score on the way), given
    end (G+1, nv): the value of the turn ending on each score."""
    nv = end.shape[1]
    used = set()

    def by_score(vals, ws):
        out = np.zeros((G + 1, nv))
        out[ws] = vals
        return out

    w3 = np.arange(max(2, u - 2 * M), u + 1)
    w2 = np.arange(max(2, u - M), u + 1)
    Q3 = turn._q(w3, end, end[u])
    used.update(np.unique(Q3.argmax(axis=0)).tolist())
    Q2 = turn._q(w2, by_score(Q3.max(axis=0), w3), end[u])
    used.update(np.unique(Q2.argmax(axis=0)).tolist())
    Q1 = turn._q(np.array([u]), by_score(Q2.max(axis=0), w2), end[u])
    used.update(np.unique(Q1.argmax(axis=0)).tolist())
    return used


def full_grid_check(tid, u_stride=3, v_stride=10, vchunk=10):
    """
    Decisions on the whole aiming grid, at a sample of turn starts (every
    u_stride-th score up to 181, every 10th above, down from 501; every
    v_stride-th opponent score, down from 501). With the solved W as the value after the turn:

    * gain: the best turn over all 9,041 points against the solver's W, so how
      much solving on the candidate points left behind;
    * full-grid turn regret of race plus lookahead and of the one-player policy,
      against that best turn. These do not depend on which points were
      candidates, so they are the fair version of analyse()'s regrets.
    """
    t0 = time.perf_counter()
    z, (P, CP, S), m, _ = setup(tid)
    W, Wr = z["W"], z["W_race"]
    turn = Turn(P, CP, S)
    vs = np.arange(G, 1, -v_stride)[::-1]                    # includes 501
    us = list(range(2, min(U_LOW, G) + 1, u_stride)) + list(range(G, U_LOW, -10))[::-1]
    gain = np.full((G + 1, G + 1), np.nan)
    R_race = np.full((G + 1, G + 1), np.nan)
    R_one = np.full((G + 1, G + 1), np.nan)
    for u in us:
        fixed = {(w, 3): int(m.policy(w, 3, u)) for w in range(max(2, u - 2 * M), u + 1)}
        fixed.update({(w, 2): int(m.policy(w, 2, u)) for w in range(max(2, u - M), u + 1)})
        fixed[(u, 1)] = int(m.policy(u, 1, u))
        for c in range(0, len(vs), vchunk):
            v = vs[c:c + vchunk]
            end = 1.0 - W.T[:, v]
            pr, best = turn.plan_and_price(u, 1.0 - Wr.T[:, v], end)
            po, _ = turn.plan_and_price(u, None, end, fixed=fixed)
            gain[u, v] = best - W[u, v]
            R_race[u, v] = best - pr
            R_one[u, v] = best - po
    from darts.race import visit_kernel
    occ1, occ2 = occupancy(visit_kernel(P, CP, S, m, G))
    occ = occ1 + occ2
    np.savez_compressed(os.path.join(OUT, f"full_grid_{tid}.npz"), gain=gain, R_race=R_race, R_one=R_one, occ=occ)
    lo = np.zeros(G + 1, bool)
    lo[2:min(U_LOW, G) + 1] = True

    def per_leg(R, rows):
        """Expected loss in a leg from 501 v 501 if this advice is taken in every
        turn there: the occupancy-weighted mean over the sampled states, times the
        turns a leg spends in the region."""
        Rs, O = R[rows], occ[rows]
        ok = np.isfinite(Rs)
        return float((Rs[ok] * O[ok]).sum() / O[ok].sum() * O.sum())

    row = dict(id=tid, seconds=round(time.perf_counter() - t0), states=int(np.isfinite(gain).sum()),
               turns_per_leg=float(occ.sum()), gain_mean=float(np.nanmean(gain)), gain_max=float(np.nanmax(gain)),
               gain_per_leg=per_leg(gain, lo) + per_leg(gain, ~lo))
    for name, R in (("race", R_race), ("one", R_one)):
        row[f"{name}_regret_mean"] = float(np.nanmean(R[lo]))
        row[f"{name}_regret_p99"] = float(np.nanpercentile(R[lo], 99))
        row[f"{name}_regret_max"] = float(np.nanmax(R[lo]))
        row[f"{name}_regret_high_mean"] = float(np.nanmean(R[~lo]))
        row[f"{name}_regret_high_max"] = float(np.nanmax(R[~lo]))
        row[f"{name}_per_leg_finish"] = per_leg(R, lo)
        row[f"{name}_per_leg_scoring"] = per_leg(R, ~lo)
        row[f"{name}_per_leg"] = row[f"{name}_per_leg_finish"] + row[f"{name}_per_leg_scoring"]
    return row


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--full-grid", action="store_true",
                    help="instead: check the candidate points against the full aiming grid")
    args = ap.parse_args()
    if args.full_grid:
        ids = [t for t, *_ in PILOT if os.path.exists(path(t)) and (not args.only or t in args.only)]
        csv = os.path.join(OUT, "full_grid_check.csv")
        old = pd.read_csv(csv, dtype={"id": str}) if os.path.exists(csv) else pd.DataFrame(columns=["id"])
        with Pool(args.jobs, initializer=_limit_threads) as pool:
            for row in pool.imap_unordered(full_grid_check, ids):
                print(row, flush=True)
                old = pd.concat([old[old.id != row["id"]], pd.DataFrame([row])]).sort_values("id")
                old.to_csv(csv, index=False)
        return
    ids = [t for t, *_ in PILOT if os.path.exists(path(t)) and (not args.only or t in args.only)]
    csv = os.path.join(OUT, "decisions.csv")
    old = pd.read_csv(csv, dtype={"id": str}) if os.path.exists(csv) else pd.DataFrame(columns=["id"])
    ids = [t for t in ids if t not in set(old.id) or args.only]
    with Pool(args.jobs, initializer=_limit_threads) as pool:
        for row in pool.imap_unordered(analyse, ids):
            old = pd.concat([old[old.id != row["id"]], pd.DataFrame([row])]).sort_values("id")
            old.to_csv(csv, index=False)


if __name__ == "__main__":
    main()
