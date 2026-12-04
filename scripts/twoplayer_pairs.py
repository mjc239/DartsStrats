#!/usr/bin/env python
"""
Phase 4 of the two-player pilot (docs/twoplayer-pilot.md): players who throw
differently.

For each pair of Phase 1 throws (A, B), the full leg (AsymmetricThreeDartLeg)
on each player's own candidate points (from results/twoplayer/pilot/throw_{id}.npz),
next to the race model from the two players' own visit-count distributions:

    WA_race = race(fA, fB): A to throw;   WB_race = race(fB, fA): B to throw.

Then the same full-grid decision check as twoplayer_analysis.py --full-grid,
once for each player as the thrower: turn regret of race plus lookahead, of the
one-player policy and of the switching rule (race at 181 or less), each priced
under the exact game, and the loss per leg, weighted by how often a leg (A
throwing first) starts a turn at each state.

Saved as it goes, like the pilot: checkpoints every 10 diagonals in
results/twoplayer/pairs/checkpoints/, each finished pair written atomically to
results/twoplayer/pairs/pair_{id}.npz, its check to check_{id}.npz and
checks.csv, and with --commit each is committed and pushed at once.

    python scripts/twoplayer_pairs.py --jobs 4 --commit           # solve, then check each
    python scripts/twoplayer_pairs.py --check-only --only 01
"""
import argparse
import os
import subprocess
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
warnings.filterwarnings("ignore")

from twoplayer_pilot import G, path as throw_path  # noqa: E402

OUT = os.path.join(ROOT, "results", "twoplayer", "pairs")
CKPT = os.path.join(OUT, "checkpoints")
M, U_LOW = 60, 181

# id, A, B (Phase 1 throw ids), why
PAIRS = [
    ("01", "01", "06", "pro against league: round 6 mm v round 19 mm"),
    ("02", "05", "09", "close match: round 9 mm v round 13 mm"),
    ("03", "09", "03", "same size, different tail: round 13 mm v heavy-tailed 13 mm"),
    ("04", "04", "11", "different shapes: tall 10 mm v wide 14 mm"),
    ("05", "06", "02", "two weaker players: round 19 mm v round 28 mm"),
    ("06", "07", "10", "everything different: heavy-tailed 8 mm v tall 20 mm"),
]


def _limit_threads():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def pair_path(pid):
    return os.path.join(OUT, f"pair_{pid}.npz")


def player(tid):
    """One Phase 1 throw: transitions on the full grid, its one-player model,
    its candidate points and its visit-count distribution (float64)."""
    from darts.race import visit_kernel, visit_pmf
    from darts.surrogate import solve_throw
    z = np.load(throw_path(tid))
    tr, m = solve_throw(z["u"])
    S0 = tr["allowed_scores"].astype(np.int64)
    o = np.argsort(S0)
    P, CP, S = tr["probs"][:, o], tr["checkout_probs"][:, o], S0[o]
    T = visit_kernel(P, CP, S, m, G)
    return dict(u=z["u"], label=str(z["label"]), P=P, CP=CP, S=S, m=m, keep=z["keep"], T=T, f=visit_pmf(T))


def solve(job):
    pid, ta, tb, why, every = job
    from darts.mdp_2player import AsymmetricThreeDartLeg
    from darts.race import race
    t0 = time.perf_counter()
    A, B = player(ta), player(tb)
    leg = AsymmetricThreeDartLeg(np.ascontiguousarray(A["P"][A["keep"]]), np.ascontiguousarray(A["CP"][A["keep"]]),
                                 np.ascontiguousarray(B["P"][B["keep"]]), np.ascontiguousarray(B["CP"][B["keep"]]),
                                 A["S"], G)
    print(f"[{pid}] {why}: {len(A['keep'])} + {len(B['keep'])} candidate points", flush=True)
    leg.solve(checkpoint_path=os.path.join(CKPT, f"pair_{pid}.npz"), checkpoint_every=every, resume=True)
    WA_race, WB_race = race(A["f"], B["f"]), race(B["f"], A["f"])
    secs = time.perf_counter() - t0
    tmp = pair_path(pid) + ".tmp.npz"
    np.savez_compressed(tmp, A=ta, B=tb, why=why, WA=leg.WA, WB=leg.WB, WA_race=WA_race, WB_race=WB_race,
                        policyA=leg.A.policy.astype(np.int16), policyB=leg.B.policy.astype(np.int16),
                        Y3A=leg.A.Y3.astype(np.float32), Y2A=leg.A.Y2.astype(np.float32),
                        Y3B=leg.B.Y3.astype(np.float32), Y2B=leg.B.Y2.astype(np.float32), seconds=secs)
    os.replace(tmp, pair_path(pid))
    ck = os.path.join(CKPT, f"pair_{pid}.npz")
    if os.path.exists(ck):
        os.remove(ck)
    return pid, secs


def occupancy_pair(TA, TB):
    """occA[a, b]: expected turns A starts on a with B on b; occB[b, a] likewise
    for B; A throws first from 501 v 501; the two players' visits independent."""
    a = np.zeros(G + 1); a[G] = 1.0           # A's n-th visit start
    b = np.zeros(G + 1); b[G] = 1.0           # B after n-1 visits
    occA, occB = np.zeros((G + 1, G + 1)), np.zeros((G + 1, G + 1))
    for _ in range(400):
        occA += np.outer(a, b)
        a_next = a @ TA; a_next[0] = 0.0
        occB += np.outer(b, a_next)
        b_next = b @ TB; b_next[0] = 0.0
        a, b = a_next, b_next
        if a.sum() < 1e-12 or b.sum() < 1e-12:
            break
    return occA, occB


def check(pid, u_stride=3, v_stride=10, vchunk=10):
    """Full-grid decisions for each player as the thrower (see the module docstring)."""
    from twoplayer_analysis import Turn
    t0 = time.perf_counter()
    z = np.load(pair_path(pid))
    A, B = player(str(z["A"])), player(str(z["B"]))
    occA, occB = occupancy_pair(A["T"], B["T"])
    vs = np.arange(G, 1, -v_stride)[::-1]
    us = list(range(2, min(U_LOW, G) + 1, u_stride)) + list(range(G, U_LOW, -10))[::-1]
    out, row = {}, dict(id=pid, A=str(z["A"]), B=str(z["B"]), why=str(z["why"]),
                        WA_501=float(z["WA"][G, G]), WA_race_501=float(z["WA_race"][G, G]),
                        WB_501=float(z["WB"][G, G]), WB_race_501=float(z["WB_race"][G, G]))
    for tag, me, W_me, W_opp, W_opp_race, occ in (("A", A, z["WA"], z["WB"], z["WB_race"], occA),
                                                  ("B", B, z["WB"], z["WA"], z["WA_race"], occB)):
        turn, m = Turn(me["P"], me["CP"], me["S"]), me["m"]
        R = {k: np.full((G + 1, G + 1), np.nan) for k in ("gain", "race", "one")}
        for u in us:
            fixed = {(w, 3): int(m.policy(w, 3, u)) for w in range(max(2, u - 2 * M), u + 1)}
            fixed.update({(w, 2): int(m.policy(w, 2, u)) for w in range(max(2, u - M), u + 1)})
            fixed[(u, 1)] = int(m.policy(u, 1, u))
            for c in range(0, len(vs), vchunk):
                v = vs[c:c + vchunk]
                end = 1.0 - W_opp.T[:, v]              # my turn ends on w, the opponent on v to throw
                pr, best = turn.plan_and_price(u, 1.0 - W_opp_race.T[:, v], end)
                po, _ = turn.plan_and_price(u, None, end, fixed=fixed)
                R["gain"][u, v] = best - W_me[u, v]
                R["race"][u, v] = best - pr
                R["one"][u, v] = best - po
        lo = np.zeros((G + 1, G + 1), bool)
        lo[:U_LOW + 1] = True
        R["rule"] = np.where(lo, R["race"], R["one"])
        for k, Rk in R.items():
            tot = 0.0
            for rows in (slice(2, U_LOW + 1), slice(U_LOW + 1, G + 1)):
                Rs, O = Rk[rows], occ[rows]
                ok = np.isfinite(Rs)
                if ok.any() and O[ok].sum() > 0:          # (a short game has no scoring phase)
                    tot += (Rs[ok] * O[ok]).sum() / O[ok].sum() * O.sum()
            row[f"{tag}_{k}_per_leg"] = float(tot)
            out[f"{tag}_{k}"] = Rk
        row[f"{tag}_turns_per_leg"] = float(occ.sum())
        out[f"occ{tag}"] = occ
    D = np.abs(z["WA"] - z["WA_race"])[2:, 2:]
    row.update(WA_mean_abs_diff=float(D.mean()), WA_max_abs_diff=float(D.max()),
               seconds=round(time.perf_counter() - t0))
    np.savez_compressed(os.path.join(OUT, f"check_{pid}.npz"), **out)
    return row


def git_commit(files, msg):
    run = lambda *a: subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True)
    for _ in range(5):
        run("add", *files)
        r = run("commit", "-m", msg + "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
                "Claude-Session: https://claude.ai/code/session_01KExofmh4vRSgpCXojqajKY", "--", *files)
        if r.returncode == 0:
            break
        time.sleep(3)
    branch = run("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    for wait in (0, 2, 4, 8, 16):
        time.sleep(wait)
        if run("push", "-u", "origin", branch).returncode == 0:
            return True
    return False


def run_check(pid):
    """Check one pair and append it to checks.csv (in the main process)."""
    import pandas as pd
    row = check(pid)
    csv = os.path.join(OUT, "checks.csv")
    old = pd.read_csv(csv, dtype={"id": str, "A": str, "B": str}) if os.path.exists(csv) else pd.DataFrame(columns=["id"])
    pd.concat([old[old.id != pid], pd.DataFrame([row])]).sort_values("id").to_csv(csv, index=False)
    return row


def solve_and_check(job):
    pid, secs = solve(job)
    return pid, secs, check(pid)


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--checkpoint-every", type=int, default=10)
    ap.add_argument("--commit", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(CKPT, exist_ok=True)
    rel = lambda p: os.path.relpath(p, ROOT)
    csv = os.path.join(OUT, "checks.csv")

    if args.check_only:
        for pid, *_ in PAIRS:
            if (not args.only or pid in args.only) and os.path.exists(pair_path(pid)):
                print(run_check(pid), flush=True)
        return

    todo = [(p, a, b, w, args.checkpoint_every) for p, a, b, w in PAIRS
            if (not args.only or p in args.only) and not os.path.exists(os.path.join(OUT, f"check_{p}.npz"))]
    print(f"{len(todo)} pairs to do: {', '.join(t[0] for t in todo)}", flush=True)
    t0 = time.perf_counter()
    with Pool(args.jobs, initializer=_limit_threads, maxtasksperchild=1) as pool:
        for pid, secs, row in pool.imap_unordered(solve_and_check, todo):
            old = pd.read_csv(csv, dtype={"id": str, "A": str, "B": str}) if os.path.exists(csv) \
                else pd.DataFrame(columns=["id"])
            pd.concat([old[old.id != pid], pd.DataFrame([row])]).sort_values("id").to_csv(csv, index=False)
            print(f"[{pid}] solved in {secs / 60:.0f} min and checked: A first wins {row['WA_501']:.4f} "
                  f"(race {row['WA_race_501']:.4f}); per leg, A: rule {row['A_rule_per_leg']:.5f}, race "
                  f"{row['A_race_per_leg']:.5f}, one-player {row['A_one_per_leg']:.5f}; B: rule "
                  f"{row['B_rule_per_leg']:.5f}, race {row['B_race_per_leg']:.5f}, one-player "
                  f"{row['B_one_per_leg']:.5f} ({(time.perf_counter() - t0) / 60:.0f} min)", flush=True)
            if args.commit:
                ok = git_commit([rel(pair_path(pid)), rel(os.path.join(OUT, f"check_{pid}.npz")), rel(csv)],
                                f"Two-player pilot: pair {pid} solved and checked")
                print(f"[{pid}] {'committed and pushed' if ok else 'push failed'}", flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
