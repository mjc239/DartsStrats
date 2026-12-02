#!/usr/bin/env python
"""
The two-player surrogate pilot (docs/twoplayer-pilot.md): full two-player
solves of a 501 leg for a spread of throws, each next to its race model.

For every throw (the surrogate's coordinates, darts.surrogate: size, shape,
lean, tail) both players throw the same way, and this computes

* the one-player visits solve on the shared aiming grid (darts.surrogate);
* the race model (darts.race): each player's exact visit-count distribution
  under that policy, and W_race[u, v] = P(N(u) <= N(v));
* the full zero-sum game (darts.mdp_2player.ThreeDartLeg) on the reduced set
  of candidate aiming points, seeded by the visits and darts objectives.

The solves are long (tens of minutes each), so everything is saved as it goes:

* each solve checkpoints every --checkpoint-every diagonals to
  results/twoplayer/pilot/checkpoints/ and resumes from there when rerun;
* each finished throw is written atomically to
  results/twoplayer/pilot/throw_{id}.npz, and summary.csv is rebuilt;
* with --commit, each finished throw is committed and pushed at once, so a
  container that is reclaimed loses at most the solves still running.

Rerunning the same command skips finished throws and resumes the rest.

    python scripts/twoplayer_pilot.py --jobs 4 --commit
    python scripts/twoplayer_pilot.py --only 01 02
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
warnings.filterwarnings("ignore")

OUT = os.path.join(ROOT, "results", "twoplayer", "pilot")
CKPT = os.path.join(OUT, "checkpoints")
G = 501


def throw(size, ratio=1.0, lean_deg=0.0, nu=None):
    """(size mm, major : minor, lean of the major axis from horizontal, nu) -> u."""
    e, phi = np.log(ratio), np.radians(lean_deg)
    return np.array([np.log(size), e * np.cos(2 * phi), e * np.sin(2 * phi), 0.0 if nu is None else 1.0 / nu])


# id, label, u. Listed in the order they are solved: the first four span the
# region, so a first look is possible while the rest run.
PILOT = [
    ("01", "round 6 mm", throw(6)),
    ("02", "round 28 mm", throw(28)),
    ("03", "heavy-tailed 13 mm (nu 2.5)", throw(13, nu=2.5)),
    ("04", "tall 10 mm (1.6 : 1)", throw(10, 1.6, 90)),
    ("05", "round 9 mm", throw(9)),
    ("06", "round 19 mm", throw(19)),
    ("07", "heavy-tailed 8 mm (nu 2.5)", throw(8, nu=2.5)),
    ("08", "heavy-tailed 22 mm (nu 2.5)", throw(22, nu=2.5)),
    ("09", "round 13 mm", throw(13)),
    ("10", "tall 20 mm (1.6 : 1, nu 5)", throw(20, 1.6, 90, nu=5)),
    ("11", "wide 14 mm (1.6 : 1)", throw(14, 1.6, 0)),
    ("12", "leaning 16 mm (1.6 : 1 at 45 deg, nu 5)", throw(16, 1.6, 45, nu=5)),
]


def _limit_threads():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def path(tid):
    return os.path.join(OUT, f"throw_{tid}.npz")


def solve(job):
    tid, label, u, every = job
    from darts.mdp_2player import ThreeDartLeg, candidate_points
    from darts.mdp_3turn import ThreeDartMDP
    from darts.race import race, visit_distribution
    from darts.surrogate import solve_throw

    t0 = time.perf_counter()
    tr, m = solve_throw(u)                                    # the visits objective
    S0 = tr["allowed_scores"].astype(np.int64)
    o = np.argsort(S0)
    P, CP, S = tr["probs"][:, o], tr["checkout_probs"][:, o], S0[o]
    md = ThreeDartMDP(P, CP, S, G, dart_cost=1.0, turn_cost=0.0).solve()
    keep = candidate_points(P, CP, S, sigmas_models=[m, md], game_start=G)
    f = visit_distribution(P, CP, S, m, G)
    W_race = race(f, f)
    t_one = time.perf_counter() - t0
    print(f"[{tid}] {label}: {len(keep)} candidate points; race W(501, 501) = {W_race[G, G]:.4f} "
          f"({t_one:.0f}s)", flush=True)

    leg = ThreeDartLeg(np.ascontiguousarray(P[keep]), np.ascontiguousarray(CP[keep]), S, G)
    leg.solve(checkpoint_path=os.path.join(CKPT, f"throw_{tid}.npz"), checkpoint_every=every, resume=True)
    secs = time.perf_counter() - t0
    D = leg.W - W_race
    tmp = path(tid) + ".tmp.npz"
    np.savez_compressed(
        tmp, u=u, label=label, W=leg.W, W_race=W_race, policy=leg.policy.astype(np.int16),
        Y3=leg.Y3.astype(np.float32), Y2=leg.Y2.astype(np.float32),
        visits_pmf=f.astype(np.float32), visits=-m.V1, keep=keep, points=tr["points"][keep],
        allowed_scores=S, seconds=secs)
    os.replace(tmp, path(tid))
    ck = os.path.join(CKPT, f"throw_{tid}.npz")
    if os.path.exists(ck):
        os.remove(ck)
    return dict(id=tid, label=label, n_points=len(keep), W_501=leg.W[G, G], W_race_501=W_race[G, G],
                mean_abs_diff=float(np.abs(D[2:, 2:]).mean()), max_abs_diff=float(np.abs(D[2:, 2:]).max()),
                minutes=round(secs / 60, 1))


def summary():
    import pandas as pd
    rows = []
    for tid, label, _ in PILOT:
        if os.path.exists(path(tid)):
            z = np.load(path(tid))
            D = z["W"] - z["W_race"]
            rows.append(dict(id=tid, label=label, log_size=z["u"][0], e1=z["u"][1], e2=z["u"][2], tau=z["u"][3],
                             n_points=len(z["keep"]), W_501=z["W"][G, G], W_race_501=z["W_race"][G, G],
                             mean_abs_diff=np.abs(D[2:, 2:]).mean(), max_abs_diff=np.abs(D[2:, 2:]).max(),
                             minutes=round(float(z["seconds"]) / 60, 1)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "summary.csv"), index=False)


def commit(tid, label):
    """Commit and push one finished throw (retrying the push), so it survives the container."""
    files = [os.path.relpath(path(tid), ROOT), os.path.relpath(os.path.join(OUT, "summary.csv"), ROOT)]
    run = lambda *a: subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True)
    run("add", *files)
    r = run("commit", "-m", f"Two-player pilot: throw {tid} ({label})\n\n"
            "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
            "Claude-Session: https://claude.ai/code/session_01KExofmh4vRSgpCXojqajKY", "--", *files)
    if r.returncode:
        print(f"[{tid}] commit failed: {r.stdout}{r.stderr}", flush=True)
        return
    branch = run("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    for wait in (0, 2, 4, 8, 16):
        time.sleep(wait)
        r = run("push", "-u", "origin", branch)
        if r.returncode == 0:
            print(f"[{tid}] committed and pushed", flush=True)
            return
    print(f"[{tid}] push failed: {r.stderr}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--only", nargs="*", help="throw ids to solve (default: all)")
    ap.add_argument("--checkpoint-every", type=int, default=10, help="diagonals between checkpoints")
    ap.add_argument("--commit", action="store_true", help="commit and push each finished throw")
    args = ap.parse_args()
    os.makedirs(CKPT, exist_ok=True)

    todo = [(t, l, u, args.checkpoint_every) for t, l, u in PILOT
            if (not args.only or t in args.only) and not os.path.exists(path(t))]
    print(f"{len(todo)} throws to solve: {', '.join(t for t, *_ in todo)}", flush=True)
    t0 = time.perf_counter()
    with Pool(args.jobs, initializer=_limit_threads, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(solve, todo):
            summary()
            print(f"[{r['id']}] done in {r['minutes']} min: W(501, 501) {r['W_501']:.4f} against race "
                  f"{r['W_race_501']:.4f}; |W - W_race| mean {r['mean_abs_diff']:.5f}, max {r['max_abs_diff']:.4f} "
                  f"({(time.perf_counter() - t0) / 60:.0f} min)", flush=True)
            if args.commit:
                commit(r["id"], r["label"])
    summary()
    print("all done", flush=True)


if __name__ == "__main__":
    main()
