# The two-player surrogate pilot

Plan and running log for roadmap §3.3. Started 2 December 2026. This file is
updated as each phase finishes, so a new session can pick up from here.

## The question

The app gives one-player advice: minimise your own visits. In a real leg the
opponent's score matters, and the full two-player game (`ThreeDartLeg`) costs
about 15 minutes or more per throw to solve, far too slow for an app or for
fitting a player. Can it be made cheap?

There are three candidates, in order of preference:

1. **The race model alone** (`darts/race.py`). Each player plays their one-player
   policy and the leg is a race between two independent visit counts. Seconds
   to compute, and it already handles players of different standards. A first
   look at one throw (15 mm round) found it within 0.001 win probability on
   average.
2. **Race plus one-turn lookahead.** Choose this turn's darts with the full game's
   rules but the race's win probabilities after the turn. Still cheap, and it
   lets the advice react to the opponent ("they are on 40, so go for it").
3. **A surrogate for the correction** `D = W - W_race`, notebook 28's
   compress-then-regress applied to D, with solves chosen by integrated variance
   (notebook 30). Only needed if 1 and 2 are not good enough.

The pilot measures whether 1 or 2 suffice, and if not, whether 3 is feasible.

## Phases

Each phase ends with a decision. The plan after a decision point is a default,
not a commitment.

### Phase 0: tooling (done 2 Dec)

* `darts/race.py`: visit kernel, visit-count distributions, race probabilities.
  Tested against the one-player solver's expected visits and against a
  dart-by-dart simulation (`tests/test_race.py`).
* `scripts/twoplayer_pilot.py`: per throw, the one-player solves, the race and
  the full game on the candidate aiming points. Checkpoints every 10 diagonals,
  writes each finished throw atomically, and with `--commit` commits and
  pushes each one as it finishes. Rerunning resumes.

### Phase 1: twelve full solves

Both players throw the same way. Throws in the surrogate's coordinates:

| id | throw | why |
|---|---|---|
| 01 | round 6 mm | tight edge |
| 02 | round 28 mm | wide edge |
| 03 | heavy-tailed 13 mm, ν 2.5 | tail (pairs with 09) |
| 04 | tall 10 mm, 1.6 : 1 | shape |
| 05 | round 9 mm | size ladder |
| 06 | round 19 mm | size ladder |
| 07 | heavy-tailed 8 mm, ν 2.5 | tail, tight |
| 08 | heavy-tailed 22 mm, ν 2.5 | tail, wide |
| 09 | round 13 mm | size ladder; pairs with 03 |
| 10 | tall 20 mm, 1.6 : 1, ν 5 | shape and tail |
| 11 | wide 14 mm, 1.6 : 1 | the other shape |
| 12 | leaning 16 mm, 1.6 : 1 at 45°, ν 5 | lean |

The first four span the region, so the first look (Phase 2a) can start while the
other eight run. The stored 15 mm solve (`results/leg3_501_sigma15.npz`, on a
slightly different grid) is a free thirteenth throw and a check on the grid.

Saved to `results/twoplayer/pilot/` (`throw_{id}.npz`, `summary.csv`).

### Phase 2: what the correction looks like

For each throw:

* **Accuracy of the race:** |W − W_race| at 501 v 501, mean and worst over all
  states, by region (both above 170, one in a finish, both in a finish).
  Weighted by how often a leg actually passes through each state (the product of
  the two players' one-player visit occupancies), not only uniformly.
* **Decisions** (per-dart regret in win probability, the same measure as
  notebook 28's decision loss): at every state with the thrower on 181 or less,
  each of the turn's three darts chosen by
  * the one-player policy (ignore the opponent),
  * race plus one-turn lookahead,
  then priced under the exact game. Mean, occupancy-weighted mean, worst.
* **Candidate-point check:** on two throws, the best Q over the full aiming grid
  (9,041 points) against the reduced set, using the solved W. This bounds the
  error from solving on candidate points, which were chosen by one-player
  policies and might miss an aim only a two-player game wants.

Across throws:

* **Does D compress?** PCA of the twelve D tables (restricted to where D is
  not negligible), with leave-one-out reconstruction error against the number
  of components. The same for W itself, to see whether correcting the race
  beats regressing W directly.
* **Is it smooth in the throw?** D's size and shape along the round-size ladder
  (6, 9, 13, 19, 28) and the paired comparisons (tail: 03 v 09; shape: 04, 11).

**Decision point A.**

* *If race plus lookahead costs less than about 1e-4 win probability per dart
  on average, and less than 0.005 at worst on reachable states, for every
  throw:* advice needs no surrogate. Go to Phase 4 (unequal players) with the
  race, and write up.
* *If decisions need the correction and D compresses (say ten components
  leave-one-out within 20% of the D's size):* Phase 3.
* *If D does not compress:* look for a better representation before more
  solves. Candidates: D on the endgame block only (both scores up to about
  200); D as a function of the race's own quantities (the two visit-count
  distributions) rather than of (u, v); or a coarser board for the solves.

### Phase 3 (if needed): the correction surrogate

* Fit `ValueSurrogate`-style compress-then-regress to D over the twelve, with
  the truncation variance by 5-fold cross-validation (notebook 30).
* Grow the design by integrated variance in batches of 4 (one per core),
  scoring each batch on 4 held-out solves (Sobol points, solved once), until
  the decision regret stops improving. Budget about 30 more solves.

### Phase 4: unequal players

The app's real case is two different players. The race handles it already; the
full game needs an asymmetric `ThreeDartLeg` (two transition sets, two value
tables coupled on each diagonal), at about twice the cost.

* Implement it; check it reproduces the symmetric solve when both throws are the
  same.
* Solve about 6 pairs (a tight against a wide player, Gaussian against
  heavy-tailed, and so on) and measure the race's accuracy and decisions as in
  Phase 2.
* If a correction surrogate is needed (Phase 3), its input becomes both throws,
  8 numbers. Test whether the correction separates, roughly D(A, B) ≈ a function
  of A plus a function of B, before paying for a design in 8 dimensions.

### Phase 5: write-up

Notebook 31, the experiments README and the roadmap. Then, if the answer is the
race plus lookahead, the app is the natural next step (a two-player mode in the
Aim Advisor), which would be a separate piece of work.

## Saving and resuming

* Running solves checkpoint every 10 diagonals to
  `results/twoplayer/pilot/checkpoints/` (not committed). These survive a
  container restart; rerun the same command to resume.
* Finished throws are committed and pushed by the driver as they finish.
* Analysis scripts write their tables to `results/twoplayer/pilot/` and are
  committed at the end of each phase.
* This file's log below is updated at each phase.

Resume command:

    python scripts/twoplayer_pilot.py --jobs 4 --commit

## Log

* **2 Dec.** Phase 0 done. Phase 1 started (4 solves at a time; 6 mm about
  15 min, 28 mm about 75 min, because the 28 mm throw has 669 candidate points
  to the 6 mm's 136).
* **2 Dec, smoke test (a 60-point game, heavy-tailed 13 mm).** The full-grid
  check finds the candidate points miss aims: the best turn over all 9,041
  points beats the solver by up to 0.0035 win probability (mean 9e-5), almost
  all of it at 42-50 left and the same whatever the opponent's score. The
  candidates are the optimal aims of the visits and darts objectives; a win
  probability is a mixture of "finish within n visits" objectives, and the
  aims optimal for those mixtures are not all among them. **Possible pivot
  (Phase 1b), if this holds at 501:** add to each throw's candidates the aims
  that race plus lookahead picks over the full grid (sampled states) and the
  full-grid improvements under the solved W, and re-solve. The re-solve also
  measures what the reduction cost. Until then, regrets are relative to the
  best play on the candidate points.
* **3 Dec, first 501 results.** At 501 the candidate-point shortfall is much
  smaller (throw 01: mean 3e-5 a turn, 0.00001 a leg), so no re-solve for now.
  Instead the decision check plans on the full grid at sampled states and uses
  the solved W only for the value after the turn
  (`twoplayer_analysis.py --full-grid`), which removes the candidate points from
  the comparison. The headline measure is the **loss per leg**: each state's
  turn regret weighted by how often a leg from 501 v 501 starts a turn there.
  `scripts/twoplayer_watch.sh` runs this on each throw as it lands and pushes.
* **3 Dec, throws 01 and 04 (first sampling, every 40th score above 181).**
  Round 6 mm: race plus lookahead loses 0.00002 a leg, ignoring the opponent
  0.00009. Tall 10 mm: 0.0039 and 0.015. The tall player takes 12 turns a leg to
  the 6 mm player's 8.6 and spends many more with the opponent on a finish. The
  race-plus-lookahead loss is mostly in the scoring phase with the opponent
  close (221 v 82): its values after the turn assume the thrower ignores the
  opponent from then on, so it misses setting up for a finish it will go for
  next turn. That points at a two-turn lookahead, or a correction surrogate
  used as the value after the turn, rather than the race alone. The sampling
  above 181 was too coarse for a per-leg figure, so it is now every 10th score
  (opponent scores counted down from 501) and the checks are being rerun.
* **3 Dec, denser sample.** Throw 01 changes most: the old sample (every 40th
  score above 181) missed every score a 6 mm player's legs actually pass
  through (501, 401, 361, 301, 261, ...); the new one covers 89% of the
  scoring-phase occupancy. Race plus lookahead now loses 0.0011 a leg, almost
  all of it in the scoring phase, where it is **worse than ignoring the
  opponent**: at 361 v 401 the one-player policy is exactly optimal and race
  plus lookahead gives up 0.0023 a turn (confirmed on the candidate points by
  the separate code path). The cause is uneven race error across the scores a
  turn can end on: with the opponent on 401 the race underrates leaving 221 by
  0.0066 and 261 by 0.0055, against under 0.001 at 201, 281 and 301, which
  steers the plan away from good leaves. **A hybrid** (race plus lookahead at
  181 or less, the one-player policy above) beats both on every throw so far:
  01 0.00065 a leg, 04 0.00063, 05 0.00009. Phase 2 now also searches the
  switching rule (for example on the opponent's score too) over the stored
  regret tables.
* **3 Dec, Phase 1 complete.** All twelve solves in 98 minutes on four cores
  (12 to 50 minutes each, roughly in proportion to the candidate points).

  | id | throw | points | W(501, 501) | race | mean abs(W - W_race) | worst | min |
  |---|---|---|---|---|---|---|---|
  | 01 | round 6 mm | 155 | 0.6689 | 0.6663 | 0.0011 | 0.036 | 12 |
  | 02 | round 28 mm | 912 | 0.5321 | 0.5321 | 0.0001 | 0.009 | 50 |
  | 03 | heavy-tailed 13 mm (nu 2.5) | 338 | 0.5701 | 0.5699 | 0.0010 | 0.018 | 26 |
  | 04 | tall 10 mm (1.6 : 1) | 219 | 0.6167 | 0.6162 | 0.0029 | 0.040 | 17 |
  | 05 | round 9 mm | 175 | 0.6261 | 0.6260 | 0.0013 | 0.025 | 16 |
  | 06 | round 19 mm | 466 | 0.5556 | 0.5555 | 0.0010 | 0.018 | 31 |
  | 07 | heavy-tailed 8 mm (nu 2.5) | 254 | 0.6131 | 0.6130 | 0.0011 | 0.019 | 26 |
  | 08 | heavy-tailed 22 mm (nu 2.5) | 643 | 0.5390 | 0.5390 | 0.0002 | 0.010 | 48 |
  | 09 | round 13 mm | 233 | 0.5857 | 0.5856 | 0.0010 | 0.013 | 22 |
  | 10 | tall 20 mm (1.6 : 1, nu 5) | 619 | 0.5474 | 0.5473 | 0.0007 | 0.013 | 41 |
  | 11 | wide 14 mm (1.6 : 1) | 286 | 0.5754 | 0.5757 | 0.0006 | 0.020 | 24 |
  | 12 | leaning 16 mm (1.6 : 1 at 45 deg, nu 5) | 457 | 0.5629 | 0.5627 | 0.0008 | 0.020 | 28 |

  The race is within 0.0003 at 501 v 501 for every throw except the tightest
  (6 mm, 0.0026 low), tall 10 mm (0.0005) and wide 14 mm (0.00034; corrected
  3 Dec, first logged as within 0.0003). The mean gap shrinks with size:
  about 0.001 for 6 to 19 mm, 0.0001 to 0.0002 for 22 to 28 mm.
* **3 Dec, Phase 2 complete: decision point A.**

  *Decisions* (full grid, loss in win probability per leg from 501 v 501,
  `full_grid_check.csv`, `rules.csv`):

  | advice | mean over 12 throws | worst |
  |---|---|---|
  | ignore the opponent (one-player policy) | 0.0027 | 0.0071 (tall 10 mm) |
  | race plus lookahead everywhere | 0.00026 | 0.0011 (round 6 mm) |
  | race plus lookahead at 181 or less, one-player above | 0.00019 | 0.00065 |
  | the same with the cut-off at 221 | 0.00017 | 0.00063 |
  | candidate-point shortfall of the solves themselves | 0.00006 | 0.00018 |

  Conditions on the opponent's score do not help. The cut-off at 221 is
  marginally better but was chosen by looking at these twelve throws
  (notebook 26's warning), so the rule is the pre-specified boundary, 181.
  On most throws the rule's loss is within a factor of two of the solves'
  own error; the exceptions are the tight (6 mm) and tall 10 mm throws.

  *Compression* (`compress.csv`, leave-one-out over twelve throws): the
  correction D = W - W_race does not compress. Nine components of the other
  eleven leave 44-87% of a throw's D (and more than all of it for the two wide
  throws, whose D is tiny). Planning with W_race plus that reconstruction,
  which is the best any regression on those components could do, averages
  4.4e-5 turn regret at 181 or less against 3.7e-5 for the race alone; it helps
  on three throws and hurts on three, badly on tall 10 mm. Regressing W directly
  is 3-4 times worse than correcting the race.

  **Decision: no correction surrogate (Phase 3 dropped).** Advice is race plus
  one-turn lookahead at 181 or less and the one-player policy above: two
  one-player solves (or the one-player surrogate) and one turn of lookahead.
  The race's values are also good enough to show: within 0.0005 at 501 v 501
  for eleven of twelve throws (corrected 3 Dec from "0.0003 for ten"). **Next: Phase 4**, players of different standards,
  where the race has to stand without the symmetric case's help.
  Open, if the residual matters: a two-turn lookahead for the tight and tall
  throws (6.5e-4 and 6.2e-4 a leg).
* **3 Dec, Phase 4 started.** `AsymmetricThreeDartLeg` (darts/mdp_2player.py):
  the symmetric solver's diagonal step split into prepare, sweep and store, so
  two players' solvers run side by side, A's pair (a, b) and B's pair (b, a)
  sharing one fixed point per diagonal. Tested against a brute-force value
  iteration for two throws, against the symmetric solver for one throw (exact),
  and for swapping the players. `scripts/twoplayer_pairs.py` solves six pairs
  of Phase 1 throws on their own candidate points (pro v league, close match,
  same size with and without a tail, tall v wide, two weaker players, everything
  different) and runs the full-grid check for each player as the thrower, with
  the switching rule fixed in Phase 2 (race at 181 or less). Each pair is
  committed as it finishes; rerun the same command to resume:

      python scripts/twoplayer_pairs.py --jobs 4 --commit
* **3 Dec, pairs 02 and 04 checked; the Phase 2 rule fails underdogs.** Pair 04's
  underdog (wide 14 mm against tall 10 mm) loses 0.0056 a leg under "race at
  181 or less" against 0.00005 with race plus lookahead everywhere: an
  underdog has to react to the opponent in the scoring phase too, and that
  outweighs the race's uneven errors there. `scripts/twoplayer_rules_all.py`
  scores rules that also switch on who is behind, on all checked cases
  (`results/twoplayer/rules_all.csv`). On the sixteen so far (twelve throws, two
  pairs times two players) the best by worst case is "u <= 181 or race W < 0.3"
  (equal players: mean 2.0e-4 a leg, worst 6.6e-4; unequal: mean 1.5e-4, worst
  2.4e-4); pair 04's underdog drops to 0.6e-4.

  *Guard against tuning on the same cases:* the threshold 0.3 was picked from
  a grid on these sixteen. Before pairs 01, 03, 05 and 06 are checked, two rules
  are fixed for them: **0.3** (the best so far) and **0.5** (the principled
  "I am behind" cut, 8.2e-4 worst so far). The eight held-out player cases
  decide between them; neither threshold is re-tuned on them.
* **3 Dec, Phase 4 done: all six pairs solved and checked** (`checks.csv`;
  solves 29-59 min each, about 1 h 55 for the run with four jobs). The race is
  close at 501 v 501 throughout: A first wins 0.9994 / 0.8949 / 0.7140 / 0.8845
  / 0.8270 / 0.9848 against race 0.9995 / 0.8951 / 0.7141 / 0.8861 / 0.8281 /
  0.9848 (pairs 01-06). Ignoring the opponent costs 0.0006-0.006 a leg; race
  plus lookahead everywhere at most 0.00028 for any unequal-player case.

  *Held-out test of the two fixed rules* (pairs 01, 03, 05 and 06, both players,
  eight cases): **a tie.** "u <= 181 or race W < 0.3" and "... < 0.5" give the
  same loss on every held-out case to 0.01e-4 (mean 0.55e-4, worst 1.43e-4),
  against 0.76e-4 mean for "u <= 181" (its underdogs: 1.01e-4, 1.20e-4 and
  0.57e-4 against 0.06e-4, 0.67e-4 and 0.37e-4) and 6.9e-4 for ignoring the
  opponent. Over all 24 cases the two cut-offs differ materially on one case,
  the tall 10 mm equal-player leg (6.5e-4 v 8.2e-4), which is in the set 0.3
  was picked on.

  **Decision: the rule is "race plus lookahead at 181 or less, or whenever the
  race puts me behind (W_race < 0.5); the one-player policy otherwise."** The
  held-out cases cannot tell the cut-offs apart, so the untuned and explainable
  one is kept; 0.3 would save 1.7e-4 a leg on one tuning-set throw. Over all 24
  cases: equal players mean 2.1e-4 a leg (worst 8.2e-4), unequal players mean
  0.9e-4 (worst 2.4e-4). **Next: Phase 5**, notebook 31.
* **3 Dec, Phase 5 done: the pilot is closed.** Notebook 31
  (`notebooks/experiments/31-the-two-player-pilot.ipynb`) writes it up from the
  committed tables; the experiments README (section 8, run times), the main
  README and the roadmap (§3.1, §3.3) are updated. A rerun of
  `twoplayer_compress.py --jobs 3 --v-stride 6` reproduces `compress.csv` and
  `compress_spectrum.csv` exactly (10 min). **Outcome:** no two-player
  surrogate; advice from the race plus one turn of lookahead with the switching
  rule above. Open: a two-turn lookahead for the tightest throws, and a
  two-player mode in the Aim Advisor.
* **6 Dec, how good is the win probability the app shows?**
  `scripts/twoplayer_display_check.py` (24 cases, ~4 min each, 4 at a time;
  `display_check.csv`) prices the app's "Your chance" (the shown first dart,
  the rest of the visit planned against the race, the end valued by the race)
  against the exact W, on every 3rd score up to 181 and every 10th above for the
  thrower and every 5th for the opponent. Check: the visit planned against the
  exact W never falls below it (worst -2e-12) and gains at most 0.15 points from
  the full grid over the candidate points. **Results, in points of win
  probability:** at 501 v 501 the shown value is the race (the rule plays the
  board there unless behind), within 0.05 for 11 of 12 equal throws (the 6 mm
  player is 0.26 low); between unequal players the favourite is up to 0.16 high
  and the underdog up to 0.19 low. Averaged over the states a leg visits, the
  error is **0.05** (worst case 0.22, the 6 mm player), a fifth smaller than the
  plain race's 0.06-0.07. 99% of reachable states are within 0.3-1.2 points; the
  worst visited state is 2.0 points (tall 10 mm) against 3.5 for the plain race,
  and a leg spends at most 1.3% of its visits more than 1 point out (6 mm; most
  cases 0%). The race is compressed towards 50% mid-leg: it underrates whoever is
  ahead on score (6 mm: -0.14 leading, +0.30 trailing), most of all an underdog
  who is ahead (pair 06: -0.64). The app rounds to whole percent, so the shown
  figure is right to its own resolution almost everywhere; no correction needed.
