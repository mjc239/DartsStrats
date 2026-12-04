#!/bin/bash
# Runs the full-grid check on each pilot throw as its solve lands, then commits
# and pushes the result; exits when every throw has been checked.
# Usage: scripts/twoplayer_watch.sh   (from the repository root)
cd "$(dirname "$0")/.."
D=results/twoplayer/pilot
IDS="01 02 03 04 05 06 07 08 09 10 11 12"
while true; do
  left=0
  for id in $IDS; do
    if [ -f $D/full_grid_$id.npz ]; then continue; fi
    left=1
    if [ -f $D/throw_$id.npz ]; then
      python3 scripts/twoplayer_analysis.py --full-grid --only $id 2>&1 | grep -v Warn
      for i in 1 2 3 4 5; do   # the solve driver commits too: retry if the index is locked
        git add $D/full_grid_$id.npz $D/full_grid_check.csv && git commit -q -m "Two-player pilot: full-grid check, throw $id

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01KExofmh4vRSgpCXojqajKY" -- $D/full_grid_$id.npz $D/full_grid_check.csv && break
        sleep 3
      done
      for i in 1 2 3 4; do git push -q -u origin HEAD 2>/dev/null && break; sleep $((2**i)); done
      echo "checked $id"
    fi
  done
  [ $left = 0 ] && { echo "all checked"; exit 0; }
  sleep 30
done
