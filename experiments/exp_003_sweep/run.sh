#!/usr/bin/env bash
# Experiment 3 -- center-seeded slice sweeps (winner only).
#
# The winner generates a subject's 23 slices autoregressively: each slice is guided by the
# *generated* neighbor toward the seed. The default pipeline seeds at slice 0 and walks
# first->last. This experiment seeds at the CENTER slice and grows outward:
#   left  = center -> 0      (slices 0..center only)
#   right = center -> end    (slices center..22 only)
#   both  = center -> both   (full volume)
# Thin wrapper over the shared driver `experiments/generate.py` -- the only difference from
# exp_001 is --sweep (and, optionally, --center). See README.md for the design + caveat.
#
#   ./run.sh                       # all three sweeps, all 745, GPU 0, winner's native steps (100)
#   SWEEP=both ./run.sh            # only the full center-out sweep
#   SWEEP=left CENTER=11 ./run.sh  # center->0 half, explicit seed slice
#   SWEEP=both STEPS=200 RANGE=10:20 GPU=0 ./run.sh
#   EXTRA=--dry-run SWEEP=both ./run.sh   # preview
#
# Slice window (winner-only): N_SLICES caps slices/subject; SLICE_START offsets the window's
# start so a capped run targets the TOP of the volume instead of the bottom. CENTER is an index
# into that window. E.g. the top-11 slices (12..22), seeded at the top, swept down:
#   SWEEP=left N_SLICES=11 SLICE_START=12 CENTER=10 ./run.sh
#
# Outputs (one tree per sweep, shared across fan-out shards):
#   $OUT_BASE/test_winner_sweepleft_s<steps>[_c<center>]/results/{GT,Out,Mask}/
#   $OUT_BASE/test_winner_sweepright_s<steps>[_c<center>]/results/{GT,Out,Mask}/
#   $OUT_BASE/test_winner_sweepboth_s<steps>[_c<center>]/results/{GT,Out,Mask}/
set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root

GPU="${GPU:-0}"; RANGE="${RANGE:-}"; STEPS="${STEPS:-}"; EXTRA="${EXTRA:-}"
SWEEP="${SWEEP:-all}"; CENTER="${CENTER:-}"
SLICE_START="${SLICE_START:-}"; N_SLICES="${N_SLICES:-}"
COMMON=(--testset --models winner --gpu "$GPU")
[ -n "$RANGE" ]       && COMMON+=(--range "$RANGE")
[ -n "$STEPS" ]       && COMMON+=(--steps "$STEPS")
[ -n "$CENTER" ]      && COMMON+=(--center "$CENTER")
[ -n "$SLICE_START" ] && COMMON+=(--slice-start "$SLICE_START")
[ -n "$N_SLICES" ]    && COMMON+=(--n-slices "$N_SLICES")
# shellcheck disable=SC2206
[ -n "$EXTRA" ]  && COMMON+=($EXTRA)

run_one() { python -m experiments.generate "${COMMON[@]}" --sweep "$1"; }  # -> test_winner_sweep<mode>_s<steps>
case "$SWEEP" in
    left|right|both) run_one "$SWEEP" ;;
    all)             run_one left; run_one right; run_one both ;;
    *)               echo "SWEEP must be left | right | both | all (got '$SWEEP')"; exit 1 ;;
esac
