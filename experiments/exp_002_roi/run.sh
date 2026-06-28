#!/usr/bin/env bash
# Experiment 2 -- ROI inpainting (winner only).
#
# Runs the SPADE winner with a fixed, centered crop box (128 and 256) on the held-out
# test set, to compare against full-frame generation (exp_001). Thin wrapper over the
# shared driver `experiments/generate.py` -- the only difference from exp_001 is --roi.
# See README.md for the design + the fixed-box caveat.
#
#   ./run.sh                 # both boxes, all 745, GPU 0, winner's native steps (100)
#   GPU=1 ./run.sh           # GPU 1
#   RANGE=0:50 ./run.sh      # first 50 subjects
#   EXTRA=--dry-run ./run.sh # preview
#
# Outputs (one tree per box, shared across fan-out shards):
#   $OUT_BASE/test_winner_roi128_s<steps>/results/{GT,Out,Mask}/
#   $OUT_BASE/test_winner_roi256_s<steps>/results/{GT,Out,Mask}/
set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root

GPU="${GPU:-0}"; RANGE="${RANGE:-}"; STEPS="${STEPS:-}"; EXTRA="${EXTRA:-}"
COMMON=(--testset --models winner --mask-edge soft --gpu "$GPU")
[ -n "$RANGE" ] && COMMON+=(--range "$RANGE")
[ -n "$STEPS" ] && COMMON+=(--steps "$STEPS")
# shellcheck disable=SC2206
[ -n "$EXTRA" ] && COMMON+=($EXTRA)

# centered boxes (from the original ROI benchmark): 128px = [128,256], 256px = [64,320]
python -m experiments.generate "${COMMON[@]}" --roi 128 256 128 256   # -> test_winner_roi128_s<steps>
python -m experiments.generate "${COMMON[@]}" --roi 64 320 64 320     # -> test_winner_roi256_s<steps>
