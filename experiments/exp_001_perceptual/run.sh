#!/usr/bin/env bash
# Experiment 1 -- perceptual quality: the 4 models at FULL-FRAME 384 on the held-out
# test set. Thin wrapper over the shared driver `experiments/generate.py`. See README.md.
#
#   ./run.sh                 # all 4, all 745, GPU 0, per-model steps
#   MODELS=winner ./run.sh   # one model
#   RANGE=0:50 ./run.sh      # first 50 subjects
#   EXTRA=--dry-run ./run.sh # preview
#
# (Top-level inference.sh is the same call; this lives here for per-experiment symmetry.)
set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root

GPU="${GPU:-0}"; RANGE="${RANGE:-}"; MODELS="${MODELS:-winner,vanilla,dualE,3d}"; EXTRA="${EXTRA:-}"
ARGS=(--testset --models "$MODELS" --gpu "$GPU")
[ -n "$RANGE" ] && ARGS+=(--range "$RANGE")
# shellcheck disable=SC2206
[ -n "$EXTRA" ] && ARGS+=($EXTRA)

python -m experiments.generate "${ARGS[@]}"
