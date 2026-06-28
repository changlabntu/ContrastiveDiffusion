#!/usr/bin/env bash
# Test-set inference for the 4 compared models (winner, vanilla, dualE, 3D) via the
# experiments harness — the single maintained inference path. Each model runs at its
# per-model registry `test_steps` on the held-out womac4/test set (3D volumes, 745 subjects).
#
# Usage:
#   ./inference.sh [gpu_id] [extra generate.py args...]
#   ./inference.sh 0
#   ./inference.sh 0 --models winner --range 0:372     # subset / fan-out
#   ./inference.sh 0 --dry-run                          # preview commands
#
# Knobs not exposed here live in experiments/registry.py (models, steps, ROI/mask_edge,
# prev_init) and experiments/paths.py (data/output/checkpoint/atten paths).
# See experiments/exp_001_perceptual/README.md for the full CLI reference.
set -euo pipefail
cd "$(dirname "$0")"

GPU="${1:-0}"
shift || true

python -m experiments.exp_001_perceptual.generate --testset --gpu "$GPU" "$@"
