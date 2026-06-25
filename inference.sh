#!/usr/bin/env bash
# Reproduce inference for 5 subjects. See INFERENCE.md for details.
# Usage: ./inference.sh [gpu_id]   (default GPU 0)
set -euo pipefail

# Run from the repo root (configs use relative paths: resume_state, labels/, submodels/)
cd "$(dirname "$0")"

GPU="${1:-0}"

# Model #1 — vanilla
python run.py -p test -c config/finalized/pain.json -gpu "$GPU"

# Model #2 — DualE
python run.py -p test -c config/finalized/pain-prev.json -gpu "$GPU"

# Model #3 — DualE+SPADE (5 subjects, data_len=115 baked into the config)
python run.py -p test -c config/finalized/pain-prev-seg-spade.json -gpu "$GPU"

# Model #4 — +division
python run.py -p test -c config/finalized/pain-prev-seg-spade-division.json -gpu "$GPU"

# Model #5 — 3D
python run.py -p test -c config/finalized/3D_model.json -gpu "$GPU"
