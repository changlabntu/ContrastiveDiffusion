#!/usr/bin/env bash
# =============================================================================
# Test-set inference entry point.
#
# Runs the 4 compared models on the held-out womac4/test set (745 subjects, stored
# as subject-level 3D tifs) through the experiments harness:
#     experiments/generate.py
# which standardizes sampling steps, repoints the dataloader at womac4/test with
# volume_3d, and (for the winner) volume-batches in chunks. Outputs land at
#     $OUT_BASE/<exp_id>_<key>_s<steps>/results/{GT,Out,Mask}/<subject>_<slice>.tif
#
# Quick use:
#     ./inference.sh                      # all 4 models, all 745, GPU 0
#     ./inference.sh 1                    # ... on GPU 1
#     EXTRA=--dry-run ./inference.sh      # preview the run.py commands, run nothing
#     MODELS=winner ./inference.sh 0      # one model
#     RANGE=0:5 ./inference.sh 0          # first 5 subjects (quick check)
#     STEPS=100 MODELS=vanilla ./inference.sh 0
#
# -----------------------------------------------------------------------------
# FULL EXAMPLE — every CLI arg of generate.py
# -----------------------------------------------------------------------------
#   python -m experiments.generate \
#     --testset \          # use womac4/test (3D volumes, 745-subject pool, volume_3d on)
#     --models winner \    # subset of: winner,vanilla,dualE,3d   (comma list)
#     --range 0:372 \      # subject slice of the pool, 0-indexed END-EXCLUSIVE (GPU fan-out)
#     --limit 5 \          #   ... or first N subjects  (== --range 0:N)
#     --steps 100 \        # override sampling steps (default: per-model registry test_steps)
#     --nsub 10 \          # winner chunk width == its dataloader batch (memory-bound @384)
#     --batch 8 \          # baseline batch (vanilla; dualE is force-1; ignored by winner)
#     --gpu 0 \            # GPU id(s) -> run.py -gpu   (e.g. "0" or "0,1")
#     --roi 128 256 128 256 \  # WINNER only: ROI box (default full 0 384 0 384); tags exp_name roi128
#     --mask-edge soft \   # WINNER only: ROI edge (default soft)
#     --prev-init 0 \      # WINNER only: first-slice prev-guidance constant (default 0)
#     --exp-id test \      # output-folder prefix
#     --smoke \            # 2-subject / 10-step end-to-end sanity check
#     --dry-run            # print the run.py commands, execute nothing
#
# -----------------------------------------------------------------------------
# NOT on the CLI (hardcoded) — and where to change it
# -----------------------------------------------------------------------------
#   winner ROI / mask_edge / prev_init   now on the CLI (--roi / --mask-edge / --prev-init);
#                                        defaults live in registry.py winner run_args (full / soft / 0)
#   per-model sampling steps     experiments/registry.py  test_steps  (winner 100, dualE 100, vanilla 500, 3D 2000)
#   test roots + volume_3d       experiments/registry.py  TEST_SET    (applied by --testset)
#   data / out / ckpt / atten    experiments/paths.py     DATA_BASE / OUT_BASE / CKPT_BASE / ATTEN_MODEL
#                                (or override at runtime via env: OAI_DATA_BASE/OAI_OUT_BASE/OAI_CKPT_BASE/OAI_ATTEN)
#   mask_type (= pain)           the finalized config (config/finalized/*.json)
#   winner seg input (newmask)   womac4/test/newmask (assembled, 3-class; NOT aseg)
#
# -----------------------------------------------------------------------------
# FAN OUT the 745 across GPUs (range is end-exclusive, so the shards tile cleanly).
# The output folder is NOT range-tagged -> every shard writes into the SAME result tree
# (different subjects = different filenames); only the _tmp/ configs are per-shard:
#   RANGE=0:372   ./inference.sh 0 &
#   RANGE=372:745 ./inference.sh 1 &
# -----------------------------------------------------------------------------
#
# Per-model details, data layout, and the step-budget rationale:
#   docs/INFERENCE.md, experiments/exp_001_perceptual/README.md + CONCLUSION.md
# =============================================================================
set -euo pipefail

# Run from the repo root (configs use relative paths: labels/, submodels/; experiments/ on path)
cd "$(dirname "$0")"

GPU="${GPU:-${1:-0}}"
MODELS="${MODELS:-winner,vanilla,dualE,3d}"
RANGE="${RANGE:-}"     # e.g. 0:372 ; empty = all 745
STEPS="${STEPS:-}"     # empty = per-model registry test_steps
EXTRA="${EXTRA:-}"     # extra flags, e.g. --dry-run / --smoke / --nsub 16 / --batch 4

ARGS=(--testset --models "$MODELS" --gpu "$GPU")
[ -n "$RANGE" ] && ARGS+=(--range "$RANGE")
[ -n "$STEPS" ] && ARGS+=(--steps "$STEPS")
# shellcheck disable=SC2206
[ -n "$EXTRA" ] && ARGS+=($EXTRA)

echo "+ python -m experiments.generate ${ARGS[*]}"
python -m experiments.generate "${ARGS[@]}"
