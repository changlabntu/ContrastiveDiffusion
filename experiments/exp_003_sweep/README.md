# Experiment 3 — center-seeded slice sweeps (winner)

**Question.** The DualE+SPADE winner generates a subject's 23 slices autoregressively —
each slice is guided by the *generated* neighbor toward the seed. The default pipeline seeds
at **slice 0** and walks first→last, so the last slices are the farthest from the null-guided
seed (error accumulates in one direction). If we instead seed at the **center** slice and
grow **outward**, does propagating from the anatomical middle change quality / error
accumulation vs. the one-directional first→last baseline (exp_001)?

**Design**

| | |
|---|---|
| Model | `winner` only (autoregressive prev-slice guidance is a winner-only capability) |
| Sweeps | `left` = center→0 (slices 0..c), `right` = center→end (slices c..22), `both` = full center-out |
| Center | seed slice `c`, default `slices_per_subject // 2` (= 11 of 23); override with `CENTER=` |
| Edge | `--mask-edge soft` (driver default; unchanged from exp_001) |
| Subjects | held-out `womac4/test` (745), via the shared driver (`--range` to subset/fan-out) |
| Steps | winner's `test_steps` (100); override with `STEPS=` |
| Output | `test_winner_sweep{left,right,both}_s100/` (vs exp_001 `test_winner_s100/`) |

## Run

```bash
experiments/exp_003_sweep/run.sh                  # all three sweeps, all 745, GPU 0
SWEEP=both experiments/exp_003_sweep/run.sh        # only the full center-out sweep
SWEEP=left CENTER=11 experiments/exp_003_sweep/run.sh
RANGE=0:50 experiments/exp_003_sweep/run.sh        # quick look on 50 subjects
EXTRA=--dry-run SWEEP=both experiments/exp_003_sweep/run.sh   # preview commands
```

This is a **thin wrapper over `experiments/generate.py`**. The only difference from exp_001 is
`--sweep` (and optional `--center`), which swaps two plug-in classes — the sweep dataset
(`data.prev_seg_spade_dataset_sweep`, owns the visiting order) and the order-agnostic network
(`models.local_prev_seg_guided_network_sweep`, guides on whichever neighbor is already
generated). Everything else (checkpoint, UNet, subjects_file+range, fan-out, chunking,
`volume_3d`, `n_subjects`==batch) is shared and unchanged.

## Notes / caveats

- **Train/test direction mismatch.** The checkpoint was trained with `prev` = the slice
  *above* (`s-1`). `right` (center→end) matches that direction; `left` (center→0) feeds `s+1`
  (the slice *below*) as guidance the whole way — anatomically adjacent but an unseen
  direction. Watch the center→0 half for degradation; if it hurts, the fix is retraining with
  randomized prev-direction.
- **`left`/`right` cover only their half** of the volume (the center seed is shared); only
  `both` produces all 23 slices. For a full-volume metric comparison against exp_001, use
  `both`; use `left`/`right` to isolate per-direction quality.
- **Same-checkpoint, inference-only.** No retraining — this only changes the slice visiting
  order and which generated neighbor conditions each slice.

## Open

- Metrics (FID/KID/LPIPS) `both` vs exp_001 first→last full-frame — separate step.
- Per-direction quality: does the center→0 half (`left`, unseen direction) trail the center→end
  half (`right`)? Compare `left` vs `right` crops.
- Sensitivity to `CENTER` (e.g. lesion-centered seed instead of the geometric middle).
