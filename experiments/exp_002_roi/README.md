# Experiment 2 — ROI inpainting (winner)

**Question.** When the DualE+SPADE winner inpaints only a cropped **ROI** of each 384²
frame (and pastes the rest back unchanged), how do speed and quality compare to
full-frame generation (exp_001)?

**Design**

| | |
|---|---|
| Model | `winner` only (DualE+SPADE; ROI is a winner-only capability) |
| ROI boxes | **fixed, centered**: 128² = `[128,256,128,256]`, 256² = `[64,320,64,320]`; full² = exp_001 |
| Edge | `--mask-edge soft` (distance-transform feather applied after the crop) |
| Subjects | held-out `womac4/test` (745), via the shared driver (`--range` to subset/fan-out) |
| Steps | winner's `test_steps` (100); override with `STEPS=` |
| Output | `test_winner_roi128_s100/`, `test_winner_roi256_s100/` (vs exp_001 `test_winner_s100/`) |

## Run

```bash
experiments/exp_002_roi/run.sh                 # both boxes, all 745, GPU 0
RANGE=0:50 experiments/exp_002_roi/run.sh       # quick look on 50 subjects
EXTRA=--dry-run experiments/exp_002_roi/run.sh  # preview commands
```

This is a **thin wrapper over `experiments/generate.py`** — the *only* difference from
exp_001 is the `--roi` box (and `exp_name` gets a `roi128`/`roi256` tag). Everything else
(subjects_file+range, fan-out, chunking, `volume_3d`, optional-CNN) is shared.

## Notes / caveats

- **Fixed centered box (starting point).** One box for all subjects. It's fine for a speed
  read and a first quality look, but on 745 varied subjects a fixed center may not contain
  every effusion + margin. A faithful quality eval would need a **per-subject lesion-centered
  box** (derived from `aeff`), which `run.py`'s single `--roi` can't express — a later step.
- **At ROI < 384 the winner's full-frame output is mostly the real image** (only the box is
  regenerated, pasted back), so full-frame FID/KID would look near-perfect *trivially* — for a
  fair generative-quality comparison, score on the **ROI crop**, not the full frame.
- No independent timing here (per decision); speed is inferred from the ROI's pixel-area.

## Open

- Metrics (FID/KID/LPIPS on the ROI crop) vs exp_001 full-frame — separate step.
- Per-subject (lesion-centered) ROI vs the fixed box.
