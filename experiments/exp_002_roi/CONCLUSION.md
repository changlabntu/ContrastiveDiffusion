# Experiment 2 — Conclusions

**Status:** ROI speed measured on the test set (winner, subjects 10:20, 200 steps).
Quality metrics on the ROI crop still pending.

## Speed: ROI inpainting is ≈ pixel-area-proportional

Winner (DualE+SPADE), `womac4/test` subjects 10:20 (10 subjects), 200 steps, centered boxes,
single chunk (batch 10) on one GPU. Per-subject is amortized over the batch (incl. one-time
model load over 10 subjects, so absolute numbers shrink further at scale).

| Region | box (`--roi`) | pixel area (rel.) | s/subject | total (10) | GPU mem | speedup vs full |
|---|---|---|---|---|---|---|
| ROI-128 | `128 256 128 256` | 0.11 | **27.1** | 271 s | ~3.4 GB | **7.4×** |
| ROI-256 | `64 320 64 320` | 0.44 | 88.8 | 888 s | ~6.5 GB | 2.3× |
| Full-384 | `0 384 0 384` | 1.00 | 201.2 | 2012 s | ~12 GB | 1.0× |

- Speedup tracks the **pixel-area ratio** (0.11 → ~9×, 0.44 → ~2.3×); ROI-128 falls short of 9×
  because fixed per-step launch + model-load overhead is amortized over only 10 subjects here.
- **GPU memory scales the same way** (3.4 / 6.5 / 12 GB) — smaller ROI also lifts the batch ceiling.

## Edge: soft is the default (no speed cost, better quality)

| edge | s/subject (ROI-256) |
|---|---|
| soft | 88.8 |
| hard | 88.6 |

- **Edge has no measurable speed effect** (88.8 vs 88.6 s/subj) — it only changes how the
  regenerated ROI is composited back, not the diffusion compute.
- **`soft` is the default and the better choice**: a distance-transform feather applied *after*
  the crop tapers the blend to zero at the ROI boundary, removing the rectangular **seam** that
  `hard` leaves where the box meets the untouched surroundings. Hard is kept only as an ablation
  (`EDGE=hard`, tagged `_hard`).

## Open
- Quality metrics (FID/KID/LPIPS) **on the ROI crop** (full-frame would be misleading — outside
  the box is the real image pasted back), ROI vs full.
- Fixed centered box vs **per-subject lesion-centered** box on the varied 745.
- Full 745-subject timing (model-load overhead vanishes → ratios sharpen toward pixel-area).
