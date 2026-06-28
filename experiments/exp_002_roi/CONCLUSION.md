# Experiment 2 — Conclusions

**Status:** wired (winner ROI via the shared driver, `--roi` 128/256). Generation + metrics
not yet run.

## Open
- Generate winner at ROI 128² and 256² on the test set (`run.sh`), vs exp_001 full-frame.
- Metrics **on the ROI crop** (FID/KID/LPIPS) — full-frame is misleading since outside the
  box is the real image pasted back.
- Decide fixed centered box vs per-subject lesion-centered box (see README caveats).
