# Experiment 1 — Perceptual quality, 4 models, full-frame 384

**Question.** How do the 4 models compare on perceptual image quality vs real MRI,
generating the *whole* 384×384 frame, on one shared subject set?

**Design**

| | |
|---|---|
| Models | `winner` (DualE+SPADE, ROI=384 ⇒ full-frame), `vanilla`, `dualE`, `3d` — see `experiments/registry.py` |
| Subjects | **held-out `womac4/test` (745 subjects)** via `--testset` (`subjects_test745.npy`); the `full/` 100-subject pool (`subjects_100.npy`) remains for legacy/dev |
| Steps | **per-model** `test_steps` (winner 100, dualE 100, vanilla 500, 3D 2000); override with `--steps N` |
| Resolution | full 384, ROI = whole frame for the winner (paste-back/feather are no-ops) |
| Metrics | FID, KID (vs real GT), LPIPS (paired) — **separate later step**, not here |
| Env | `py38pl16cut` |

## Generation (this step)

```bash
# from repo root — held-out test set (3D volumes, 745 subjects)
python -m experiments.exp_001_perceptual.generate --testset --dry-run         # preview
python -m experiments.exp_001_perceptual.generate --testset --gpu 0           # all 4
python -m experiments.exp_001_perceptual.generate --testset --models winner --gpu 0
python -m experiments.exp_001_perceptual.generate --testset --limit 5 --models vanilla,dualE --gpu 0

# fan out the 745 across two GPUs (range is 0-indexed, end-exclusive; tiles with no overlap)
python -m experiments.exp_001_perceptual.generate --testset --models winner --gpu 0 --range 0:372 &
python -m experiments.exp_001_perceptual.generate --testset --models winner --gpu 1 --range 372:745 &
```

- **`--testset`** points the test dataloader at `womac4/test` (subject-level 3D tifs) with
  `volume_3d` on, and uses the 745-subject pool. Each model uses its registry `test_steps`
  unless `--steps N` overrides. Output `exp_id` is prefixed `test_` (e.g. `test_winner_s100`).
- `gen_config` patches the config-only knobs (`n_timestep`, `n_subjects`, and the test roots /
  `volume_3d` via `test_args`) into `_tmp/` (gitignored); `run.py` has no CLI for them.
- **Baselines** (`vanilla`, `dualE`, `3d`): one run each over the selected subjects. Batch is
  per-model — **`vanilla 8`, `dualE 1` (forced; its autoregression keys on a scalar slice index),
  `3d 1`** — override with `--batch`.
- **Winner**: the batched/cached dataset uses `n_subjects` *as the batch*, which can't be the
  whole set at 384². The range is split into sub-ranges of `--nsub` (default 10) subjects — each
  chunk is just a narrower `subj_range` with `n_subjects = batch = chunk width`. Outputs accumulate
  in one `exp_name` folder (flat `<subject>_<slice>.tif`, no collisions).
- Subsetting / fan-out: `--limit N` (first N) or `--range START:END` (0-indexed, end-exclusive).
  The output folder (`exp_name`, e.g. `test_winner_s100`) is **not** tagged with the range, so
  concurrent GPU shards all write into the **same** result tree (different subjects → different
  filenames, no collision). The range only tags the `_tmp/` generated configs + chunk lists so the
  parallel processes don't clobber each other. The winner's `newmask` seg comes from `test/newmask`
  (assembled, 3-class).

## Outputs

Per model → `/home/ghc/oai_diffusion_out_2026/<exp_id>_<key>_s<steps>/results/{GT,Out,Mask}/<subject>_<slice>.tif`
(e.g. `test_winner_s100/…`). `GT` = real slice, `Out` = generated, `Mask` = blend mask. The
metrics step reads these. Outputs stay per-slice even though the inputs are 3D volumes.

## Tuning / notes

- Batch is memory-bound and per-model; lower `--batch`/`--nsub` on OOM. The 384² SPADE net fits ~B16.
- `_ema.pth` is absent for all checkpoints — test loads `netG`, which is expected.
- The 3D-volume read (`data/volume3d.py`) was validated **pixel-identical** to the 2D `full/`
  path (gt/prev/mask/one_hot_seg) for all 4 models, so test-set results are directly comparable.
- Sampling steps are a per-model property, not a shared knob — see `CONCLUSION.md`.
