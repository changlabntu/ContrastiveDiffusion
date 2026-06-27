# Experiment 1 — Perceptual quality, 4 models, full-frame 384

**Question.** How do the 4 models compare on perceptual image quality vs real MRI,
generating the *whole* 384×384 frame, on one shared subject set?

**Design**

| | |
|---|---|
| Models | `winner` (DualE+SPADE, ROI=384 ⇒ full-frame), `vanilla`, `dualE`, `3d` — see `experiments/registry.py` |
| Subjects | shared canonical 100 (`experiments/common/subjects_100.npy`), via `EXP_SUBJECTS` |
| Steps | `n_timestep = 200` (configurable: `--steps`) |
| Resolution | full 384, ROI = whole frame for the winner (paste-back/feather are no-ops) |
| Metrics | FID, KID (vs real GT), LPIPS (paired) — **separate later step**, not here |
| Env | `py38pl16cut` |

## Generation (this step)

```bash
# from repo root
python -m experiments.exp_001_perceptual.generate --dry-run            # preview commands
python -m experiments.exp_001_perceptual.generate --gpu 0              # run all 4
python -m experiments.exp_001_perceptual.generate --models winner --gpu 0
```

- Standardizes steps to 200 by patching each config (`experiments/common/gen_config.py`)
  into `_tmp/` (gitignored); run.py has no CLI for `n_timestep`/`n_subjects`.
- **Baselines** (`vanilla`, `dualE`, `3d`): one run each over all 100 subjects
  (`EXP_SUBJECTS=default`), normal batching (`--batch`, per-model defaults 8/8/1).
- **Winner**: the batched/cached dataset uses `n_subjects` *as the batch*, which can't
  be 100 at 384². Run in chunks of `--nsub` (default 10) subjects — each chunk a
  per-chunk `EXP_SUBJECTS` list with `n_subjects = batch = chunk width`. Outputs
  accumulate in one `exp_name` folder (flat `<subject>_<slice>.tif`, no collisions).

## Outputs

Per model → `/home/ghc/oai_diffusion_out_2026/exp001_<key>_s200/results/{GT,Out,Mask}/<subject>_<slice>.tif`.
`GT` = real slice, `Out` = generated, `Mask` = blend mask. The metrics step reads these.

## Tuning / notes

- Batch is memory-bound and per-model; lower `--batch`/`--nsub` on OOM. The 384²
  SPADE net fits ~B16; the winner default `--nsub 10` divides 100 evenly (10 chunks).
- `_ema.pth` is absent for all checkpoints — test loads `netG`, which is expected.
- Results are comparable to historical runs: the shared subject list equals the
  legacy `train_subjects[3::4][:100]` selection.
