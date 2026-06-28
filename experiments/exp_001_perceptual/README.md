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
  whole set at 384². Run in chunks of `--nsub` (default 10) subjects — each chunk a per-chunk
  `EXP_SUBJECTS` list with `n_subjects = batch = chunk width`. Outputs accumulate in one
  `exp_name` folder (flat `<subject>_<slice>.tif`, no collisions).
- Subsetting / fan-out: `--limit N` (first N) or `--range START:END` (0-indexed, end-exclusive).
  `--range` tags the `exp_id` with the range (e.g. `test_r0_372_…`), so concurrent GPU shards
  write to distinct, non-colliding folders that merge cleanly. The winner's `newmask` seg comes
  from `test/newmask` (assembled, 3-class).

## CLI reference

Every flag (`generate.py`):

```bash
python -m experiments.exp_001_perceptual.generate \
  --testset \        # use womac4/test (3D volumes, 745 pool, volume_3d); omit -> full/ 100-pool (2D)
  --models winner \  # comma list of: winner,vanilla,dualE,3d   (default: all four)
  --range 0:372 \    # subject slice START:END (0-indexed, end-exclusive); or --limit N (== --range 0:N)
  --steps 100 \      # override the per-model registry test_steps
  --nsub 10 \        # winner chunk width == its dataloader batch (memory-bound at 384)
  --batch 8 \        # baseline batch (vanilla; dualE is force-1; winner uses --nsub instead)
  --gpu 0 \          # gpu id(s) -> run.py -gpu   ("0" or "0,1")
  --exp-id test \    # output-folder prefix (default: auto — smoke / test / exp001, + range tag)
  --smoke \          # 2-subject / 10-step end-to-end sanity check
  --dry-run          # print the run.py commands, do not execute
```

**Not on the CLI (hardcoded) — where to change it:**

| Knob | Value | Location |
|---|---|---|
| ROI box + `--mask_edge` | `--roi 0 384 0 384 --mask_edge soft` | `registry.py` → winner `run_args` |
| `prev_init` (the "p") | `0.0` | add `--prev_init X` to winner `run_args` (`registry.py`) |
| per-model sampling steps | winner 100 / dualE 100 / vanilla 500 / 3D 2000 | `registry.py` `test_steps` (or `--steps` to override) |
| test roots + `volume_3d` + `slices_per_subject` | womac4/test, 23 | `registry.TEST_SET` (applied by `--testset`) |
| data / output / checkpoint / atten paths | machine-specific | **`experiments/paths.py`** (or `OAI_*` env vars) |
| `mask_type` | `pain` | the finalized config (`config/finalized/*.json`) |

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
