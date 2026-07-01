# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research fork of **Palette: Image-to-Image Diffusion Models**, adapted for OAI knee-MRI
pain-related image synthesis (inpainting-style generation conditioned on segmentation masks).
The repo contains a family of progressively more complex diffusion model variants that all
share one config-driven training/inference engine.

## Running

Single entry point for both training and inference is `run.py`:

```bash
python run.py -c <config.json> -p train          # train
python run.py -c <config.json> -p test  -gpu 0   # inference (-gpu overrides gpu_ids in JSON)
python run.py -c <config.json> -p train -d       # debug mode (smaller dataset, frequent val)
python run.py -c <config.json> -b 8              # override batch size
```

- `-gpu` accepts a comma list (`-gpu 0,1`); >1 GPU auto-enables `DistributedDataParallel` via `torch.multiprocessing.spawn`.
- `inference.sh [gpu]` runs the 4 models on the held-out `womac4/test` set via the experiments
  harness (`experiments/generate.py`). Its header documents every CLI arg, the
  hardcoded knobs (and where to change them), and GPU fan-out (`RANGE=0:372 ./inference.sh 0`).
- Evaluate generated vs. ground-truth images with `eval.py` (FID, IS, SSIM/MS-SSIM, LPIPS, Dice/IoU):
  `python eval.py -s <ground_truth_dir> -d <generated_dir>`.

No build step, no test suite, no linter. `requirements.txt` lists deps (PyTorch, clean-fid, tensorboardX, opencv).

## The config system (most important thing to understand)

Everything is wired through JSON configs that are parsed in `core/praser.py::parse()`. Key behaviors:

- **JSON configs use `//` comments.** The parser strips everything after `//` line-by-line before
  `json.loads`, so standard JSON tooling will choke on these files — edit them as text.
- **Dynamic class loading via `["module.path", "ClassName"]` name lists.** `init_obj()` in
  `core/praser.py` does `importlib.import_module(name[0])` then `getattr(module, name[1])` and
  instantiates with the config's `args`. This is how datasets, models, networks, losses, and
  metrics are all selected. A bare string name falls back to a `default_file_name`
  (`data.dataset`, `models.model`, `models.network`, `models.loss`, `models.metric`).
  **To swap a model/dataset, you change the `name` list in the config — not the code.**
- The four pluggable model pieces live under `opt['model']`: `which_model` (the trainer/`Palette`
  class), `which_networks` (the UNet + diffusion wrapper), `which_losses`, `which_metrics`.
- `resume_state` is a **literal path prefix**, not a directory. Setting it to `.../checkpoint/135`
  loads `135_Network.pth`, `135_ema.pth`, and `135.state`.
- On every run, `parse()` **copies a code backup** (`config/`, `models/`, `core/`, `data/`, plus
  top-level `.py`/`.sh`) into `{base_dir}/{exp_name}/code/`. If the experiment folder already
  exists it prints a warning and continues — reusing an `exp_name` is allowed but mixes outputs.
- Output goes to `{path.base_dir}/{path.exp_name}/{results,checkpoint,tb_logger,code}/`.
- **Canonical output location:** all runs write to the local SSD
  `/home/ghc/oai_diffusion_out_2026/` (NVMe — fast result I/O; every config's `path.base_dir`
  points here). Give each run a descriptive `path.exp_name` so results are self-identifying,
  e.g. `dualE_SPADE_Decoder_train`, `vanilla`, `3d_model`, `dualE_SPADE_roi128_batch32`
  (model + variant + notable settings). Generated images land under
  `{base_dir}/{exp_name}/results/{GT,Out,Mask}/<subject>_<slice>.tif` (flat — no phase/epoch/run subdirs).
  Do not leave outputs in `/tmp`/scratch or AWS paths (`/home/ubuntu/...`); keep `base_dir` on
  the SSD. (Older runs live on `/media/ghc/Ghc_data3/OAI_diffusion_final/Diffusion_out/`.)
- Config paths are absolute and machine-specific (this workstation `/media/ExtHDD01/...` vs. the
  AWS box `/home/ubuntu/Data/...`). See `docs/INFERENCE.md` for the exact per-model checkpoint
  and dataset paths and the local-vs-AWS repoint table.

## Architecture / control flow

`run.py::main_worker` orchestrates a fixed pipeline, each step resolved from config via `init_obj`:

1. `data/__init__.py::define_dataloader` → builds dataset (`define_dataset`) + train/val split
   (`subset_split`, controlled by `validation_split`) + `DataLoader` (with `DistributedSampler` if distributed).
2. `models/__init__.py::define_network / define_loss / define_metric` → build the network list, losses, metrics.
3. `models/__init__.py::create_model` → builds the trainer, injecting loaders/losses/metrics/logger/writer.
4. `model.train()` or `model.test()`.

The trainer hierarchy: `core/base_model.py::BaseModel` (epoch/iter loop, checkpoint save/restore,
EMA scaffolding) → concrete trainers like `models/model.py::Palette` and
`models/prev_seg_guided_model.py` (the diffusion forward/reverse, sampling, EMA model `netG_EMA`).
The network (e.g. `models/local_prev_seg_guided_network.py::Network`) wraps a UNet from
`models/guided_diffusion_modules/` plus the beta/noise schedule.

## The model variants (config → model → UNet)

The variants differ by which dataset/model/network/UNet trio the config selects. The
canonical, runnable set lives in `config/finalized/`:

| Variant | Config | Model module | UNet |
|---|---|---|---|
| 1. Vanilla Palette | `pain.json` | `models.model` | `guided_diffusion_modules/unet.py` |
| 2. DualE | `pain-prev.json` | `models.local_prev_guided_network` | `guided_unet.py` |
| 3. DualE + SPADE | `pain-prev-seg-spade.json` | `models.local_prev_seg_guided_network` | `guided_spade_EnD_unet.py` |
| 4. DualE + SPADE + division | `pain-prev-seg-spade-division.json` | (SPADE model, division dataset) | `guided_spade_EnD_unet.py` |
| 5. 3D (Med-DDPM) | `3D_model.json` | `models.3D_network` | `medddpm_unet.py` |

There is also a contrastive/classifier-free variant (`local_prev_seg_guided_network_free`,
`guided_spade_EnD_unet_free.py`) noted in the README as not performing well.

Config directories: `config/finalized/` (curated, used by `inference.sh`), `config/local/`,
`config/online/`, `config/runpod/` are machine-specific variants of the same experiments.

## Datasets

Dataset classes live in `data/` and are selected per-phase via the config `which_dataset` name list.
Each variant has a matching dataset (`data.dataset`, `data.prev_dataset`,
`data.prev_seg_spade_datasetA`, `data.prev_seg_spade_dataset_division`, `data.3D_dataset`). They
take `data_root` (glob), plus mask roots (`eff_root`, `mean_root`) and a `mask_type`
(`all` / `mess` / `eff` / `pain`). Note the trailing `X`/`A` suffixes on
`prev_seg_spade_dataset*` files distinguish near-identical experiment variants.

### Test data layouts: `full/` (2D per-slice) vs `test/` (3D per-subject)

Two on-disk layouts under `/media/ExtHDD01/Dataset/paired_images/womac4/`:

- **`full/`** — one **2D `.tif` per slice**, `<subject>_<slice>.tif` (384×384). The original
  layout; `data_root` globs the slice files and parallel roots are keyed by that filename.
- **`test/`** — the held-out **745-subject test set**, one **3D `.tif` per subject**,
  `<subject>.tif` of shape `(23,384,384)`. Dirs: `a/` (real images), `aeff/` (= `full/seg/aeff`),
  `meanA8bit/`, `newmask/` (3-class SPADE seg, assembled from `full/seg/newmask`; `aseg/` is the
  raw 0–4 seg and is **not** what SPADE consumes). `a`/`aeff`/`meanA8bit` are byte-identical to `full/`.

The same loaders handle both via **`data/volume3d.py`**: pass `volume_3d=true` (+ `slices_per_subject`)
in the test dataset args and a `VolumeReader` reads slice *s* out of `<subject>.tif` (1-volume cache
per root), so the per-slice `__getitem__` logic is unchanged and outputs stay per-slice
`<subject>_<slice>.tif`. With `volume_3d` off, the 2D path is byte-identical to before.

## The experiments harness (`experiments/`)

Standardized test/inference pipelines live under `experiments/` (run outputs still go to the SSD;
only generated temp under `experiments/**/_tmp/` is gitignored). Key pieces:

- `experiments/registry.py` — single source of truth for the 4 compared models (winner SPADE-ROI,
  vanilla, dualE, 3D): config, checkpoint, per-model `test_steps` (100/100/500/2000), and the
  `TEST_SET` roots (womac4/test + `volume_3d`).
- Subject selection = **one canonical subjects-file + a range**. The driver passes
  `subjects_file` (the pool: `subjects_test745.npy` or `subjects_100.npy`) and `subj_range`
  `[start,end]` into each model's config; `data/volume3d.py::build_test_imgs` slices the list and
  selects (works for both 2D `full/` and `volume_3d` `test/`). No env vars, no shard files.
- `experiments/common/gen_config.py` — patches config-only knobs (`n_timestep`, `n_subjects`,
  and `test_args`: roots / `volume_3d` / `subjects_file` / `subj_range`), since `run.py` has no
  CLI for them.
- `experiments/generate.py` — the shared driver. `--testset` targets womac4/test (745, 3D);
  `--range START:END` slices the pool (fan-out to GPUs writes to one shared tree); per-model
  `--steps`; and **winner-only** `--roi R0 R1 C0 C1` / `--mask-edge hard|soft` / `--prev-init` /
  `--sweep left|right|both` (+ `--center N`) override the registry defaults and tag the
  `exp_name` (`test_winner_roi128_s200`, `_hard`, `_sweepboth_c11`, …). `--sweep`/`--center`
  swap in the center-seeded plug-ins (`data.prev_seg_spade_dataset_sweep` +
  `models.local_prev_seg_guided_network_sweep`) via `gen_config`'s class-name overrides.
- Per experiment: `exp_NNN_*/` = `README.md` (plan) + `CONCLUSION.md` (findings) + a thin `run.sh`
  that calls the shared driver. Current experiments:
  - **exp_001_perceptual** — the 4 models at **full-frame 384** on the test set (`run.sh`; also `inference.sh`).
  - **exp_002_roi** — **winner-only ROI** inpainting: centered 128²/256² boxes (`BOX=`), `EDGE=`,
    plus custom boxes via `--roi` on the driver.
  - **exp_003_sweep** — **winner-only** center-seeded slice order (`SWEEP=left|right|both`,
    `CENTER=`): generate slices outward from the middle instead of first→last (autoregressive
    prev-slice guidance follows whichever neighbor is already generated).

**Status (latest): the winner ROI test (exp_002) is done** on `womac4/test` at 200 steps. ROI
speed is ≈ pixel-area-proportional (ROI-128 ≈7×, ROI-256 ≈2.3× vs full-384); mask edge has no
speed cost and **soft is the default** (its feather removes the ROI-border seam). Next step:
quality metrics (FID/KID/LPIPS) on the ROI crop. See `experiments/exp_002_roi/CONCLUSION.md`.

## Further docs

`docs/INFERENCE.md` (per-model checkpoints, paths, machine notes, test-set layout),
`docs/MODEL_FEATURES.md`, `docs/EXPERIMENTS.md`.
