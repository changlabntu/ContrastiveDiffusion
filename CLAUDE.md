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
  harness (`experiments/exp_001_perceptual/generate.py`). Its header documents every CLI arg, the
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
- Config paths are absolute and machine-specific. For the experiments harness, the per-model
  checkpoints and the test data roots are centralized in `experiments/registry.py` +
  `experiments/paths.py` (edit those, or set `OAI_*` env vars, to move machines).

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
- `experiments/common/subject_select.py` — shared subject selection driven by env var `EXP_SUBJECTS`
  (a `.npy`/`.txt` list); identical set across all models. `subjects_100.npy` (full/ legacy pool) and
  `subjects_test745.npy` (the test set).
- `experiments/common/gen_config.py` — patches config-only knobs (`n_timestep`, `n_subjects`,
  and `test_args` to repoint roots / enable `volume_3d`), since `run.py` has no CLI for them.
- Per experiment: `exp_NNN_*/` with `README.md` (plan) + `CONCLUSION.md` (findings) + a driver.
  `exp_001_perceptual/generate.py` runs the 4 models; `--testset` targets womac4/test (the 745 3D set).

## Further docs

`docs/MODEL_FEATURES.md` (per-model architecture), `docs/EXPERIMENTS.md` (CVPR-draft
contributions + benchmarks). How to run inference: `inference.sh` header +
`experiments/exp_001_perceptual/README.md`.
