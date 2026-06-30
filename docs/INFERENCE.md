# Inference Guide — 5 Models

How to run test/inference for all 5 diffusion models in this repo.

## 1. Data (shared test input)

Base path: `/media/ExtHDD01/Dataset/paired_images/womac4/`. Two on-disk layouts:

### `full/` — 2D per-slice (original)

One `.tif` **per slice** (`<subject>_<slice>.tif`, 384×384). `data_root` globs the slice files;
parallel roots are keyed by the same filename.

| Folder | Count | Role |
|---|---|---|
| `full/a/` | 51,175 | main input images |
| `full/seg/aeff/` | 51,175 | effusion masks |
| `full/gan_results/meanA8bit/` | 51,175 | mean masks |
| `full/seg/newmask/` | 51,175 | 3-class SPADE seg (0/1/2) |
| `full/seg/aeffphi0/` | 51,175 | phi seg (division model only) |

> ⚠️ `full/aeff/` and `full/meanA8bit/` (without the `seg/` / `gan_results/` prefix) are
> **empty**. Several configs point at those wrong paths and need fixing — see per-model notes.

### `test/` — 3D per-subject (held-out test set — preferred for evaluation)

The **745 held-out test subjects** (= the val split), one `.tif` **per subject** of shape
`(23,384,384)`:

| Folder | Count | Role |
|---|---|---|
| `test/a/` | 745 | main input images (byte-identical to `full/`) |
| `test/aeff/` | 745 | effusion masks (= `full/seg/aeff`) |
| `test/meanA8bit/` | 745 | mean masks |
| `test/newmask/` | 745 | 3-class SPADE seg — **assembled** from `full/seg/newmask` |
| `test/aseg/` | 745 | raw 0–4 segmentation — **not** the SPADE input |

The loaders read this layout when the test dataset args set **`volume_3d: true`** (+
`slices_per_subject: 23`); a `VolumeReader` (`data/volume3d.py`) returns slice *s* of
`<subject>.tif`. The experiments harness targets this set via `generate.py --testset` (which
repoints the roots through `gen_config(test_args=...)`).

## 2. The 5 models, configs & checkpoints

**All checkpoints live under one base: `/media/ExtHDD01/logs/painlog/Trained_10/`**
(= `CKPT_BASE` in `experiments/paths.py`; override with the `OAI_CKPT_BASE` env var). Nothing
is committed in this repo — there is no in-repo `submodels/` copy.

`resume_state` is used as a literal path prefix → it loads `{resume_state}_Network.pth`
(plus `_ema.pth` and `.state`).

| # | Model | Config (`config/finalized/`) | Test dataset class | Checkpoint (`resume_state`, relative to `…/Trained_10/`) |
|---|---|---|---|---|
| 1 | vanilla | `pain.json` | `data.dataset` | `vanilla/checkpoint/60` |
| 2 | DualE | `pain-prev.json` | `data.prev_dataset` | `dualE/checkpoint/105` |
| 3 | DualE+SPADE | `pain-prev-seg-spade.json` | `data.prev_seg_spade_datasetA` | `dualE_SPADE_Decoder/135` |
| 4 | +division | `pain-prev-seg-spade-division.json` | `data.prev_seg_spade_dataset_division` | `dualE_SPADE_Decoder/135` (same as #3) |
| 5 | 3D | `3D_model.json` | `data.3D_dataset` | `3D/checkpoint/255` |

`…` = `/media/ExtHDD01/logs/`, so e.g. #1 = `/media/ExtHDD01/logs/painlog/Trained_10/vanilla/checkpoint/60`.

Auxiliary CNNs (segmentation/attention nets, not diffusion models) live under the same base:
- `…/Trained_10/atten_0706.pth` — seg CNN that builds the one-hot SPADE masks
  (`data/spade_dataset.py`, `data/util/precompute_seg.py`, `eval.py`).
- `…/Trained_10/dual_atten_0706.pth` — used by `data/util/get_bone.py`.

> These paths are on the remote workstation, not in this checkout. Validate what actually
> resolves on the current machine with `python -m experiments.registry`.

**Output:** each run writes to `{base_dir}/{exp_name}/results/…`.
- base_dir for #1/2/4/5: `/media/ghc/Ghc_data3/OAI_diffusion_final/Diffusion_out/` (mount exists, subdir auto-created)
- base_dir for #3: currently `/home/ubuntu/Data/` in the working tree — repoint for local output

## 3. Command to run

General form (the `-gpu` flag overrides `gpu_ids` in the JSON):

```bash
python run.py -p test -c config/finalized/<config>.json -gpu 0
```

Per model:

```bash
python run.py -p test -c config/finalized/pain.json                         -gpu 0  # vanilla
python run.py -p test -c config/finalized/pain-prev.json                    -gpu 0  # DualE
python run.py -p test -c config/finalized/pain-prev-seg-spade.json          -gpu 0  # DualE+SPADE
python run.py -p test -c config/finalized/pain-prev-seg-spade-division.json -gpu 0  # +division
python run.py -p test -c config/finalized/3D_model.json                     -gpu 0  # 3D
```

## 4. Which machine? (the configs are not broken)

All checkpoints resolve via absolute paths under `/media/ExtHDD01/logs/painlog/Trained_10/`
(see §2). The configs for #3/#4 are set for the **AWS box** (`/home/ubuntu/Data/...`) — verified
against the dumped `config.json` of the last actual run (Dec 2024). They ran there as-is.

Those paths only "don't exist" when evaluated on **this local workstation**, where
`/home/ubuntu/Data` isn't mounted and the dataset uses a nested layout. So:

- **Running on AWS** → #3/#4 work as-is, no changes.
- **Running on this workstation** → repoint AWS paths to `/media/ExtHDD01/...` and the flat
  mask folders (`full/aeff`, `full/meanA8bit`) to the nested ones
  (`full/seg/aeff`, `full/gan_results/meanA8bit`). Details below.

> Note: #1/#2 only "looked fine" because they already use the local `/media/ExtHDD01` layout.

### Local-workstation repoints

#### #3 DualE+SPADE — `pain-prev-seg-spade.json`
- `resume_state` → `/media/ExtHDD01/logs/painlog/Trained_10/dualE_SPADE_Decoder/135`
- `base_dir` `/home/ubuntu/Data/` → e.g. `/media/ghc/Ghc_data3/OAI_diffusion_final/Diffusion_out/`
- test `data_root` / `eff_root` / `mean_root` `/home/ubuntu/Data/…` →
  - `data_root`: `/media/ExtHDD01/Dataset/paired_images/womac4/full/a/*`
  - `eff_root`:  `/media/ExtHDD01/Dataset/paired_images/womac4/full/seg/aeff`
  - `mean_root`: `/media/ExtHDD01/Dataset/paired_images/womac4/full/gan_results/meanA8bit`

#### #4 division — `pain-prev-seg-spade-division.json`
- `resume_state` → `/media/ExtHDD01/logs/painlog/Trained_10/dualE_SPADE_Decoder/135` (same as #3)
- test `eff` `full/aeff` → `full/seg/aeff`
- (`data_root`, `mean`, `phi` are already correct)

#### #5 3D — `3D_model.json`
- test `eff_root` `full/aeff` → `full/seg/aeff`
- test `mean_root` `full/meanA8bit` → `full/gan_results/meanA8bit`
