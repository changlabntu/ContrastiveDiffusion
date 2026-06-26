# Experiments

## Technical Contributions (CVPR draft)

- **Pseudo-3D volumetric synthesis from a 2D diffusion model.** We generate spatially continuous
  3D knee-MRI volumes by sampling slices autoregressively — each slice conditioned on the
  *previously generated* slice — giving through-plane coherence at a fraction of the memory and
  compute of a native 3D diffusion model.
- **Dual-encoder inter-slice conditioning.** The previous slice is injected through a second
  encoder and fused with the current-slice features by *multiplicative gating* at the bottleneck
  and every skip connection, enforcing inter-slice consistency rather than independent per-slice
  generation.
- **Counterfactual lesion editing with anatomy preservation.** Lesions (joint effusion / BML) are
  altered by mask-guided inpainting: the model regenerates only the lesion region while the
  diffusion blend `y₀·(1−m)+m·yₜ` keeps surrounding anatomy bit-identical — enabling controllable,
  identity-preserving "with/without lesion" counterfactuals.
- **Anatomical control via SPADE.** Per-slice segmentation maps spatially modulate the decoder
  (SPADE normalization), conditioning generation on bone/cartilage/effusion structure.
- **ROI-localized diffusion for fast, full-resolution inference.** Inference is restricted to a
  cropped lesion ROI and pasted back into the full-resolution frame, giving ≈ pixel-area-proportional
  speedups (≈7× at 128² vs full 384²) with bit-exact preservation outside the ROI.
- **Feathered ROI blending for seam-free compositing.** A distance-transform mask feather applied
  *after* cropping tapers the blend weight to zero at the ROI boundary, eliminating rectangular
  seams at negligible cost.
- **Throughput system for volumetric autoregression.** Volume-batched sampling (subjects advanced
  through slices in lockstep with per-lane previous-slice memory) plus precomputed segmentation
  conditioning remove per-step launch-overhead and per-slice CPU bottlenecks, making autoregressive
  3D synthesis practical at scale.

## Section A — ROI inpainting model: speed & soft-edge algorithm

Faster inference for **model #3 (DualE+SPADE)** by inpainting only a cropped ROI of each
384×384 slice instead of the whole frame, while keeping the full-frame output (the rest is
pasted back unchanged). Same checkpoint (`dualE_SPADE_Decoder/135`), no retraining.


### A.1 Speed results

Batch 8, 200 test steps, 8 subjects × 23 slices = 184 slices. "Pure inference" = GPU sampling
only (`slice/s = it/s × batch ÷ steps`); "end-to-end" = full wall ÷ 184 (adds one-time model
load + per-slice TIFF saving + tensorboard).

| metric | full 384² | roi 256² | roi 128² |
|---|---|---|---|
| ROI box | (none) | `64 320 64 320` | `128 256 128 256` |
| pixel area (rel.) | 1.0 | 0.44 | 0.11 |
| per-step GPU (it/s, batch 8) | 2.93 | 6.91 | 25.18 |
| **pure inference — s/slice** | 8.53 | 3.62 | **0.99** |
| **pure inference — slice/s** | 0.117 | 0.276 | **1.01** |
| end-to-end — s/slice | 8.83 | 3.89 | 1.23 |
| end-to-end wall (184 slices) | 1624 s | 715 s | 227 s |
| peak GPU mem | ~13 GB | ~5 GB | ~1 GB |
| **speedup vs 384 (end-to-end)** | 1.0× | 2.27× | **7.15×** |

Supporting micro-benchmarks:

- **Per-step GPU vs batch** (`p_sample`, equal ~14 GB budget): 384² maxes at B=16 (42.9 ms/sample,
  OOM at 32); 128² scales to B=256 (4.35 ms/sample) → **9.87×** at equal memory. Efficient
  operating point: **128² @ B≈16** (4.75 ms/sample, 92% of peak, <1 GB).
- **Seg cache (dataloading):** uncached runs the atten CNN per slice on CPU (~103 ms/slice,
  ~10 slice/s); cached just loads the label map (~5 ms/slice, ~200 slice/s) → **21×**. This is
  the fix that lets the end-to-end speedup track the GPU speedup instead of stalling on data I/O.
- **Volume batching:** B=1→B=16 gives **7.4×** GPU per-step (amortizes fixed ~22 ms/step launch
  overhead, which dominates this small `inner_channel=32` net).

### A.2 Findings

- ROI speedup is **≈ pixel-area-proportional**: 128² ≈ 7× faster end-to-end (≈8.6× pure GPU)
  than full-384; 256² ≈ 2.3×.
- The win isn't the per-image crop alone — it's that the crop's small footprint **unlocks
  batching** the full frame can't afford. Volume-batching + the seg cache are the two enablers.
- Smaller ROI = faster, bounded only by: the box must fully contain the lesion + margin, and a
  tighter crop is more "zoomed" context than the model saw at training (full 384).

### A.3 Soft-edge ROI algorithm

A hard binary mask cropped to the ROI can leave a visible rectangular seam where the regenerated
patch meets the untouched surroundings (whenever the lesion mask reaches the box border). The
soft-edge option removes this with a feathered mask — but **where** the feather is applied matters.

**Why not feather the per-step diffusion blend.** The reverse loop updates each step as
`y_t = (1−m)·y₀ + m·ŷ_t` with *clean* `y₀`. For a binary `m` this is safe (the kept region is
either discarded next step or is a valid sample). For a fractional `m`, `predict_start_from_noise`
sees a pixel that is neither: the clean term contributes `(1−m)/√γ_t · y₀`, and `1/√γ_t` is huge at
high noise (early steps), so `ŷ₀` blows up → `clamp(−1,1)` saturates (dark) and the error compounds
over steps → a dark, noisy feather band. (Measured: ~1.4% dark pixels + inflated std.)

**Option A — sample hard, feather only at the final composite (current implementation).** The
diffusion *always* samples with the BINARY mask (hard-quality patch, no per-step corruption); the
feather is applied once, to the paste-back:

```
out = restoration(..., mask = binary)                 # hard sampling
output[box] = (1 − m_soft)·gt[box] + m_soft·out       # feathered composite (continuous edge)
```

`m_soft = feather_mask(binary_cropped_mask)` in `models/prev_seg_guided_model.py`:

1. binarize the cropped mask (0/1)
2. zero-pad by 1 px, `scipy.ndimage.distance_transform_edt`, unpad — the pad makes pixels touching
   the crop boundary feather toward 0 → **continuous ROI edge even when the lesion fills the box**
3. normalize to 0–1, clip the interior plateau at `0.3`, renormalize to 0–1 (0 at the lesion + box
   edge, ramping to 1 in the interior)

This gives a continuous boundary with a clean patch. Verified vs the buggy per-step variant
(regenerated region): dark-pixel fraction 1.4% → **0.3%**, std 0.225 → 0.199 (toward GT 0.244).
An alternative (RePaint-style: blend the per-step loop against the *noised* `y₀`,
`y_t = (1−m)·q_sample(y₀,t) + m·ŷ_t`) keeps the noise schedule consistent and would allow a genuine
soft sampling boundary, at the cost of a more invasive change.

### A.4 Reproduce

```bash
# one-time: cache the segmentation maps
python data/util/precompute_seg.py --gpu 0

# benchmark: roi-256 vs roi-128, hard or soft edge
python inference_roi.py 0 --mask_edge hard
python inference_roi.py 0 --mask_edge soft
```

Relevant flags (all on `run.py`, threaded by `inference_roi.py`):

- `--roi R0 R1 C0 C1` — inpaint only rows[R0:R1] cols[C0:C1]; paste back into the full frame
  (sides must be divisible by 8).
- `--mask_edge {hard,soft}` — binary vs distance-transform-feathered (post-crop) mask.
- `--prev_init <float>` — first-slice prev-guidance constant (default 0.0, matching #3 training;
  the legacy hard-coded value was −0.5).
- `--exp_name <name>` — override `path.exp_name` so one config serves multiple runs.

Outputs: `/home/ghc/oai_diffusion_out_2026/<exp_name>/results/{GT,Out,Mask}/` (flat layout).

## Section B — Changes vs the baseline SPADE model (#3)

Same checkpoint and network weights throughout — these are **inference/pipeline** changes, not
a retrained model. Reachable only through model #3's pipeline; the shared #3/#4 trainer/network
edits are backward-compatible (no-ops without `--roi` and at batch_size 1, except the `prev_init`
default which is now 0). Models #1/#2/#5 are untouched.

### B.1 Inference capability

- **ROI inpainting** (`--roi R0 R1 C0 C1`): crop the lesion region, run diffusion only on the
  crop, paste back into the full 384 frame — outside the box stays bit-identical to the original.
  ~7× faster at 128² (see Section A).
- **Soft ROI edge** (`--mask_edge soft`): distance-transform feather applied **after** the crop,
  so the mask tapers to 0 at the ROI box boundary → seamless paste-back. Essentially free. Brings
  model #4's "division" mask shaping into the ROI pipeline (see A.3).
- **`--prev_init <float>`**: first-slice prev-guidance constant is now configurable; **default
  0.0** (matches #3's training dataset) instead of the old hard-coded **−0.5**.
- **Exact-mask output**: `results/Mask/` now holds the actual blend mask (cropped + feathered,
  0 outside the ROI), not the pre-processing masked image — directly shows which pixels were
  regenerated and with what weight.

### B.2 Throughput / scale

- **Volume batching**: slice-major dataset so one batch = N subjects marching through slices
  0–22 in lockstep; `prev_image_dict` made per-lane batch-safe. ~7–8× GPU throughput by
  amortizing per-step launch overhead.
- **Seg/mask precompute + cached dataset**: the per-slice `atten_0706.pth` CNN (~140 ms/slice on
  CPU, the dataloading bottleneck) is precomputed once to `seg/newmask`; the cached dataset just
  loads it → ~21× faster dataloading.

### B.3 Config / I/O

- **`--exp_name`** override so one config drives multiple runs.
- One permanent config `config/finalized/pain-prev-seg-spade-batched.json` (cached + batched +
  SSD output).
- All configs' output `base_dir` → SSD `/home/ghc/oai_diffusion_out_2026/`.
- **Flat results layout**: `results/{GT,Out,Mask}/<file>` (dropped `<phase>/<epoch>/<run>/`) —
  applies to all models.
- `image_size` 256→384 in configs (was a dead UNet arg).
- Fixed a latent crash: `VisualWriter.close()` when tensorboard is off.

### B.4 Tooling / docs

- `data/util/precompute_seg.py` — GPU-batched seg caching.
- `inference_roi.py` — full-vs-ROI / soft-vs-hard benchmark harness.
- `docs/EXPERIMENTS.md` (this file), `CLAUDE.md`.
