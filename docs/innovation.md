# Model Innovation

The progression **vanilla → dualE → dualE_SPADE (ours)** is our core contribution: a
2D slice-by-slice conditional diffusion model with progressively richer conditioning.
The **3D** model is the volumetric baseline we compare against.

All four models are Palette-style conditional diffusion (inpainting) trained on the
knee OAI/womac4 dataset. The denoiser predicts the masked (lesion/effusion) region of a
slice; what differs is the *conditioning signal* fed to that denoiser.

## The progression: vanilla → dualE → dualE_SPADE (ours)

These three are all **2D, slice-by-slice**. Each step *adds* to the previous one.

### 1. Vanilla — baseline conditional diffusion
- **Network:** `models.network` (standard Palette UNet), input = `concat(cond_image, y_t)`,
  `in_channel=2, out_channel=1`.
- **Conditioning:** only the masked current slice —
  `cond_image = img*(1-mask) + mask*noise`. The model inpaints the masked region from
  the surrounding image context.
- **Limitation:** each slice is generated independently → no awareness of neighboring
  slices and no anatomical structure → inter-slice flicker and structurally-uninformed fills.

### 2. dualE — dual-encoder, previous-slice conditioning
- **Network:** `models.local_prev_guided_network`; the denoiser also takes `y_prev`
  (the **previous adjacent slice**) as a second encoded input → hence "dual encoder."
- **Key trick (autoregressive across slices):** at inference, after slice *n* is
  generated it is cached in `prev_image_dict` and fed as `y_prev` for slice *n+1*
  (`p_sample(..., y_prev=self.prev_image_dict[slice-1])`). The first slice uses the real
  prior slice; subsequent slices condition on the model's **own** prior output.
- **Gain:** enforces **inter-slice continuity** — the volume is coherent slice-to-slice
  instead of being 46 independent images.

### 3. dualE_SPADE (ours) — dualE + SPADE segmentation guidance
- **Network:** `models.local_prev_seg_guided_network` with `guided_spade_EnD_unet`;
  denoiser signature `denoise_fn(cat[y_cond, y_t], noise_level, y_prev, guided_mask)`.
- **New signal:** the dataset emits `one_hot_seg` / `mask` (effusion/anatomy
  segmentation), passed as `seg` / `guided_mask`. **SPADE** (spatially-adaptive
  normalization) uses this map to spatially modulate the denoiser's feature
  normalization, so generation is steered by anatomical structure, not just pixel context.
- **Result:** dualE's temporal consistency **plus** structure-aware fills that respect
  the segmented effusion region. This is the full proposed method.
- **Note:** the `dualE_SPADE_division` variant is the *same weights* run with a
  distance-transform-graded soft mask instead of a binary mask — an inference-time mask
  variation, not a separate model.

**Axis of innovation:** *no context* → *+ temporal (prev-slice) context* →
*+ anatomical (segmentation / SPADE) context*, all in 2D.

## 3D — a different axis (the baseline contrast)

3D is **not** the next step in that chain — it is an alternative way to obtain
inter-slice coherence:

- **Network:** `models.3D_network` using `medddpm_unet` with `dims=3` → genuine **3D
  convolutions**.
- **Data:** `data.3D_dataset` stacks slices into a **volume cube** (`get_3D_from_ID`
  builds `img_cube`, 23 slices). Observed output: `[9, 1, 23, 384, 384]` — a whole
  23-slice volume denoised jointly (8 samples + GT).
- **Philosophy:** instead of dualE's *autoregressive 2D* approach (generate slice-by-slice,
  feed the prior slice forward), the 3D model denoises the **entire volume at once**, so
  inter-slice consistency is handled *natively* by 3D receptive fields rather than by
  sequential conditioning.

## dualE_SPADE (ours) vs 3D — the trade-off

| | dualE_SPADE (ours) | 3D |
|---|---|---|
| Spatial unit | 2D slice | 3D volume |
| Inter-slice coherence | autoregressive (prev-slice feedback) | intrinsic (3D convs) |
| Anatomical guidance | yes (SPADE segmentation) | no (plain volumetric) |
| Cost | cheap per slice (~19 it/s) | heavy (~2.3 it/s, ~8× slower) |
| Memory | low | high (full cube) |

**In one line:** the vanilla → dualE → dualE_SPADE line is *our* contribution —
progressively richer 2D conditioning (temporal, then anatomical) that keeps slice-wise
efficiency while gaining 3D-like consistency; the 3D model is the brute-force volumetric
baseline it is compared against — coherent by construction but expensive and
structure-agnostic.
