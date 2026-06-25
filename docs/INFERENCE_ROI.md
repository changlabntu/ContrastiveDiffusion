# ROI-Patch Inpainting (e.g. 128×128) — What Needs to Change

Goal: run dualE_SPADE inference on a small cropped ROI patch (e.g. 128×128) around the
lesion instead of the full 384×384 frame, to accelerate inference — **using the same
trained model, no retraining.**

## Short answer

**Almost arg-only, but not purely.** The **network + sampler need zero changes** —
`restoration()` and the SPADE UNet are fully resolution-agnostic, so they run on a
128×128 input as-is. But you **cannot** do it with *only* an input arg: you need a few
small, localized additions (crop in the dataset, paste-back at save, and one
autoregression caveat). All of it can be **config/arg-driven** (`roi_size`,
`roi_center` / `roi_mode`) and is confined to the dataset class + the save step. Nothing
in the model math changes.

## Data → model → save flow (for reference)

- `data/prev_seg_spade_datasetA.py :: __getitem__` builds full-frame tensors:
  `gt_image`, `cond_image`, `mask`, `mask_image`, `prev_image`, `one_hot_seg` (384×384).
- `models/prev_seg_guided_model.py :: set_input` moves them to device.
- `test()` calls `netG.restoration(cond_image, y_t=cond_image, y_0=gt_image, mask=...,
  sample_num=..., y_prev=prev_image, slice=..., seg=one_hot_seg)`.
- `restoration()` loops timesteps, blends `y_t = y_0*(1-mask) + mask*y_t` each step, uses
  `prev_image_dict[slice-1]` for prev-slice guidance, stores `prev_image_dict[slice]=y_t`.
- `writer.save_images(save_current_results())` writes results to `.../Out/`.

## What must change (in order)

1. **Compute the ROI box.** `roi_size` (e.g. 128 — must be ÷8 for the 3-stage
   downsampling; 128 ✓) and a center. Source it from an **input arg** (`roi_center=[y,x]`)
   or **auto** from the mask centroid/bbox. → new dataset args.

2. **Crop all spatially-aligned tensors to the identical box** in `__getitem__`:
   `gt_image`, `cond_image`, `mask`, `mask_image`, `prev_image`, `one_hot_seg`.
   They enter the net aligned — one mismatched crop corrupts SPADE/prev guidance.
   *Detail:* run the seg/atten model on the **full** image first, then crop `one_hot_seg`
   — don't feed it a pre-cropped image, or seg quality drops.

3. **Keep the mask strictly inside the patch with a margin.** Ensure the ROI is big enough
   (or threshold tight enough) that the inpaint mask never touches the patch edge. Then the
   existing `y_t = y_0*(1-mask) + mask*y_t` keeps the border ring = real pixels → seamless
   blend. No code, just a sizing constraint.

4. **Autoregression alignment — the one real gotcha.** `restoration()` stores
   `prev_image_dict[slice]=y_t` (the patch) and reads `prev_image_dict[slice-1]` as
   prev-slice guidance. Valid only if **every slice in a volume uses the same box
   location**.
   - **Easy path:** one **fixed box per subject/volume** (not per-slice) →
     `prev_image_dict` works unchanged, zero model edits.
   - Per-slice moving box would require storing the full-frame prev and re-cropping it each
     slice — more code. Avoid unless needed.

5. **Paste the patch back into the full frame for saving.** `restoration()` returns a
   128×128 `output`; as-is, `Out/` would hold 128² crops. Have the dataset also return the
   **full gt + box coords**, and add a few lines (in `save_current_results` or a post-step)
   to write `output` into a copy of the full image at the box. ~5–10 lines.

6. **Keep metrics consistent.** `met(self.gt_image, self.output)` needs matching sizes:
   either crop `gt_image` to the patch, or compute on the pasted full frame. One-line fix.

## What does NOT change

- `models/local_prev_seg_guided_network.py` (`restoration`, `p_sample`, SPADE forward) —
  untouched; already size-agnostic (SPADE does `F.interpolate(segmap, size=h.shape[2:])`,
  attention uses dynamic sequence length, normalization is GroupNorm not BatchNorm).
- Config `resume_state`, weights, noise schedule — untouched.
- Proof the net accepts non-default sizes: the config declares `image_size: 256` yet the
  model already runs at 384×384.

## Recommended design (arg-driven)

Add to the SPADE config's dataset args:

```jsonc
"roi_size": 128,        // ÷8
"roi_mode": "auto",     // "auto" = mask centroid (fixed per subject) | "fixed"
"roi_center": [y, x]    // used when roi_mode == "fixed"
```

Then: dataset crops (steps 1–2), enforces a fixed-per-volume box (step 4 easy path),
returns box + full image; the save step pastes back (step 5).

**Net effort:** ~30–40 lines in the dataset + ~10 at the save step, **zero in the model.**
Suggested implementation: a new `data/prev_seg_spade_datasetA_roi.py` + the paste-back,
behind a config flag, so the current full-frame run stays intact.

**Expected speedup:** conv FLOPs scale with pixel count → 384²/128² = 9× fewer pixels per
step; realistic ~5–9× wall-clock per step, and it **stacks multiplicatively** with the
sampler speedups in `IMPROVE1.md` (e.g. DPM-Solver++).

## Caveat (quality, not feasibility)

The model was trained on full-frame 384 images, so a 128 crop is a zoomed sub-region it
never saw with that global context (encoder/SPADE context loss + GroupNorm stats over a
smaller extent). Neither breaks anything, but output may drift from the full-frame result.
Mitigate with a slightly larger patch (160/192) or A/B a few slices patch-vs-full before
committing — it's training-free, so just try it.
