# Accelerating dualE_SPADE Inference (No Retraining)

Approaches to speed up inference of the **dualE_SPADE** model **without retraining the
network**.

## Current bottleneck (from the code)

`models/local_prev_seg_guided_network.py :: restoration()` runs a **standard ancestral
DDPM sampler** (ε-prediction → `predict_start_from_noise` → `q_posterior`):

- **Full 1000-step chain per slice** (`n_timestep`: 1000 test / 2000 train).
- **× 46 slices**, processed **sequentially** (autoregressive via `prev_image_dict`:
  slice *n* conditions on the generated slice *n−1*).
- **SPADE** modulates the decoder at **every** step (segmap-conditioned normalization).
- One full UNet forward per step → ~46,000 forwards for a 46-slice volume.

Because the network is ε-prediction with a fixed noise schedule, modern fast solvers
apply directly to the existing weights — you only swap the update rule.

> Note: `sample_num` in the config is the snapshot interval for `ret_arr`
> (`sample_inter = num_timesteps // sample_num`), **not** a compute multiplier. Setting
> it high (200) bloats `ret_arr` with ~200 growing-tensor concatenations — drop to ~8 for
> inference (free).

---

## Tier 1 — Replace the sampler (biggest win, pure drop-in)

1. **DPM-Solver++ / UniPC (high-order ODE solvers).** DDPM-quality in **10–20 steps**
   vs 1000 → ~50–100× fewer UNet forwards. DPM-Solver++ is designed for guided/conditional
   sampling, so it suits the SPADE + prev-slice conditioning. **Highest leverage.**
2. **DDIM (deterministic, η=0).** Simpler than DPM-Solver; ~25–50 steps (20–40×) with
   minimal quality loss. Good low-risk first step.
3. **Schedule respacing (improved-DDPM style).** Keep the ancestral sampler but recompute
   betas on an evenly-spaced subset (e.g. 250 of 1000) in `set_new_noise_schedule`.
   Trivial, ~4×.

## Tier 2 — Exploit the task structure (truncate the chain)

The generic samplers ignore that this is **inpainting with a known surround and
near-identical adjacent slices**. You don't need to start from pure noise.

4. **Warm-start / truncated sampling (SDEdit-style).** Instead of `y_t = randn` at t=T,
   initialize the masked region from the **previous slice's result** (already in
   `prev_image_dict`) or the masked GT, add noise to an intermediate level t′ ≪ T, and run
   only the last t′ steps. Consecutive slices are highly similar → potentially **another
   2–5×** on top of the fast sampler. Most task-specific lever.
5. **Convergence-based early stopping.** Monitor the change of `y_t` inside the masked
   region; stop when it plateaus. Free, saves the (often wasted) tail of the chain.

## Tier 3 — Reduce per-step cost (caching & precompute)

6. **Hoist time-invariant conditioning out of the loop.** The `y_cond` / `y_prev` encoder
   branch and the SPADE segmap don't depend on t, yet `denoise_fn` re-runs the full forward
   every step. Verify in `guided_spade_EnD_unet` whether the conditioning encoders can be
   computed **once per slice** and cached across all timesteps. (The SPADE decoder
   modulation stays in the loop, but its input segmap features can be precomputed.)
7. **DeepCache / block caching.** Deep UNet features change slowly between adjacent steps —
   cache the bottleneck/deep blocks, recompute only every 2nd–3rd step. ~1.5–2×, negligible
   quality change. Composes with the fast sampler.
8. **Masked-region / bounding-box computation.** Every step replaces the outside via
   `y_0*(1-mask) + mask*y_t`, so only the masked effusion region matters. Crop the UNet
   input to the mask bounding box (with margin) to cut per-step FLOPs.

## Tier 4 — Engineering / hardware (free, stacks with everything)

9. **Mixed precision inference** — `torch.autocast` fp16/bf16. 1.5–2×, no quality change.
10. **`torch.compile` + `channels_last` + `cudnn.benchmark=True`** on the denoise function.
    Another ~1.3–2× wall-clock.
11. **Batch across slices/samples to saturate the GPU.** Autoregression serializes *slices*,
    but you can (a) raise the batch of independent samples per step, or (b) break strict
    autoregression — generate every-other slice in parallel from real neighbors, then
    interpolate-fill the gaps — to expose slice parallelism.

## Excluded by the no-retraining constraint

Progressive distillation, consistency/LCM distillation, and guided distillation give the
largest speedups (1–4 steps) but **require training** — out of scope here. Worth revisiting
if retraining ever becomes acceptable.

---

## Recommended path

1. **DPM-Solver++ (Tier 1.1)** + **fp16 / `torch.compile` (Tier 4)** → immediate
   ~50–100× at near-zero risk.
2. **Warm-start truncation (Tier 2.4)** → exploit slice-to-slice similarity.
3. **Conditioning-cache (Tier 3.6)** → if profiling shows the encoder is a real cost.

Implement the sampler swap in `restoration()` behind a config flag so it can be A/B'd
against the current ancestral sampler.
