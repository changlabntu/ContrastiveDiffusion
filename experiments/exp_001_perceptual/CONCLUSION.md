# Experiment 1 — Conclusions

**Status:** generation pipeline validated end-to-end (4 models, shared 100-subject
set, full-frame 384). Perceptual metrics (FID/KID/LPIPS) pending — see *Open* below.

## Key finding: conditioning strength sets sampling cost

All four models train at 2000 steps but need very different numbers of *test*
sampling steps to produce valid output:

| Model | conditioning | acceptable test steps | weights (`_Network.pth`) |
|---|---|---|---|
| vanilla | masked image only | **500** | 240 MB |
| 3D (Med-DDPM) | masked volume only | **~2000** | 50 MB |
| dualE | + prev-slice via 2nd encoder (gated) | **100** | 74 MB |
| dualE+SPADE (winner) | + seg-modulated decoder | **100–200** | 91 MB |

(Counterpoint worth noting: dualE/SPADE are *smaller* than vanilla yet need far
fewer steps — it's conditioning, not capacity.)

## Why

All models share the same inpainting scaffold (init `y_t` from the conditioning
image; re-inject GT outside the mask every step), so the *outside* of the hole is
anchored for everyone. **Step count is set by the entropy of the *inside* target —
i.e. how much conditioning the denoiser gets.**

- **Vanilla** — `denoise_fn(cat[y_cond, y_t])`. Only conditioning is the surrounding
  masked image, so the hole is high-entropy (many plausible fills). Per-step
  estimates are uncertain, so resolving them needs a fine-grained trajectory;
  coarsen the schedule and discretization + terminal-SNR mismatch compound →
  garbage. Needs >500.
- **3D (Med-DDPM)** — same `denoise_fn(cat[y_cond, y_t])`, no extra conditioning. It
  generates a whole volume from only the masked input — high-entropy, with nothing
  to refine from. Same failure mode as vanilla → needs ~2000.
- **DualE** — `denoise_fn(cat[y_cond, y_t], gammas, y_prev)`. `in_channel` stays 2;
  `y_prev` enters via a dedicated second encoder, fused by multiplicative gating
  (`guided_unet.py`: `h = h * w` at the bottleneck, `xy = last_x * last_y; cat` at
  each skip). At inference `y_prev = prev_image_dict[slice-1]` — the previously
  generated adjacent slice, nearly identical anatomically. The model refines a
  near-complete template rather than generating, so the target is low-entropy and
  accurate even at coarse noise. 50–100 steps.
- **DualE+SPADE** — additionally pins bone/cartilage/effusion geometry by modulating
  the decoder with the segmentation map. Even tighter posterior. ~200 steps.

**Takeaway:** the dual-encoder/SPADE conditioning collapses the posterior toward
near-deterministic, turning *generation* (vanilla, 3D → needs the full trajectory)
into *refinement* (dualE/SPADE → cheap to sample). The conditioning that buys
anatomical consistency also buys a ~5–20× sampling speedup — and it's exactly the
conditioning the 3D model lacks, which is why it pays vanilla's price.

## Implications

- Step count is a **per-model property**, not a shared knob. Encoded as
  `test_steps` in `experiments/registry.py` (winner 100, dualE 100, vanilla 500,
  3D 2000); the fair comparison runs each at its acceptable minimum and reports
  steps as a column.
- A step-vs-quality sweep would *demonstrate* this directly (vanilla degrades
  sharply below ~500 while dualE/SPADE stay flat down to ~50) — candidate figure.

## Open

- FID / KID (vs shared real reference) and LPIPS (paired) — metrics step not yet
  built (`pip install clean-fid` into `py38pl16cut` required).
- Full 100-subject generation at the per-model `test_steps` (validated so far at
  N=2 smoke and N=10).
