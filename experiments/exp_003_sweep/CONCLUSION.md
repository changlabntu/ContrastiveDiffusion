# Experiment 3 — center-seeded slice sweeps: conclusion

**Status: PENDING (not yet run).** Pipeline + harness are in place and dry-run-verified;
this file records findings once the sweeps have been generated and scored.

## Setup (locked in)

- Plug-in classes (no edits to the winner): `data.prev_seg_spade_dataset_sweep` (visiting
  order) + `models.local_prev_seg_guided_network_sweep` (order-agnostic neighbor guidance).
- Driver flags: `--sweep {left,right,both}` `--center N` (winner-only), tagged into `exp_name`
  as `_sweep<mode>[_c<center>]`. Standalone config:
  `config/finalized/pain-prev-seg-spade-sweep.json`.
- Default seed `c = slices_per_subject // 2` (11 of 23); womac4/test (745), steps 100, soft edge.

## To fill in after running

- [ ] `both` (full center-out) FID/KID/LPIPS vs exp_001 first→last — does center-seeding
      reduce error accumulation?
- [ ] `left` (center→0, unseen `s+1` direction) vs `right` (center→end, trained `s-1`
      direction) — quantify any direction penalty.
- [ ] Per-slice metric vs slice index — is the baseline's last-slice drift removed / halved by
      seeding at the center?
- [ ] Speed (should match exp_001 full-frame; only slice order changed).
