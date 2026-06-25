#!/usr/bin/env python
"""
Benchmark: ROI-256 inpainting  vs  ROI-128 inpainting  (model #3, DualE+SPADE).

Both runs use ONE permanent config (cached seg + slice-major volume-batched, output on the
SSD): config/finalized/pain-prev-seg-spade-batched.json. The only difference between the two
runs is the --roi crop size, so the wall-time delta is the pure effect of inpainting a 256x256
vs a 128x128 region. Each run gets its own exp_name via run.py --exp_name. Boxes are centered
and nested (128 box sits inside the 256 box).

Tunables (n_subjects==batch, n_timestep, seg_root, paths) live in that config -- edit it there,
not here. Requires the precomputed seg cache (data/util/precompute_seg.py -> full/seg/newmask).

Usage:   python inference_roi.py [gpu] ["roi128 box"] ["roi256 box"]
Example: python inference_roi.py 0 "128 256 128 256" "64 320 64 320"
"""
import os
import sys
import json
import time
import subprocess
from collections import OrderedDict

REPO = os.path.dirname(os.path.abspath(__file__))
os.chdir(REPO)  # configs use relative module paths

GPU = sys.argv[1] if len(sys.argv) > 1 else "0"
ROI128 = sys.argv[2] if len(sys.argv) > 2 else "128 256 128 256"   # centered 128 box; sides must be /8
ROI256 = sys.argv[3] if len(sys.argv) > 3 else "64 320 64 320"     # centered 256 box; sides must be /8
CFG = "config/finalized/pain-prev-seg-spade-batched.json"
SEG_CACHE = "/media/ExtHDD01/Dataset/paired_images/womac4/full/seg/newmask"

# ---- preflight -------------------------------------------------------------
if not os.path.isfile(CFG):
    sys.exit(f"missing config {CFG} (run from repo root)")
if not os.path.isdir(SEG_CACHE) or not os.listdir(SEG_CACHE):
    sys.exit(f"seg cache empty/missing: {SEG_CACHE}\n"
             f"  build it first:  python data/util/precompute_seg.py --gpu {GPU}")

# ---- read the baked params from the config (for labels/summary only) -------
cfg = json.loads("".join(l.split("//")[0] + "\n" for l in open(CFG)), object_pairs_hook=OrderedDict)
NSUB = cfg["datasets"]["test"]["dataloader"]["args"]["batch_size"]
STEPS = cfg["model"]["which_networks"][0]["args"]["beta_schedule"]["test"]["n_timestep"]
BASE_OUT = cfg["path"]["base_dir"]
EXP_A = f"dualE_SPADE_roi256_b{NSUB}"
EXP_B = f"dualE_SPADE_roi128_b{NSUB}"

bar = "=" * 66
print(bar)
print(" ROI inpainting benchmark (model #3, DualE+SPADE)")
print(f"   config={CFG}")
print(f"   gpu={GPU}  n_subjects/batch={NSUB}  steps={STEPS}")
print(f"   roi256=[{ROI256}]   roi128=[{ROI128}]")
print(f"   out={BASE_OUT}")
print(bar)


def run(cmd):
    """run an inline bash command, return wall seconds; abort on failure."""
    print(f"\n$ {cmd}", flush=True)
    t0 = time.time()
    rc = subprocess.run(cmd, shell=True, executable="/bin/bash").returncode
    if rc != 0:
        sys.exit(f"command failed (rc={rc}): {cmd}")
    return time.time() - t0


# ---- run A: ROI 256 -------------------------------------------------------
print(f"\n>>> [A] ROI 256 [{ROI256}]  -> {EXP_A}")
a_s = run(f"python run.py -p test -c {CFG} -gpu {GPU} --exp_name {EXP_A} --roi {ROI256}")
print(f">>> [A] roi 256 wall = {a_s:.0f}s")

# ---- run B: ROI 128 -------------------------------------------------------
print(f"\n>>> [B] ROI 128 [{ROI128}]  -> {EXP_B}")
b_s = run(f"python run.py -p test -c {CFG} -gpu {GPU} --exp_name {EXP_B} --roi {ROI128}")
print(f">>> [B] roi 128 wall = {b_s:.0f}s")

# ---- summary ---------------------------------------------------------------
print("\n" + bar)
print(f" RESULTS  ({NSUB} subjects x 23 slices = {NSUB * 23} slices, {STEPS} steps)")
print(f"   roi 256 : {a_s:5.0f}s")
print(f"   roi 128 : {b_s:5.0f}s")
if b_s > 0:
    print(f"   speedup (256->128) : {a_s / b_s:.2f}x")
print(f"   outputs  : {BASE_OUT}{EXP_A}/results , {BASE_OUT}{EXP_B}/results")
print(bar)
