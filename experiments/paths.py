"""Single source of truth for machine-specific paths.

Moving to a new machine? Edit the four bases below (or set the matching env vars) —
everything else (registry, gen_config, datasets, eval) derives its paths from here.

    DATA_BASE   womac4 dataset root (holds full/ and test/)
    OUT_BASE    where runs write results/checkpoints/etc (path.base_dir)
    CKPT_BASE   trained-model checkpoints (resume_state prefixes live under here)
    ATTEN_MODEL the atten/seg CNN loaded by the SPADE/seg datasets and eval.py
"""
import os

DATA_BASE = os.environ.get("OAI_DATA_BASE", "/home/gary/workspace/Data/womac4")
OUT_BASE = os.environ.get("OAI_OUT_BASE", "/home/gary/workspace/Data/womac4/out")
CKPT_BASE = os.environ.get("OAI_CKPT_BASE", "/home/gary/workspace/Data/womac4/painlog/Trained_10")
ATTEN_MODEL = os.environ.get("OAI_ATTEN", os.path.join(CKPT_BASE, "atten_0706.pth"))
