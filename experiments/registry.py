"""Single source of truth for the models compared across all experiments.

Four models. Every experiment imports this so configs/checkpoints/labels are
never re-typed. Static identity only — per-experiment knobs (n_timestep, exp_name,
n_subjects, gpu) are passed at run time, not stored here.

All four are launched through `run.py -p test -c <config> --exp_name <name>`
(the winner's inference_roi.py is just a wrapper around the same call). `run_args`
holds the model-specific extra flags; `config_overrides` lists config-only knobs a
run script must patch in (run.py has no CLI for them).

Inspect / validate:  python -m experiments.registry
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))

# Shared real-image test source (already local on this workstation). Each model's
# config test data_root resolves here; the GT slices of EXP_SUBJECTS are the FID/KID
# reference.
TEST_DATA_ROOT = "/media/ExtHDD01/Dataset/paired_images/womac4/full/a/*"

# Held-out test set (womac4/test): 745 subjects as subject-level 3D tifs (23,384,384).
# a/aeff/meanA8bit are byte-identical to full/; newmask was assembled from full/seg/newmask.
# Passed to gen_config(test_args=...) to repoint the test dataloader + enable volume_3d.
TEST_SET = {
    "data_root": "/media/ExtHDD01/Dataset/paired_images/womac4/test/a/*",
    "eff_root":  "/media/ExtHDD01/Dataset/paired_images/womac4/test/aeff",
    "mean_root": "/media/ExtHDD01/Dataset/paired_images/womac4/test/meanA8bit",
    "seg_root":  "/media/ExtHDD01/Dataset/paired_images/womac4/test/newmask",
    "volume_3d": True,
    "slices_per_subject": 23,
}

# Display / iteration order: winner first, then the three baselines.
ORDER = ["winner", "vanilla", "dualE", "3d"]

MODELS = {
    "winner": {
        "label": "DualE+SPADE (ROI+soft, full-frame@384)",
        "config": "config/finalized/pain-prev-seg-spade-batched.json",
        "checkpoint": "/media/ExtHDD01/logs/painlog/Trained_10/dualE_SPADE_Decoder/135",
        "test_dataset": "data.prev_seg_spade_dataset_cached",
        # acceptable minimum sampling steps (strong conditioning -> low-entropy posterior).
        "test_steps": 100,
        # ROI = whole frame -> paste-back/feather are no-ops; pure full-frame generation.
        "run_args": ["--roi", "0", "384", "0", "384", "--mask_edge", "soft"],
        # config-only knobs a run script must patch: standardize steps, load all subjects.
        "config_overrides": {"n_timestep": None, "n_subjects": None},
        "notes": "winner pipeline; same checkpoint as the ROI speed test (exp 4).",
    },
    "vanilla": {
        "label": "Vanilla Palette",
        "config": "config/finalized/pain.json",
        "checkpoint": "/media/ExtHDD01/logs/painlog/Trained_10/vanilla/checkpoint/60",
        "test_dataset": "data.dataset",
        "test_steps": 500,  # weak conditioning (masked image only) -> needs a fine trajectory
        "run_args": [],
        "config_overrides": {"n_timestep": None},
        "notes": "",
    },
    "dualE": {
        "label": "DualE",
        "config": "config/finalized/pain-prev.json",
        "checkpoint": "/media/ExtHDD01/logs/painlog/Trained_10/dualE/checkpoint/105",
        "test_dataset": "data.prev_dataset",
        "test_steps": 100,  # prev-slice template via 2nd encoder -> low-entropy refinement
        "run_args": [],
        "config_overrides": {"n_timestep": None},
        "notes": "",
    },
    "3d": {
        "label": "3D (Med-DDPM)",
        "config": "config/finalized/3D_model.json",
        "checkpoint": "/media/ExtHDD01/logs/painlog/Trained_10/3D/checkpoint/255",
        "test_dataset": "data.3D_dataset",
        "test_steps": 2000,  # whole-volume gen, no template/seg -> needs the full train budget
        "run_args": [],
        "config_overrides": {"n_timestep": None},
        "notes": "autoregressive volume model; slices compared to the 2D models.",
    },
}


def get(key):
    """Return the registry entry for a model key (raises KeyError if unknown)."""
    return MODELS[key]


def config_path(key):
    """Absolute path to the model's finalized config."""
    return os.path.join(REPO, MODELS[key]["config"])


def test_steps(key):
    """Acceptable-minimum sampling steps for this model (its native test budget)."""
    return MODELS[key]["test_steps"]


def checkpoint_files(key):
    """The three files a resume_state prefix expands to (ema is optional/absent)."""
    p = MODELS[key]["checkpoint"]
    return {"network": p + "_Network.pth", "ema": p + "_ema.pth", "state": p + ".state"}


def validate():
    """Check every config + required checkpoint file exists. Returns list of problems."""
    problems = []
    for key in ORDER:
        cfg = config_path(key)
        if not os.path.isfile(cfg):
            problems.append(f"[{key}] missing config: {cfg}")
        ck = checkpoint_files(key)
        for req in ("network", "state"):
            if not os.path.isfile(ck[req]):
                problems.append(f"[{key}] missing checkpoint {req}: {ck[req]}")
    return problems


if __name__ == "__main__":
    print(f"{'key':8s} {'label':40s} {'steps':6s} {'ckpt ok':8s} {'cfg ok':7s} run_args")
    for key in ORDER:
        m = MODELS[key]
        ck = checkpoint_files(key)
        ckpt_ok = os.path.isfile(ck["network"]) and os.path.isfile(ck["state"])
        cfg_ok = os.path.isfile(config_path(key))
        print(f"{key:8s} {m['label']:40s} {m['test_steps']:<6d} {str(ckpt_ok):8s} {str(cfg_ok):7s} {' '.join(m['run_args'])}")
    probs = validate()
    print()
    if probs:
        print("PROBLEMS:")
        for p in probs:
            print("  -", p)
    else:
        print("OK: all configs and checkpoints present.")
