"""Generate a run-ready config from a finalized config + experiment overrides.

run.py exposes no CLI for `n_timestep` (sampling steps) or `n_subjects` (winner
volume-batch width) -- they live only in the JSON. Experiments standardize those
per run, so we load the base config (stripping `//` comments exactly as
core.praser does), patch the knobs, and write a clean-JSON temp config that run.py
reads with `-c`.

    from experiments.common.gen_config import gen_config
    cfg = gen_config("config/finalized/pain.json", "_tmp/pain_s200.json", n_timestep=200)
"""
import os
import json
from collections import OrderedDict


def load_config(path):
    """Parse a `//`-commented config the same way core.praser.parse does."""
    with open(path, "r") as f:
        json_str = "".join(line.split("//")[0] + "\n" for line in f)
    return json.loads(json_str, object_pairs_hook=OrderedDict)


def _test_beta(opt):
    # which_networks is a 1-element list; the diffusion wrapper holds beta_schedule.
    return opt["model"]["which_networks"][0]["args"]["beta_schedule"]["test"]


def gen_config(base_config_path, out_path, n_timestep, n_subjects=None, test_args=None,
               base_dir=None, resume_state=None, test_dataset_name=None, network_name=None):
    """Write a patched config to out_path and return it.

    n_timestep   : sampling steps for the test schedule (standardized per experiment).
    n_subjects   : winner-only volume-batch width; must equal the dataloader batch.
    test_args    : dict of test-dataset arg overrides (e.g. point at womac4/test and
                   enable volume_3d). seg_root is only applied if the dataset uses it.
    base_dir     : output root (path.base_dir); defaults to the config's own value.
    resume_state : checkpoint prefix (the model weights to load); defaults to the
                   config's own value. Pass the registry checkpoint so the loaded
                   weights track CKPT_BASE (experiments/paths.py) instead of the
                   machine-specific path baked into the config JSON.
    test_dataset_name : optional ["module.path", "ClassName"] to swap the test
                   dataset class (e.g. the center-seeded sweep variant).
    network_name : optional ["module.path", "ClassName"] to swap the diffusion
                   network class (which_networks[0]).
    """
    opt = load_config(base_config_path)
    _test_beta(opt)["n_timestep"] = int(n_timestep)
    if base_dir is not None:
        opt["path"]["base_dir"] = base_dir
    if resume_state is not None:
        opt["path"]["resume_state"] = resume_state
    if test_dataset_name is not None:
        opt["datasets"]["test"]["which_dataset"]["name"] = list(test_dataset_name)
    if network_name is not None:
        opt["model"]["which_networks"][0]["name"] = list(network_name)
    a = opt["datasets"]["test"]["which_dataset"]["args"]
    if n_subjects is not None:
        a["n_subjects"] = int(n_subjects)
    if test_args:
        for k, v in test_args.items():
            if k == "seg_root" and "seg_root" not in a:
                continue  # non-SPADE datasets don't take seg_root
            a[k] = v
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(opt, f, indent=2)
    return out_path
