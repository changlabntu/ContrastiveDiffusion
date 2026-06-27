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


def gen_config(base_config_path, out_path, n_timestep, n_subjects=None):
    """Write a patched config to out_path and return it.

    n_timestep : sampling steps for the test schedule (standardized per experiment).
    n_subjects : winner-only volume-batch width; must equal the dataloader batch.
    """
    opt = load_config(base_config_path)
    _test_beta(opt)["n_timestep"] = int(n_timestep)
    if n_subjects is not None:
        opt["datasets"]["test"]["which_dataset"]["args"]["n_subjects"] = int(n_subjects)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(opt, f, indent=2)
    return out_path
