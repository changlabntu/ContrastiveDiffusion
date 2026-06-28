"""Experiment 1 -- generation step: run all 4 models on the shared 100-subject set.

Full-frame 384, standardized sampling steps (default 200), same subjects for every
model (EXP_SUBJECTS). Writes images to the SSD under per-model exp_names; metrics
(FID/KID/LPIPS) are a separate later step that reads those folders.

Baselines (vanilla, dualE, 3d): one run each over all 100 subjects with normal
batching. Winner (batched/cached SPADE): n_subjects IS the batch and must fit at
384, so it is run in chunks of --nsub subjects, each chunk a per-chunk EXP_SUBJECTS
list; outputs accumulate in one exp_name folder (flat <subject>_<slice>.tif layout,
so chunks never collide).

Usage (from repo root):
    python -m experiments.exp_001_perceptual.generate --dry-run         # print commands
    python -m experiments.exp_001_perceptual.generate --gpu 0           # run all 4
    python -m experiments.exp_001_perceptual.generate --models winner   # one model
    python -m experiments.exp_001_perceptual.generate --steps 200 --nsub 10 --batch 8
"""
import argparse
import os
import subprocess
import sys

import numpy as np

from experiments import registry
from experiments.common.gen_config import gen_config
from experiments.paths import OUT_BASE

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = registry.REPO
TMP = os.path.join(HERE, "_tmp")          # generated configs + chunk lists (gitignored)
CANON_SUBJECTS = os.path.join(REPO, "experiments", "common", "subjects_100.npy")

# Per-model default batch. Winner's batch is its chunk width (--nsub), set at runtime.
DEFAULT_BATCH = {"vanilla": 8, "dualE": 1, "3d": 1}
# dualE's restoration keys prev_image_dict by a scalar slice index shared across the
# batch (int(slice)), so it ONLY runs at batch 1 -- enforced regardless of --batch.
FORCE_BATCH = {"dualE": 1}


def sh(cmd, env, dry):
    """Print and (unless dry) run a command in the repo root with extra env."""
    print("  $", " ".join(cmd), f"   [EXP_SUBJECTS={env.get('EXP_SUBJECTS')}]")
    if dry:
        return 0
    full = dict(os.environ, **env)
    return subprocess.call(cmd, cwd=REPO, env=full)


def run_baseline(key, steps, gpu, batch, exp_name, dry, exp_subjects, test_args=None, tmp_tag=None):
    # exp_name = output folder (shared across fan-out shards); tmp_tag = unique _tmp file stem
    m = registry.get(key)
    tmp_tag = tmp_tag or exp_name
    cfg = gen_config(registry.config_path(key),
                     os.path.join(TMP, f"{tmp_tag}.json"), n_timestep=steps, test_args=test_args,
                     base_dir=OUT_BASE)
    cmd = ["python", "run.py", "-p", "test", "-c", cfg, "-gpu", gpu,
           "-b", str(batch), "--exp_name", exp_name] + m["run_args"]
    return sh(cmd, {"EXP_SUBJECTS": exp_subjects}, dry)


def run_winner(key, steps, gpu, nsub, exp_name, dry, subjects_file, test_args=None, tmp_tag=None):
    # exp_name = output folder (shared across fan-out shards); tmp_tag = unique _tmp file stem
    m = registry.get(key)
    tmp_tag = tmp_tag or exp_name
    subs = [str(s) for s in np.load(subjects_file, allow_pickle=True)]
    chunks = [subs[i:i + nsub] for i in range(0, len(subs), nsub)]
    print(f"  winner: {len(subs)} subjects -> {len(chunks)} chunks of <= {nsub} "
          f"(batch == chunk width, full-frame 384)")
    rc = 0
    for ci, chunk in enumerate(chunks):
        w = len(chunk)  # last chunk may be smaller; n_subjects and batch must match it
        clist = os.path.join(TMP, f"{tmp_tag}_chunk{ci:02d}.npy")
        if not dry:
            np.save(clist, np.array(chunk, dtype=object))
        cfg = gen_config(registry.config_path(key),
                         os.path.join(TMP, f"{tmp_tag}_chunk{ci:02d}.json"),
                         n_timestep=steps, n_subjects=w, test_args=test_args, base_dir=OUT_BASE)
        cmd = ["python", "run.py", "-p", "test", "-c", cfg, "-gpu", gpu,
               "-b", str(w), "--exp_name", exp_name] + m["run_args"]
        rc |= sh(cmd, {"EXP_SUBJECTS": clist}, dry)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=None,
                    help="sampling steps override (default: per-model registry test_steps; smoke 10)")
    ap.add_argument("--gpu", default="0", help="gpu id(s) passed to run.py -gpu")
    ap.add_argument("--batch", type=int, default=None, help="override baseline batch")
    ap.add_argument("--nsub", type=int, default=None, help="winner chunk width == its batch (default 10; smoke 2)")
    ap.add_argument("--models", default=",".join(registry.ORDER),
                    help="comma list subset of: " + ",".join(registry.ORDER))
    ap.add_argument("--exp-id", default=None)
    ap.add_argument("--limit", type=int, default=None,
                    help="use only the first N subjects of the pool (= --range 0:N)")
    ap.add_argument("--range", default=None,
                    help="subject range START:END of the pool (0-indexed, end-exclusive); "
                         "for GPU fan-out, e.g. --range 0:372 on gpu0 and --range 372:745 on gpu1")
    ap.add_argument("--smoke", action="store_true",
                    help="2-subject, few-step end-to-end check (exp_id=smoke)")
    ap.add_argument("--testset", action="store_true",
                    help="run on the held-out womac4/test set (3D volumes, 745 subjects)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.makedirs(TMP, exist_ok=True)
    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    bad = [k for k in keys if k not in registry.MODELS]
    if bad:
        sys.exit(f"unknown model keys: {bad}; valid: {registry.ORDER}")

    # per-model steps: --steps overrides; smoke forces 10; else each model's registry budget.
    def steps_for(key):
        if args.steps is not None:
            return args.steps
        return 10 if args.smoke else registry.test_steps(key)
    nsub = args.nsub if args.nsub is not None else (2 if args.smoke else 10)
    limit = 2 if args.smoke else args.limit           # None => all subjects

    # subject pool + test-dataset repointing: womac4/test (745, 3D volumes) vs full/ (100)
    test_args = registry.TEST_SET if args.testset else None
    canon_file = os.path.join(REPO, "experiments", "common",
                              "subjects_test745.npy" if args.testset else "subjects_100.npy")

    # range START:END (0-indexed, end-exclusive) takes precedence over --limit (= 0:N)
    rng = None
    if args.range is not None:
        a, b = args.range.split(":")
        rng = (int(a), int(b))
    elif limit is not None:
        rng = (0, limit)

    # exp_id (= output folder) stays CLEAN of the range, so fan-out shards all write to the
    # same tree (e.g. test_winner_s100). The range only tags the _tmp file stems so concurrent
    # GPU processes don't clobber each other's generated configs / chunk lists.
    exp_id = args.exp_id if args.exp_id is not None else ("smoke" if args.smoke else ("test" if args.testset else "exp001"))
    tag = f"_r{rng[0]}_{rng[1]}" if rng is not None else ""   # _tmp uniqueness only

    if rng is not None:
        # slice the pool -> _tmp shard; used by baselines AND winner chunks
        pool = [str(s) for s in np.load(canon_file, allow_pickle=True)]
        subs = pool[rng[0]:rng[1]]
        if not subs:
            sys.exit(f"--range {rng[0]}:{rng[1]} selects 0 subjects (pool size {len(pool)})")
        subj_file = os.path.join(TMP, f"subjects_{exp_id}{tag}.npy")
        np.save(subj_file, np.array(subs, dtype=object))  # tiny; written even in dry-run
        winner_subjects = subj_file
        baseline_subjects = subj_file
        print(f"[{exp_id}] subjects[{rng[0]}:{rng[1]}] = {len(subs)} of {len(pool)}: {subs[:3]}{' ...' if len(subs) > 3 else ''}")
    else:
        winner_subjects = canon_file                  # full pool, chunked
        baseline_subjects = canon_file                # full pool in one run

    steps_note = "--steps override" if args.steps is not None else ("smoke=10" if args.smoke else "per-model registry")
    print(f"== exp 1 generation | steps={steps_note} gpu={args.gpu} nsub={nsub} "
          f"models={keys} exp_id={exp_id} testset={args.testset} {'(DRY RUN)' if args.dry_run else ''} ==")
    rc = 0
    for key in keys:
        steps = steps_for(key)
        exp_name = f"{exp_id}_{key}_s{steps}"   # output folder (shared across fan-out shards)
        tmp_tag = f"{exp_name}{tag}"            # _tmp file stem (unique per shard)
        print(f"\n--- {key}: {registry.get(key)['label']} (steps={steps}) -> exp_name={exp_name} ---")
        if key == "winner":
            rc |= run_winner(key, steps, args.gpu, nsub, exp_name, args.dry_run, winner_subjects, test_args, tmp_tag)
        else:
            if key in FORCE_BATCH:
                batch = FORCE_BATCH[key]
            else:
                batch = args.batch if args.batch is not None else DEFAULT_BATCH[key]
            rc |= run_baseline(key, steps, args.gpu, batch, exp_name, args.dry_run, baseline_subjects, test_args, tmp_tag)
    print(f"\n== done (exit {rc}). outputs under each config's base_dir/<exp_name>/results ==")
    sys.exit(rc)


if __name__ == "__main__":
    main()
