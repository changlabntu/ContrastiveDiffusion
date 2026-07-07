"""Shared generation driver: run the registry models on the (held-out) test set.

Subjects are controlled by exactly two things: a canonical subjects-file (the pool) and
a range [start:end] into it. The driver passes (subjects_file, subj_range) into each
model's config (via gen_config), and the dataset slices+selects -- no env vars, no shard
files. Full-frame 384, per-model sampling steps. Writes images to the SSD under per-model
exp_names; metrics (FID/KID/LPIPS) are a separate later step.

Baselines (vanilla, dualE, 3d): one run each over the range. Winner (batched/cached SPADE):
n_subjects IS the batch and must fit at 384, so the range is split into sub-ranges of
<= --nsub subjects; outputs accumulate in one exp_name folder (flat <subject>_<slice>.tif).

Usage (from repo root):
    python -m experiments.generate --testset --dry-run     # print commands
    python -m experiments.generate --testset --gpu 0       # all 4, all 745
    python -m experiments.generate --testset --models winner --range 0:372 --gpu 0
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np

from experiments import registry
from experiments.common.gen_config import gen_config
from experiments.paths import OUT_BASE

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = registry.REPO
TMP = os.path.join(HERE, "_tmp")          # generated configs + chunk lists (gitignored)
CANON_SUBJECTS = os.path.join(REPO, "experiments", "common", "subjects_100.npy")

# Winner center-seeded sweep variant: swaps the test dataset + network classes so slices
# are generated outward from a center slice (left/right/both) instead of first->last.
SWEEP_DATASET = ["data.prev_seg_spade_dataset_sweep", "PainDataset"]
SWEEP_NETWORK = ["models.local_prev_seg_guided_network_sweep", "Network"]

# Per-model default batch. Winner's batch is its chunk width (--nsub), set at runtime.
DEFAULT_BATCH = {"vanilla": 8, "dualE": 1, "3d": 1}
# dualE's restoration keys prev_image_dict by a scalar slice index shared across the
# batch (int(slice)), so it ONLY runs at batch 1 -- enforced regardless of --batch.
FORCE_BATCH = {"dualE": 1}


def sh(cmd, dry):
    """Print and (unless dry) run a command in the repo root. Returns (returncode, wall_seconds)."""
    print("  $", " ".join(cmd))
    if dry:
        return 0, 0.0
    t0 = time.time()
    rc = subprocess.call(cmd, cwd=REPO, env=dict(os.environ))
    return rc, time.time() - t0


def run_baseline(key, steps, gpu, batch, exp_name, dry, test_args, tmp_tag=None, n_subjects=None):
    # exp_name = output folder (shared across fan-out shards); tmp_tag = unique _tmp file stem.
    # Subjects come entirely from test_args (subjects_file + subj_range), patched into the config.
    m = registry.get(key)
    tmp_tag = tmp_tag or exp_name
    cfg = gen_config(registry.config_path(key),
                     os.path.join(TMP, f"{tmp_tag}.json"), n_timestep=steps, test_args=test_args,
                     base_dir=OUT_BASE, resume_state=m["checkpoint"])
    cmd = ["python", "run.py", "-p", "test", "-c", cfg, "-gpu", gpu,
           "-b", str(batch), "--exp_name", exp_name] + m["run_args"]
    rc, t = sh(cmd, dry)
    if t and n_subjects:
        print(f"  [time] {exp_name}: {n_subjects} subjects in {t:.0f}s = {t / n_subjects:.1f}s/subject (avg)")
    return rc


def winner_flags(default_run_args, roi, mask_edge, prev_init):
    """Winner's run.py flags = registry defaults (default_run_args) with CLI overrides applied."""
    d, a, i = {}, list(default_run_args), 0
    while i < len(a):
        if a[i] == "--roi":
            d["roi"] = a[i + 1:i + 5]; i += 5
        elif a[i] == "--mask_edge":
            d["mask_edge"] = a[i + 1]; i += 2
        elif a[i] == "--prev_init":
            d["prev_init"] = a[i + 1]; i += 2
        else:
            i += 1
    if roi is not None:
        d["roi"] = [str(x) for x in roi]
    if mask_edge is not None:
        d["mask_edge"] = mask_edge
    if prev_init is not None:
        d["prev_init"] = str(prev_init)
    flags = ["--roi", *d["roi"], "--mask_edge", d["mask_edge"]]
    if "prev_init" in d:
        flags += ["--prev_init", d["prev_init"]]
    return flags


def run_winner(key, steps, gpu, nsub, exp_name, dry, test_args, rng, tmp_tag=None,
               roi=None, mask_edge=None, prev_init=None, sweep=None, center=None,
               slice_start=None, n_slices=None):
    # winner needs n_subjects == batch (can't be the whole range at 384), so split the
    # range into sub-ranges of <= nsub subjects -- each chunk is just a narrower subj_range.
    m = registry.get(key)
    tmp_tag = tmp_tag or exp_name
    flags = winner_flags(m["run_args"], roi, mask_edge, prev_init)
    # center-seeded sweep: swap dataset+network classes and pass sweep/center as dataset args.
    ds_name = net_name = None
    sweep_args = {}
    if sweep is not None:
        ds_name, net_name = SWEEP_DATASET, SWEEP_NETWORK
        sweep_args["sweep"] = sweep
        if center is not None:
            sweep_args["center"] = int(center)
    # slice window: cap slices_per_subject and/or offset its start (target the volume TOP).
    # Only the winner's SPADE dataset accepts slice_start, so these stay winner-only.
    if n_slices is not None:
        sweep_args["slices_per_subject"] = int(n_slices)
    if slice_start is not None:
        sweep_args["slice_start"] = int(slice_start)
    start, end = rng
    starts = list(range(start, end, nsub))
    win_note = f"[{slice_start or 0}:" + (f"{(slice_start or 0) + n_slices})" if n_slices is not None else "end)")
    print(f"  winner: subjects[{start}:{end}] = {end - start} -> {len(starts)} chunks of <= {nsub} "
          f"| {' '.join(flags)}" + (f" | sweep={sweep} center={center}" if sweep else "")
          + (f" | slices{win_note}" if (slice_start is not None or n_slices is not None) else ""))
    rc = 0
    times = []  # (wall_seconds, n_subjects_in_chunk)
    for ci, cs in enumerate(starts):
        ce = min(cs + nsub, end)
        w = ce - cs
        cfg = gen_config(registry.config_path(key),
                         os.path.join(TMP, f"{tmp_tag}_chunk{ci:02d}.json"),
                         n_timestep=steps, n_subjects=w,
                         test_args={**test_args, "subj_range": [cs, ce], **sweep_args},
                         base_dir=OUT_BASE, resume_state=m["checkpoint"],
                         test_dataset_name=ds_name, network_name=net_name)
        cmd = ["python", "run.py", "-p", "test", "-c", cfg, "-gpu", gpu,
               "-b", str(w), "--exp_name", exp_name] + flags
        r, t = sh(cmd, dry)
        rc |= r
        if t:
            # subjects in a chunk run in parallel (batch), so per-subject is amortized over w
            print(f"  [time] chunk {ci:02d} subjects[{cs}:{ce}] ({w}): {t:.0f}s = {t / w:.1f}s/subject")
            times.append((t, w))
    if times:
        T = sum(t for t, _ in times)
        N = sum(w for _, w in times)
        print(f"  [time] {exp_name} AVERAGE: {T / N:.1f}s/subject over {N} subjects ({T:.0f}s total)")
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
    ap.add_argument("--roi", type=int, nargs=4, default=None, metavar=("R0", "R1", "C0", "C1"),
                    help="winner ROI box (overrides registry default 0 384 0 384); e.g. 128 256 128 256")
    ap.add_argument("--mask-edge", dest="mask_edge", choices=["hard", "soft"], default=None,
                    help="winner mask edge (overrides registry default 'soft')")
    ap.add_argument("--prev-init", dest="prev_init", type=float, default=None,
                    help="winner first-slice prev-guidance constant (default 0.0)")
    ap.add_argument("--sweep", choices=["left", "right", "both"], default=None,
                    help="winner center-seeded slice order: left (center->0), right (center->end), "
                         "both (full volume). Default: legacy first->last.")
    ap.add_argument("--center", type=int, default=None,
                    help="winner sweep seed slice (default: slices_per_subject // 2). Needs --sweep.")
    ap.add_argument("--slice-start", dest="slice_start", type=int, default=None,
                    help="winner: first volume slice to generate (default 0). Windows slices "
                         "[slice_start, slice_start+n_slices); pair with --n-slices to target the "
                         "TOP of the volume, e.g. --slice-start 12 --n-slices 11 -> slices 12..22.")
    ap.add_argument("--n-slices", dest="n_slices", type=int, default=None,
                    help="winner: slices per subject to generate (default: registry "
                         "slices_per_subject). Caps the window; required to use --slice-start.")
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

    # Subjects = one canonical list path + a range. Nothing else: the dataset is told
    # (subjects_file, subj_range) via the config (gen_config test_args) and slices/selects.
    canon_file = os.path.join(REPO, "experiments", "common",
                              "subjects_test745.npy" if args.testset else "subjects_100.npy")
    pool_len = len(np.load(canon_file, allow_pickle=True))

    # range START:END (0-indexed, end-exclusive); --limit N == --range 0:N; default = whole pool
    if args.range is not None:
        a, b = args.range.split(":")
        rng = (int(a), int(b))
    elif limit is not None:
        rng = (0, limit)
    else:
        rng = (0, pool_len)
    rng = (max(0, rng[0]), min(rng[1], pool_len))
    if rng[0] >= rng[1]:
        sys.exit(f"range {rng[0]}:{rng[1]} selects 0 subjects (pool size {pool_len})")

    # slice windowing (--slice-start / --n-slices) is winner-only and only meaningful on the
    # 3D test set. Validate the window fits inside the volume before launching anything.
    if args.slice_start is not None or args.n_slices is not None:
        if not args.testset:
            sys.exit("--slice-start/--n-slices need --testset (they window a 3D test volume)")
        if keys != ["winner"] and "winner" in keys:
            print("  [note] --slice-start/--n-slices apply to the winner only; baselines run full volume")
        elif "winner" not in keys:
            sys.exit("--slice-start/--n-slices are winner-only; add winner to --models")
        vol_slices = int(registry.TEST_SET["slices_per_subject"])
        s0 = args.slice_start or 0
        ns = args.n_slices if args.n_slices is not None else vol_slices
        if s0 < 0 or ns <= 0 or s0 + ns > vol_slices:
            sys.exit(f"slice window [{s0}:{s0 + ns}) out of volume [0:{vol_slices})")

    # base test-dataset args: repoint to womac4/test (+ volume_3d) for --testset; always carry
    # the subjects-file path. subj_range is added per call (whole range for baselines, per-chunk
    # for the winner).
    base_test_args = dict(registry.TEST_SET) if args.testset else {}
    base_test_args["subjects_file"] = canon_file

    # exp_id (= output folder) stays CLEAN of the range, so fan-out shards share one tree;
    # the range only tags the _tmp file stems so concurrent processes don't clobber each other.
    exp_id = args.exp_id if args.exp_id is not None else ("smoke" if args.smoke else ("test" if args.testset else "exp001"))
    tag = f"_r{rng[0]}_{rng[1]}"

    # winner exp_name tag: full frame [0,384,0,384] -> no roi tag; non-default edge (hard) -> _hard.
    # (so soft/hard and 128/256/full write to distinct trees, no collision.)
    win_tag = ""
    if args.roi is not None and list(args.roi) != [0, 384, 0, 384]:
        h, w = args.roi[1] - args.roi[0], args.roi[3] - args.roi[2]
        win_tag += f"_roi{h}" if h == w else f"_roi{h}x{w}"
    if args.mask_edge is not None and args.mask_edge != "soft":
        win_tag += f"_{args.mask_edge}"
    if args.sweep is not None:
        win_tag += f"_sweep{args.sweep}" + (f"_c{args.center}" if args.center is not None else "")
    if args.slice_start is not None or args.n_slices is not None:
        vol_slices = int(registry.TEST_SET["slices_per_subject"])
        s0 = args.slice_start or 0
        ns = args.n_slices if args.n_slices is not None else vol_slices
        win_tag += f"_sl{s0}n{ns}"

    steps_note = "--steps override" if args.steps is not None else ("smoke=10" if args.smoke else "per-model registry")
    print(f"== generation | steps={steps_note} gpu={args.gpu} nsub={nsub} subjects[{rng[0]}:{rng[1]}]/{pool_len} "
          f"models={keys} exp_id={exp_id} testset={args.testset} {'(DRY RUN)' if args.dry_run else ''} ==")
    rc = 0
    for key in keys:
        steps = steps_for(key)
        rtag = win_tag if key == "winner" else ""   # ROI/edge tags apply only to the winner
        exp_name = f"{exp_id}_{key}{rtag}_s{steps}"  # output folder (shared across fan-out shards)
        tmp_tag = f"{exp_name}{tag}"                 # _tmp file stem (unique per shard)
        print(f"\n--- {key}: {registry.get(key)['label']} (steps={steps}) -> exp_name={exp_name} ---")
        if key == "winner":
            rc |= run_winner(key, steps, args.gpu, nsub, exp_name, args.dry_run, base_test_args, rng, tmp_tag,
                             roi=args.roi, mask_edge=args.mask_edge, prev_init=args.prev_init,
                             sweep=args.sweep, center=args.center,
                             slice_start=args.slice_start, n_slices=args.n_slices)
        else:
            if key in FORCE_BATCH:
                batch = FORCE_BATCH[key]
            else:
                batch = args.batch if args.batch is not None else DEFAULT_BATCH[key]
            test_args = {**base_test_args, "subj_range": [rng[0], rng[1]]}
            rc |= run_baseline(key, steps, args.gpu, batch, exp_name, args.dry_run, test_args, tmp_tag,
                               n_subjects=rng[1] - rng[0])
    print(f"\n== done (exit {rc}). outputs under each config's base_dir/<exp_name>/results ==")
    sys.exit(rc)


if __name__ == "__main__":
    main()
