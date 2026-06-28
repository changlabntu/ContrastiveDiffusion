"""Shared, explicit test-subject selection for all experiments.

Dataset classes call ``select_test_or_none(imgs)`` at the top of their
``mode == 'test'`` branch. Behaviour is driven by the ``EXP_SUBJECTS`` env var:

    unset / empty        -> returns None; the dataset keeps its legacy selection
                            (so existing runs are byte-for-byte unchanged).
    "default"            -> uses the bundled experiments/common/subjects_100.npy
    <path to a .npy/.txt>-> uses that explicit subject-ID list

When active, it selects every slice whose *subject* (filename minus the trailing
``_<slice>.<ext>``) is in the list, ordered by (subject-in-list-order, slice).
This makes the test set identical across every model regardless of dataset class,
glob order, or the old ``i*23+x`` contiguity assumption. ``data_len`` is ignored
when active: the subject list is the single source of truth for experiment size.
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LIST = os.path.join(HERE, "subjects_100.npy")


def subject_of(path):
    """'/a/b/9002817_08_000.tif' -> '9002817_08' (drop dir, ext, and trailing _<slice>)."""
    stem = os.path.basename(path).rsplit(".", 1)[0]
    return stem.rsplit("_", 1)[0]


def _load_list(spec):
    if spec == "default":
        spec = DEFAULT_LIST
    if spec.endswith(".txt"):
        with open(spec) as f:
            return [ln.strip() for ln in f if ln.strip()]
    return [str(s) for s in np.load(spec, allow_pickle=True)]


def select_test_or_none(imgs):
    """Return the selected img paths if EXP_SUBJECTS is set, else None (legacy path)."""
    spec = os.environ.get("EXP_SUBJECTS", "").strip()
    if not spec:
        return None
    subjects = _load_list(spec)
    rank = {s: i for i, s in enumerate(subjects)}
    chosen = [p for p in imgs if subject_of(p) in rank]
    # deterministic: subjects in list order, slices ascending by filename
    chosen.sort(key=lambda p: (rank[subject_of(p)], os.path.basename(p)))
    missing = [s for s in subjects if s not in {subject_of(p) for p in chosen}]
    if missing:
        print(f"[subject_select] WARNING: {len(missing)} subjects in list not found "
              f"in data_root, e.g. {missing[:3]}")
    print(f"[subject_select] EXP_SUBJECTS active: {len(subjects)} subjects -> "
          f"{len(chosen)} slices selected")
    return chosen


def select_subjects_or_all(subjects):
    """For volume_3d datasets: filter+order subject ids by EXP_SUBJECTS.

    `subjects` is a list of subject-level ids (no _slice). Returns the subset in
    EXP_SUBJECTS order if set; otherwise returns all subjects unchanged (the test
    set has no legacy split to fall back to).
    """
    spec = os.environ.get("EXP_SUBJECTS", "").strip()
    if not spec:
        return subjects
    want = _load_list(spec)
    have = set(subjects)
    chosen = [s for s in want if s in have]
    missing = [s for s in want if s not in have]
    if missing:
        print(f"[subject_select] WARNING: {len(missing)} subjects in list not found "
              f"in data_root, e.g. {missing[:3]}")
    print(f"[subject_select] EXP_SUBJECTS active (volume_3d): {len(chosen)}/{len(subjects)} subjects selected")
    return chosen
