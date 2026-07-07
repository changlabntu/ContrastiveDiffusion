"""3D-volume test I/O for the womac4/test layout.

The `full/` data is one 2D `.tif` per slice (`<subject>_<slice>.tif`, shape HxW).
The `womac4/test/` data is one 3D `.tif` per subject (`<subject>.tif`, shape
(S,H,W)). When a dataset runs in `volume_3d` mode, its root dirs hold subject-level
volumes; this layer lets the existing per-slice `__getitem__` code work unchanged
by reading slice *s* out of `<subject>.tif`.

Design: keep `self.imgs` as a flat list of per-slice *ids* (`<subject>_<slice>.tif`)
in both modes. Every `tiff.imread(os.path.join(root, id))` becomes
`reader.read_id(root, id, volume_3d)`:
  - 2D mode -> `tiff.imread(os.path.join(root, id))` (unchanged behaviour);
  - 3D mode -> slice s of `<subject>.tif` under `root`, with a 1-volume cache per
    root (datasets iterate slices subject-major, so each file is read once).
"""
import os
import glob
import tifffile as tiff


def split_id(id):
    """'9000798_00_005.tif' -> ('9000798_00', 5)."""
    stem = os.path.splitext(os.path.basename(id))[0]
    subject, sl = stem.rsplit("_", 1)
    return subject, int(sl)


def make_ids(subjects, slices_per_subject, slice_start=0):
    """Subject-major flat list of per-slice ids, mirroring the 2D glob order.

    slice_start offsets the window: slices [slice_start, slice_start+slices_per_subject)
    instead of [0, slices_per_subject). Lets a capped run target the TOP of the volume
    (e.g. slice_start=12, slices_per_subject=11 -> slices 12..22) rather than the bottom.
    """
    return [f"{sub}_{s:03d}.tif" for sub in subjects
            for s in range(slice_start, slice_start + slices_per_subject)]


def subjects_from_glob(data_root):
    """Subject ids (stems) of the subject-level volumes matched by a glob/dir."""
    paths = sorted(glob.glob(data_root))
    return [os.path.splitext(os.path.basename(p))[0] for p in paths]


def volume_slice_count(data_root, subject):
    """Number of slices in a subject volume (z dim of the 3D tif)."""
    d = data_root.rstrip("/*")
    return tiff.imread(os.path.join(d, subject + ".tif")).shape[0]


def _subject_of_path(p):
    """2D per-slice path -> subject id (drop dir, ext, and trailing _<slice>)."""
    return os.path.splitext(os.path.basename(p))[0].rsplit("_", 1)[0]


def build_test_imgs(data_root, mode, data_len, split, volume_3d, slices_per_subject,
                    subjects_file=None, subj_range=None, save_test_ids=False, slice_start=0):
    """Build self.imgs (2D per-slice paths, or 3D synthetic per-slice ids).

    Single subject-selection mechanism -- no env vars: in test mode, if `subjects_file`
    is given, the subjects are that list sliced by `subj_range=[start, end]` (0-indexed,
    end-exclusive); selection works for both the 2D (per-slice files) and volume_3d
    (per-subject volumes) layouts. Without `subjects_file`, falls back to the original
    train[split::4] split (so finalized configs / training behave as before).
    """
    import numpy as np
    imgs = sorted(glob.glob(data_root))
    assert len(imgs) > 0, f"len of data_root({data_root}) = 0, correct data_root in config file."

    if mode == 'test' and subjects_file:
        subs = [str(s) for s in np.load(subjects_file, allow_pickle=True)]
        if subj_range is not None:
            subs = subs[int(subj_range[0]):int(subj_range[1])]
        rank = {s: i for i, s in enumerate(subs)}
        want = set(subs)
        if volume_3d:
            have = {os.path.splitext(os.path.basename(p))[0] for p in imgs}
            chosen = [s for s in subs if s in have]
            missing = [s for s in subs if s not in have]
            if missing:
                print(f"[build_test_imgs] WARNING: {len(missing)} subjects not in {data_root}, e.g. {missing[:3]}")
            print(f"[build_test_imgs] subjects_file+range: {len(chosen)} subjects x {slices_per_subject} slices"
                  + (f" (slice_start={slice_start} -> slices {slice_start}..{slice_start + slices_per_subject - 1})" if slice_start else ""))
            return make_ids(chosen, slices_per_subject, slice_start)
        sel = [p for p in imgs if _subject_of_path(p) in want]
        sel.sort(key=lambda p: (rank[_subject_of_path(p)], os.path.basename(p)))
        print(f"[build_test_imgs] subjects_file+range: "
              f"{len(set(_subject_of_path(p) for p in sel))} subjects -> {len(sel)} slices")
        if save_test_ids:
            np.save("test_ids.npy", sel)
        return sel

    # ---- legacy fallback (no subjects_file): original train[split::4] selection ----
    if volume_3d:
        subjects = [os.path.splitext(os.path.basename(p))[0] for p in imgs]
        return make_ids(subjects, slices_per_subject)
    out = imgs[:int(data_len)] if data_len > 0 else imgs[:]
    if mode == 'test':
        full_subjects = np.load('labels/split0/full_subjects.npy')
        train_subjects = np.load('labels/split0/train_subjects.npy')
        ids = [list(full_subjects).index(x) for x in train_subjects][split::4]
        ids = [i * 23 + x for i in ids for x in range(23)]
        out = [imgs[i] for i in ids]
        if data_len > 0:
            out = out[:int(data_len)]
        if save_test_ids:
            np.save("test_ids.npy", out)
    return out


class VolumeReader:
    """Reads `<subject>.tif`[s] from a root dir, caching the last volume per root."""

    def __init__(self):
        self._cache = {}  # root -> (subject, ndarray)

    def read_id(self, root, id, volume_3d):
        if not volume_3d:
            return tiff.imread(os.path.join(root, id))
        subject, s = split_id(id)
        ent = self._cache.get(root)
        if ent is None or ent[0] != subject:
            ent = (subject, tiff.imread(os.path.join(root, subject + ".tif")))
            self._cache[root] = ent
        return ent[1][s]
