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


def make_ids(subjects, slices_per_subject):
    """Subject-major flat list of per-slice ids, mirroring the 2D glob order."""
    return [f"{sub}_{s:03d}.tif" for sub in subjects for s in range(slices_per_subject)]


def subjects_from_glob(data_root):
    """Subject ids (stems) of the subject-level volumes matched by a glob/dir."""
    paths = sorted(glob.glob(data_root))
    return [os.path.splitext(os.path.basename(p))[0] for p in paths]


def volume_slice_count(data_root, subject):
    """Number of slices in a subject volume (z dim of the 3D tif)."""
    d = data_root.rstrip("/*")
    return tiff.imread(os.path.join(d, subject + ".tif")).shape[0]


def build_test_imgs(data_root, mode, data_len, split, volume_3d, slices_per_subject,
                    save_test_ids=False):
    """Build a dataset's self.imgs (2D per-slice paths, or 3D synthetic per-slice ids).

    Centralizes the test-mode subject selection shared by all loaders:
      - volume_3d: glob subject volumes -> select via EXP_SUBJECTS -> expand to ids;
      - 2D: legacy train[split::4] selection, overridden by EXP_SUBJECTS when set.
    """
    import numpy as np
    imgs = sorted(glob.glob(data_root))
    assert len(imgs) > 0, f"len of data_root({data_root}) = 0, correct data_root in config file."
    if volume_3d:
        from experiments.common.subject_select import select_subjects_or_all
        subjects = [os.path.splitext(os.path.basename(p))[0] for p in imgs]
        if mode == 'test':
            subjects = select_subjects_or_all(subjects)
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
        from experiments.common.subject_select import select_test_or_none
        _sel = select_test_or_none(imgs)  # active only when EXP_SUBJECTS is set
        if _sel is not None:
            out = _sel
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
