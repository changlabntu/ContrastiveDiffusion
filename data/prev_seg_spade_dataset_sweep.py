"""
Center-seeded sweep ordering for volume-batched autoregressive inference.

The winner (data.prev_seg_spade_dataset_cached) lays slices out slice-major and
ascending -- [s0, s1, ... s22] -- so Network.restoration walks first->last, each
slice conditioned on the *generated* slice above it.

This subclass keeps the exact same per-slice loading and slice-major, subject-
grouped batching, but re-permutes the SLICE sequence to grow outward from a center
slice `c`, in one of three modes:

    "right" : center -> end     [ c, c+1, c+2, ... S-1 ]        (slices c..S-1 only)
    "left"  : center -> zero    [ c, c-1, c-2, ... 0   ]        (slices 0..c only)
    "both"  : center -> both    [ c, c+1..S-1, c-1..0  ]        (all slices)

Every sweep starts at the seed `c` and moves one step at a time, so when slice s
runs, the neighbor *toward the center* (s-1 above the center, s+1 below it) has
already been generated and sits in Network.prev_image_dict. The paired network
(models.local_prev_seg_guided_network_sweep) guides on whichever neighbor is ready,
so ALL traversal/topology logic lives here -- the network stays order-agnostic.

Note: "left" and "right" generate only their half of the volume (the seed slice is
shared); "both" covers everything. `center` defaults to the middle slice
(slices_per_subject // 2). Requires a uniform slices_per_subject (inherited from the
slice-major batch layout).
"""
from data.prev_seg_spade_dataset_cached import PainDataset as _CachedPainDataset

SWEEP_MODES = ("left", "right", "both")


def sweep_order(S, mode, c):
    """Slice indices in visiting order for a center-seeded sweep."""
    assert 0 <= c < S, "center {} out of range [0, {})".format(c, S)
    assert mode in SWEEP_MODES, "sweep must be one of {}, got {}".format(SWEEP_MODES, mode)
    up = list(range(c + 1, S))         # center -> end
    down = list(range(c - 1, -1, -1))  # center -> zero
    if mode == "right":
        return [c] + up
    if mode == "left":
        return [c] + down
    return [c] + up + down             # "both"


class PainDataset(_CachedPainDataset):
    def __init__(self, *args, center=None, sweep="both", **kwargs):
        super().__init__(*args, **kwargs)  # builds slice-major, ascending self.imgs

        S = self.slices_per_subject
        nsub = self.n_subjects
        c = int(center) if center is not None else S // 2

        # self.imgs is slice-major, subject-grouped: group g == slice g == imgs[g*nsub:(g+1)*nsub]
        groups = [self.imgs[s * nsub:(s + 1) * nsub] for s in range(S)]
        seq = sweep_order(S, sweep, c)
        self.imgs = [img for s in seq for img in groups[s]]

        self.center = c
        self.sweep = sweep
        print('[sweep dataset] mode={}, center slice={}, visiting order={}'.format(sweep, c, seq))
