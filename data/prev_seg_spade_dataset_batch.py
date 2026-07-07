"""
Slice-major variant of data.prev_seg_spade_datasetA for volume-batched inference.

The base class selects test subjects and lays their slices out subject-major:
    [subjA_s0, subjA_s1, ... subjA_s22, subjB_s0, ...]
With a DataLoader(batch_size=B) that yields consecutive slices of ONE subject per
batch -- which breaks the prev-slice autoregression and can't be parallelised.

This class re-orders the same selection slice-major and groups by subject:
    [s0: subjA..subjN, s1: subjA..subjN, ... s22: subjA..subjN]
so DataLoader(batch_size=n_subjects, shuffle=False) yields one batch per slice
index, every lane a different subject in a fixed order. Lane k stays subject k
across slices, so Network.prev_image_dict[s] becomes a per-lane [B,1,H,W] tensor
and slice t's guidance reads subject k's own slice t-1 output.

Requirements: every subject has the same number of slices (slices_per_subject).
"""
from data.prev_seg_spade_datasetA import PainDataset as _BasePainDataset


class PainDataset(_BasePainDataset):
    def __init__(self, *args, n_subjects=None, slices_per_subject=23, **kwargs):
        # keep the base's full per-subject blocks; we pick/order subjects ourselves.
        # forward slices_per_subject so the base builds exactly S slices/subject (id list
        # stays consistent with the S used for slice-major grouping below); default 23 is a no-op.
        kwargs.setdefault('data_len', -1)
        super().__init__(*args, slices_per_subject=slices_per_subject, **kwargs)

        S = int(slices_per_subject)
        imgs = self.imgs
        assert len(imgs) % S == 0, \
            'got {} imgs, not divisible by slices_per_subject={}'.format(len(imgs), S)
        nsub = len(imgs) // S
        if n_subjects is not None:
            nsub = min(nsub, int(n_subjects))

        # slice-major, subject-grouped: index = slice * nsub + subject
        order = [subj * S + s for s in range(S) for subj in range(nsub)]
        self.imgs = [imgs[i] for i in order]

        self.n_subjects = nsub
        self.slices_per_subject = S
        print('[batch dataset] {} subjects x {} slices, slice-major order '
              '(set dataloader batch_size={})'.format(nsub, S, nsub))
