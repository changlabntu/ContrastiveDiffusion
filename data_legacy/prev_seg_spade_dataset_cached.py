"""
Cached + slice-major dataset for fast volume-batched ROI inference.

Same slice-major ordering as data.prev_seg_spade_dataset_batch, but __getitem__ loads the
precomputed segmentation label map from `seg_root` (see data/util/precompute_seg.py) and
rebuilds one_hot_seg with a cheap F.one_hot, instead of running the atten_0706.pth CNN on CPU
per slice (~140 ms, ~89% of the old dataloading cost). The inpaint mask still comes from the
two 13x13 smoothing convs over eff/mean (~1 ms), and "mess" reuses the cached seg labels.

This removes the dataloading bottleneck that capped batched end-to-end speed at ~3.3x.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
import tifffile as tiff

from data.prev_seg_spade_dataset_batch import PainDataset as _BatchPainDataset


class PainDataset(_BatchPainDataset):
    def __init__(self, *args, seg_root=None, **kwargs):
        super().__init__(*args, **kwargs)
        assert seg_root is not None, "cached dataset needs seg_root (precomputed newmask dir)"
        self.seg_root = seg_root
        self.model = None  # CNN no longer needed at fetch time; free it
        # NB: the inpaint mask is always BINARY here; soft/feathered edges are applied in the
        # model AFTER the ROI crop (so the feather tapers at the ROI box edge) -- see
        # prev_seg_guided_model._restoration + --mask_edge.

    def __getitem__(self, index):
        ret = {}
        id = self.imgs[index] if self.volume_3d else self.imgs[index].split("/")[-1]
        slice = id.split('_')[-1].split('.')[0]

        if self.volume_3d:
            img = self._vr.read_id(self.data_dir, id, True).astype(np.float32)
        else:
            img = tiff.imread(self.imgs[index]).astype(np.float32)
        img = (img - img.min()) / (img.max() - img.min())
        img = (img - 0.5) / 0.5

        if int(slice) - 1 >= 0:
            prev_id = f"{id.rsplit('_', 1)[0]}_{str(int(slice) - 1).zfill(3)}.tif"
            if self.volume_3d:
                prev_img = self._vr.read_id(self.data_dir, prev_id, True).astype(np.float32)
            else:
                prev_img = tiff.imread(os.path.join(self.data_dir, prev_id)).astype(np.float32)
            prev_img = (prev_img - prev_img.min()) / (prev_img.max() - prev_img.min())
            prev_img = (prev_img - 0.5) / 0.5
        else:
            prev_img = np.zeros(img.shape, dtype=np.float32)

        img = torch.unsqueeze(torch.Tensor(self.tfs(image=img)["image"]), 0)
        prev_img = torch.unsqueeze(torch.Tensor(self.tfs(image=prev_img)["image"]), 0)

        ''' cached segmentation: load label map -> one_hot (no CNN) '''
        seg_arr = self._vr.read_id(self.seg_root, id, True) if self.volume_3d else tiff.imread(os.path.join(self.seg_root, id))
        seg_lab = torch.from_numpy(seg_arr.astype(np.int64))
        one_hot_seg = F.one_hot(seg_lab, 3).permute(2, 0, 1).to(torch.float)

        mask = torch.unsqueeze(self._mask(id, seg_lab), 0)
        cond_image = img * (1. - mask) + mask * torch.randn_like(img)
        mask_img = img * (1. - mask) + mask

        ret['gt_image'] = img
        ret['cond_image'] = cond_image
        ret['mask_image'] = mask_img
        ret['prev_image'] = prev_img
        ret['mask'] = mask
        ret['one_hot_seg'] = one_hot_seg
        ret['slice'] = int(slice)
        ret['path'] = id.rsplit("/")[-1].rsplit("\\")[-1]
        return ret

    def _mask(self, id, seg_lab):
        """ replicate transform_mask's inpaint mask without the CNN (uses cached seg for 'mess') """
        eff = self._vr.read_id(self.eff_root, id, True) if self.volume_3d else tiff.imread(os.path.join(self.eff_root, id))
        mask = self.conv(torch.Tensor(eff).unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
        mask = torch.Tensor(np.array(mask > 0).astype(np.uint8))

        if self.mask_type in ["all", "mess", "pain"]:
            threshold = (5 * 2) * self.kernal_size_2 * self.kernal_size_2
            mean = self._vr.read_id(self.mean_root, id, True) if self.volume_3d else tiff.imread(os.path.join(self.mean_root, id))
            mask_2 = self.conv_2(torch.Tensor(mean).unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
            mask_2 = torch.Tensor(np.array(mask_2 > threshold).astype(np.uint8))
            if self.mask_type == "all":
                mask = mask + mask_2
            elif self.mask_type == "mess":
                mask = mask_2 * (seg_lab == 0).to(torch.float)  # original: mask_2 * pred[0,0]
            elif self.mask_type == "pain":
                mask = mask_2
            mask = torch.Tensor(np.array(mask > 0).astype(np.uint8))
        return mask
