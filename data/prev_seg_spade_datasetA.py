import torch.utils.data as data
import albumentations as A
from torchvision import transforms
from PIL import Image
import cv2
import os
import glob
import torch
import numpy as np
import tifffile as tiff
import random
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# from model.unet import Unet

# from .util.mask import (bbox2mask, brush_stroke_mask, get_irregular_mask, random_bbox, random_cropping_bbox)

IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
]


def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


def make_dataset(dir):
    if os.path.isfile(dir):
        images = [i for i in np.genfromtxt(dir, dtype=np.str, encoding='utf-8')]
    else:
        images = []
        assert os.path.isdir(dir), '%s is not a valid directory' % dir
        for root, _, fnames in sorted(os.walk(dir)):
            for fname in sorted(fnames):
                if is_image_file(fname):
                    path = os.path.join(root, fname)
                    images.append(path)

    return images



def to_8bit(img):
    img = np.array(img)
    img = (((img - img.min()) / (img.max() - img.min())) * 255).astype(np.uint8)
    return img


class PainDataset(data.Dataset):
    def __init__(self, data_root, eff_root, mean_root, data_len=-1, image_size=[384, 384], mode='train', mask_type="all",
                 split=None, volume_3d=False, slices_per_subject=23, subjects_file=None, subj_range=None,
                 slice_start=0):
        from data.volume3d import VolumeReader, build_test_imgs
        self.eff_root = eff_root
        self.mean_root = mean_root
        self.mask_type = mask_type
        self.split = split
        self.volume_3d = volume_3d
        self.slices_per_subject = slices_per_subject
        self.data_dir = data_root.rstrip('/*')
        self._vr = VolumeReader()

        assert mask_type in ["all", "eff", "mess", "pain"], f"mask_type should be in [all, eff, mess] but got {mask_type}."
        assert len(glob.glob(os.path.join(eff_root, "*"))) >0, f"len of eff_root = 0, correct eff_root in config file."
        assert len(glob.glob(os.path.join(mean_root, "*"))) >0, f"len of mean_root = 0, correct mean_root in config file."

        self.imgs = build_test_imgs(data_root, mode, data_len, split, volume_3d, slices_per_subject,
                                    subjects_file=subjects_file, subj_range=subj_range, slice_start=slice_start)
        self.tfs = A.Compose([
            A.Resize(width=image_size[0], height=image_size[1]),
            # A.ToTensor()
        ])

        self.image_size = image_size

        from experiments.paths import ATTEN_MODEL
        # Optional seg/atten CNN. The cached winner loads seg from test/newmask and frees this
        # model, so tolerate a missing checkpoint / legacy `model/` pickle. (The live-CNN SPADE
        # path -- transform_mask producing one_hot_seg -- still requires it.)
        try:
            self.model = torch.load(ATTEN_MODEL, map_location='cpu').eval()
        except Exception as e:
            print(f"[prev_seg_spade_datasetA] atten CNN not loaded ({type(e).__name__}); live-CNN "
                  f"seg disabled (ok for the cached-newmask winner): {e}")
            self.model = None
        self.kernal_size = 13
        self.conv = nn.Conv2d(1,1,self.kernal_size,1,self.kernal_size//2)
        self.conv.weight = nn.Parameter(torch.ones(1, 1, self.kernal_size, self.kernal_size))
        self.conv.bias = nn.Parameter(torch.Tensor([0]))

        self.kernal_size_2 = 13
        self.conv_2 = nn.Conv2d(1,1,self.kernal_size_2,1,self.kernal_size_2//2)
        self.conv_2.weight = nn.Parameter(torch.ones(1, 1, self.kernal_size_2, self.kernal_size_2))
        self.conv_2.bias = nn.Parameter(torch.Tensor([0]))

    def __getitem__(self, index):
        ret = {}
        id = self.imgs[index] if self.volume_3d else self.imgs[index].split("/")[-1]
        slice = id.split('_')[-1].split('.')[0]

        if self.volume_3d:
            img = self._vr.read_id(self.data_dir, id, True)
            eff_arr = self._vr.read_id(self.eff_root, id, True)
            mean_arr = self._vr.read_id(self.mean_root, id, True)
        else:
            path = self.imgs[index]
            img = tiff.imread(path)
            eff_arr = tiff.imread(os.path.join(self.eff_root, id))
            mean_arr = tiff.imread(os.path.join(self.mean_root, id))

        img = (img - img.min()) / (img.max() - img.min())
        img = (img - 0.5) / 0.5

        if int(slice) - 1 >= 0:
            prev_id = f"{id.rsplit('_', 1)[0]}_{str(int(slice) - 1).zfill(3)}.tif"
            if self.volume_3d:
                prev_img = self._vr.read_id(self.data_dir, prev_id, True)
            else:
                prev_img = tiff.imread(os.path.join(self.data_dir, prev_id))
            prev_img = (prev_img - prev_img.min()) / (prev_img.max() - prev_img.min())
            prev_img = (prev_img - 0.5) / 0.5
        else:
            prev_img = np.zeros(img.shape)
            # prev_img = img

        transformed = self.tfs(image=img)
        transformed_prev = self.tfs(image=prev_img)
        img = torch.unsqueeze(torch.Tensor(transformed["image"]), 0)
        prev_img = torch.unsqueeze(torch.Tensor(transformed_prev["image"]), 0)
        mask, one_hot_pred = self.transform_mask(eff_arr, mean_arr, img=img)
        mask = torch.unsqueeze(mask, 0)
        cond_image = img * (1. - mask) + mask * torch.randn_like(img)
        mask_img = img * (1. - mask) + mask
        # print(cond_image.shape)
        ret['gt_image'] = img
        ret['cond_image'] = cond_image
        ret['mask_image'] = mask_img
        ret['prev_image'] = prev_img
        ret['mask'] = mask
        ret['one_hot_seg'] = one_hot_pred
        ret['slice'] = int(slice)
        ret['path'] = id.rsplit("/")[-1].rsplit("\\")[-1]
        return ret

    def __len__(self):
        return len(self.imgs)

    def transform_mask(self, mask, mask_2=None, img=None):
        threshold = 0

        mask = self.conv(torch.Tensor(mask).unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)

        mask = np.array(mask > threshold).astype(np.uint8)
        mask = torch.Tensor(mask)
        one_hot_pred = None
        if img is not None and self.model is not None:
            img = torch.unsqueeze(img, 0)
            pred = self.model(img)
            pred = torch.argmax(pred, 1, True)
            one_hot_pred = F.one_hot(pred, 3)
            one_hot_pred = torch.permute(one_hot_pred, (0, 4, 2, 3, 1)).squeeze(0).squeeze(-1).to(torch.float)

        if self.mask_type in ["all", "mess", "pain"]:
            random_float = 5 * 2  # 0506 is 10!s

            threshold = random_float * self.kernal_size_2 * self.kernal_size_2
            mask_2 = self.conv_2(torch.Tensor(mask_2).unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
            mask_2 = np.array(mask_2 > threshold).astype(np.uint8)
            mask_2 = torch.Tensor(mask_2)
            if self.mask_type == "all":
                mask += mask_2
            if self.mask_type == "mess":
                mask = mask_2 * pred[0, 0, ::]
            if self.mask_type == "pain":
                mask = mask_2
            #     mask = mask_2 * pred[0,0,::]
                # mask = mask_2 - mask

            mask = np.array(mask > 0).astype(np.uint8)
            mask = torch.Tensor(mask)

            # tiff.imwrite('img.tif', to_8bit(img))
            # tiff.imwrite('pred.tif', to_8bit(pred))
            # tiff.imwrite('see.tif', to_8bit(masked_inside))
            # tiff.imwrite('seeee.tif', to_8bit(masked_outside))
        if img is not None:
            return mask, one_hot_pred
        else:
            return mask