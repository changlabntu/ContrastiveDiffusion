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
from scipy import ndimage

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
    def __init__(self, data_root, data_len=-1, image_size=[384, 384], mode='train', mask_type="all",
                 split=None):

        imgs = sorted(glob.glob(data_root['imgs']))  # images data root
        self.data_root = data_root
        self.mask_type = mask_type
        self.split = split

        assert mask_type in ["all", "eff", "mess", "pain"], f"mask_type should be in [all, eff, mess] but got {mask_type}."
        assert len(imgs) >0, f"len of data_root({data_root['imgs']}) = 0, correct data_root in config file."
        assert len(glob.glob(os.path.join(data_root['eff'], "*"))) >0, f"len of eff_root = 0, correct eff_root in config file."
        assert len(glob.glob(os.path.join(data_root['mean'], "*"))) >0, f"len of mean_root = 0, correct mean_root in config file."

        if data_len > 0:
            self.imgs = imgs[:int(data_len)]
        else:
            self.imgs = imgs[:]

        if mode == 'test':
            full_subjects = np.load('labels/split0/full_subjects.npy')
            train_subjects = np.load('labels/split0/train_subjects.npy')
            #val_subjects = np.load('labels/split0/val_subjects.npy')

            ids = [list(full_subjects).index(x) for x in train_subjects]

            start_at = self.split + 0
            print('start at:   ' + str(start_at))
            print('splitting:  ' + str(self.split))

            #ids = [7]

            ids = ids[start_at::4]
            print(ids[:10])

            ids = [i * 23 + x for i in [y for y in ids] for x in range(23)]

            # splitting
            self.imgs = [imgs[i] for i in ids]
            #self.imgs = [imgs[i] for i in range(23)]
            # honor data_len in test mode too (e.g. 5 subjects * 23 slices = 115)
            if data_len > 0:
                self.imgs = self.imgs[:int(data_len)]
        self.tfs = A.Compose([
            A.Resize(width=image_size[0], height=image_size[1]),
            # A.ToTensor()
        ])

        self.image_size = image_size

        from experiments.paths import ATTEN_MODEL
        self.model = torch.load(ATTEN_MODEL, map_location='cpu').eval()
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
        path = self.imgs[index]
        id = path.split("/")[-1]
        slice = path.split('_')[-1].split('.')[0]

        print(slice)

        img = tiff.imread(path)
        img = (img - img.min()) / (img.max() - img.min())
        img = (img - 0.5) / 0.5

        if int(slice) - 1 >= 0:
            prev_img = tiff.imread(path.replace(f'_{slice}.', f'_{str(int(slice) - 1).zfill(3)}.'))
            prev_img = (prev_img - prev_img.min()) / (prev_img.max() - prev_img.min())
            prev_img = (prev_img - 0.5) / 0.5
        else:
            prev_img = -0.5 * np.ones(img.shape)
            # prev_img = img

        transformed = self.tfs(image=img)
        transformed_prev = self.tfs(image=prev_img)
        img = torch.unsqueeze(torch.Tensor(transformed["image"]), 0)
        prev_img = torch.unsqueeze(torch.Tensor(transformed_prev["image"]), 0)
        mask, one_hot_pred = self.transform_mask(tiff.imread(os.path.join(self.data_root['eff'], id)),
                                         tiff.imread(os.path.join(self.data_root['mean'], id)),
                                         img=img
                                        )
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
        ret['path'] = path.rsplit("/")[-1].rsplit("\\")[-1]
        return ret

    def __len__(self):
        return len(self.imgs)

    def transform_mask(self, mask, mask_2=None, img=None):
        threshold = 0

        mask = self.conv(torch.Tensor(mask).unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)

        mask = np.array(mask > threshold).astype(np.uint8)
        mask = torch.Tensor(mask)
        if img is not None:
            img = torch.unsqueeze(img, 0)
            pred = self.model(img)
            pred = torch.argmax(pred, 1, True)
            one_hot_pred = F.one_hot(pred, 3)
            one_hot_pred = torch.permute(one_hot_pred, (0, 4, 2, 3, 1)).squeeze(0).squeeze(-1).to(torch.float)

        if self.mask_type in ["all", "mess", "pain"]:
            random_float = 5 * 2  # 0506 is 10!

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

            # here is the final mask
            # ndimage.distance_transform_edt(a)

            #mask = np.array(mask > 0) * 0.5 #.astype(np.uint8)

            mask = np.array(mask > 0) / 1
            tiff.imwrite('temp.tif', mask)
            if 1:
                mask0 = ndimage.distance_transform_edt(mask)
                mask = mask0 * mask
                #mask = (mask - mask.min()) / (mask.max() - mask.min())
                mask = mask - mask.min()
                mask = mask ** 1
                #mask = mask / mask.max()

                mask = (mask - mask.min()) / (mask.max() - mask.min())
                mask[mask > 0.3] = 0.3
                mask = (mask - mask.min()) / (mask.max() - mask.min())

            mask = torch.Tensor(mask)

            # here is the place we add division to the mask
            #mask[:, -192:] = 0

            # tiff.imwrite('img.tif', to_8bit(img))
            # tiff.imwrite('pred.tif', to_8bit(pred))
            # tiff.imwrite('see.tif', to_8bit(masked_inside))
            # tiff.imwrite('seeee.tif', to_8bit(masked_outside))
        if img is not None:
            return mask, one_hot_pred
        else:
            return mask


def temp_bml_processing():
    import tifffile as tiff
    import numpy as np
    import glob
    from scipy import ndimage

    root0 = '/media/ghc/Ghc_data3/OAI_diffusion_final/ddpm_results/'
    root1 = '/media/ExtHDD01/Dataset/paired_images/womac4/full/gan_results//'

    x_list = sorted(glob.glob(root0 + '/avaldiff/*.tif'))

    for x in x_list[:30]:

        # gaussian blur

        ori = tiff.imread(x.replace('/avaldiff/', '/aval/'))
        not_effusion = (ori <= 600).astype(np.uint8)

        img = tiff.imread(x)

        seg = tiff.imread(x.replace('/avaldiff/', '/avalseg/'))
        seg = (seg == 1) + (seg == 3)
        seg = seg.astype(np.uint8)

        dd = []
        for z in range(seg.shape[0]):
            dd.append(ndimage.distance_transform_edt(seg[z, ::]))
        dd = np.stack(dd, axis=0)
        seg = (1 - (dd <= 5)).astype(np.uint8)

        img = ndimage.gaussian_filter(img, 1)

        img = img * seg * not_effusion

        tiff.imwrite(x.replace('/avaldiff/', '/out/'), img)