import torch
from data.util.data_utils import imagesc
import tifffile as tiff
import numpy as np
import glob

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def random_crf_refine(segmentation, image, n_iterations=5, sigma_xy=3, sigma_rgb=0.1, w1=10, w2=1):
    """
    Refine segmentation using Random CRF.

    Parameters:
    -----------
    segmentation : np.ndarray
        Initial segmentation mask (H, W)
    image : np.ndarray
        Original image (H, W, 3) in RGB format
    n_iterations : int
        Number of iterations for refinement
    sigma_xy : float
        Spatial sigma for position-based potentials
    sigma_rgb : float
        Color sigma for appearance-based potentials
    w1 : float
        Weight for appearance-based potentials
    w2 : float
        Weight for position-based potentials

    Returns:
    --------
    np.ndarray
        Refined segmentation mask
    """

    height, width = segmentation.shape
    n_pixels = height * width

    # Normalize image to [0, 1]
    image_norm = image.astype(float) / 255.0

    # Create position features
    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
    xy_features = np.stack([x / width, y / height], axis=-1)

    # Initialize refined segmentation
    refined = segmentation.copy()

    for _ in range(n_iterations):
        # Calculate appearance-based potentials
        appearance_potential = np.zeros((height, width))
        for i in range(3):  # RGB channels
            color_diff = gaussian_filter(
                (image_norm[:, :, i] - np.roll(image_norm[:, :, i], 1, axis=1)) ** 2,
                sigma_rgb
            )
            appearance_potential += color_diff

            color_diff = gaussian_filter(
                (image_norm[:, :, i] - np.roll(image_norm[:, :, i], 1, axis=0)) ** 2,
                sigma_rgb
            )
            appearance_potential += color_diff

        # Calculate position-based potentials
        position_potential = gaussian_filter(
            (xy_features - (np.roll(xy_features, 1, axis=1)) ** 2).sum(-1) +
        (xy_features - (np.roll(xy_features, 1, axis=0)) ** 2).sum(-1),
        sigma_xy
        )

        # Combine potentials
        total_potential = w1 * appearance_potential + w2 * position_potential

        # Create graph edges
        row_indices = []
        col_indices = []
        edge_weights = []

        # Horizontal edges
        for y in range(height):
            for x in range(width - 1):
                idx1 = y * width + x
                idx2 = y * width + (x + 1)
                weight = total_potential[y, x]

                row_indices.extend([idx1, idx2])
                col_indices.extend([idx2, idx1])
                edge_weights.extend([weight, weight])

        # Vertical edges
        for y in range(height - 1):
            for x in range(width):
                idx1 = y * width + x
                idx2 = (y + 1) * width + x
                weight = total_potential[y, x]

                row_indices.extend([idx1, idx2])
                col_indices.extend([idx2, idx1])
                edge_weights.extend([weight, weight])

        # Create sparse adjacency matrix
        adjacency = csr_matrix(
            (edge_weights, (row_indices, col_indices)),
            shape=(n_pixels, n_pixels)
        )

        # Find connected components
        n_components, labels = connected_components(
            adjacency,
            directed=False,
            return_labels=True
        )

        # Update segmentation based on majority voting in each component
        labels = labels.reshape(height, width)
        for label in range(n_components):
            mask = labels == label
            if mask.sum() > 0:
                votes = refined[mask]
                refined[mask] = np.bincount(votes).argmax()

    return refined


def get_bone_coronal():
    for i in range(1):  # (len(xlist)):
        xname = xlist[i]
        x = tiff.imread(xname)

        x = x / x.max()
        x = torch.from_numpy(x).unsqueeze(0).unsqueeze(0).float()

        # (1, 1, Z, X, Y)
        # pad = torch.zeros(1, 1, 4, 384, 384)
        # x = torch.cat([pad, x, pad], 2)

        segz = []
        for zi in range(x.shape[2]):
            segz.append(net(x[:, :, zi, :, :].cuda()).detach().cpu())
        segz = torch.stack(segz, 2)

        if 0:
            segy = []
            for yi in range(x.shape[4]):
                xin = x[:, :, :, :, yi]
                xin = xin.permute(0, 1, 3, 2)
                out = net(xin.cuda()).detach().cpu()
                out = out.permute(0, 1, 3, 2)
                segy.append(out)
            segy = torch.stack(segy, 4)

            segx = []
            for xi in range(x.shape[3]):
                xin = x[:, :, :, xi, :]
                xin = xin.permute(0, 1, 3, 2)
                out = net(xin.cuda()).detach().cpu()
                out = out.permute(0, 1, 3, 2)
                segx.append(out)
            segx = torch.stack(segx, 3)

            xx = torch.argmax(segx, 1).squeeze().numpy().astype(np.uint8)
            yy = torch.argmax(segy, 1).squeeze().numpy().astype(np.uint8)
            zz = torch.argmax(segz, 1).squeeze().numpy().astype(np.uint8)

            segx = torch.nn.Softmax(dim=1)(segx)
            segy = torch.nn.Softmax(dim=1)(segy)
            segz = torch.nn.Softmax(dim=1)(segz)

            seg = (segx + 1 * segy + segz) / 3

        seg = segz
        seg[:, 1, :, :, :] = seg[:, 1, :, :, :] + seg[:, 2, :, :, :]
        tiff.imwrite(xname.replace('/xy/', '/seg/'),
                     torch.argmax(segz, 1).squeeze().permute(2, 1, 0).numpy().astype(np.uint8) * 255)

        import numpy as np
        import pydensecrf.densecrf as dcrf

        d = dcrf.DenseCRF2D(640, 480, 5)  # width, height, nlabels

        if 0:
            ss = ((torch.argmax(segz, 1).squeeze().permute(2, 1, 0).numpy() > 0) / 1).astype(np.uint8) * 255
            ii = x.squeeze().permute(2, 1, 0).numpy()
            ii = np.stack([ii, ii, ii], 3)
            #
            rr = random_crf_refine(
                ss[200, :, :],
                ii[200, :, :, :],
                n_iterations=5,
                sigma_xy=3,
                sigma_rgb=0.1,
                w1=10,
                w2=1
            )



##
import tifffile as tiff
import glob
import torch
import numpy as np
#from utils.data_utils import imagesc
net = torch.load('/media/ExtHDD01/logs/painlog/Trained_10/dual_atten_0706.pth')
#net = torch.load('/media/ExtHDD01/logs/painlog/Trained_10/80.pth')


root = '/media/ghc/Ghc_data3/diffusion_classification/'
xlist = sorted(glob.glob(root + 'addpm/*.tif'))

for i in range(10):
    x = tiff.imread(xlist[i])
    x = (x - x.min()) / (x.max() - x.min())
    x = (2 * x - 1).astype(np.float32)
    x = torch.from_numpy(x).unsqueeze(1).float()

    seg = net(x.cuda()).detach().cpu()
    seg = torch.argmax(seg, 1).squeeze().numpy().astype(np.uint8)
    tiff.imwrite(xlist[i].replace('/addpm/', '/addpmseg/'), seg * 255)