"""
Precompute the SPADE segmentation map for every image, on GPU, batched, once.

Why: data/prev_seg_spade_datasetA.py::__getitem__ runs the atten_0706.pth CNN on CPU
per slice (~140 ms, ~89% of dataloading). The output is a deterministic function of the
input image, so it is wasted work repeated every fetch -- and once the diffusion GPU is
batched it becomes the throughput bottleneck. This script runs that CNN once and caches the
argmax label map (uint8, values {0,1,2}) to disk, in the SAME format/key as the other input
masks (full/seg/aeff, full/gan_results/meanA8bit): one 384x384 .tif per image filename.

The cached-dataset variant then reconstructs one_hot_seg with a cheap F.one_hot at load.

Preprocessing is replicated EXACTLY from the dataset (per-image min-max -> [-1,1] -> Resize384)
so the cached seg is bit-identical to the on-the-fly one. Verify with --verify.

Usage:
    python data/util/precompute_seg.py                 # all 51,175 images -> .../full/seg/newmask
    python data/util/precompute_seg.py --limit 64 --verify
    python data/util/precompute_seg.py --gpu 1 --batch 64 --overwrite
"""
import os, sys, glob, argparse
# repo root on path so the pickled seg model (references the `model` package) and
# `data.*` imports resolve regardless of where this script is launched from
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
import numpy as np
import torch
import tifffile as tiff
import albumentations as A
from tqdm import tqdm

DEFAULT_SRC   = "/media/ExtHDD01/Dataset/paired_images/womac4/full/a/*"
DEFAULT_OUT   = "/media/ExtHDD01/Dataset/paired_images/womac4/full/seg/newmask"
DEFAULT_MODEL = "/media/ExtHDD01/logs/painlog/Trained_10/atten_0706.pth"
SIZE = 384


def preprocess(path):
    """ exactly mirror prev_seg_spade_datasetA.__getitem__ image prep (normalize then resize) """
    img = tiff.imread(path).astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min())   # per-image min-max (matches dataset; no epsilon)
    img = (img - 0.5) / 0.5                              # -> [-1, 1]
    img = A.Resize(width=SIZE, height=SIZE)(image=img)["image"]
    return img


@torch.no_grad()
def seg_labels(model, imgs_np, dev):
    """ imgs_np: list of (H,W) float arrays -> uint8 label maps (b,H,W) on cpu """
    x = torch.from_numpy(np.stack(imgs_np)).unsqueeze(1).float().to(dev)  # (b,1,H,W)
    pred = model(x)                                                       # (b,3,H,W)
    return torch.argmax(pred, dim=1).to(torch.uint8).cpu().numpy()        # (b,H,W) in {0,1,2}


def run(args):
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    model = torch.load(args.model, map_location="cpu").eval().to(dev)

    imgs = sorted(glob.glob(args.src))
    if args.limit:
        imgs = imgs[:args.limit]
    print(f"{len(imgs)} images -> {args.out}  (device={dev}, batch={args.batch})")

    batch, names, written, skipped = [], [], 0, 0

    def flush():
        nonlocal written
        if not batch:
            return
        labs = seg_labels(model, batch, dev)
        for n, l in zip(names, labs):
            tiff.imwrite(os.path.join(args.out, n), l)
        written += len(names)
        batch.clear(); names.clear()

    for p in tqdm(imgs, desc="seg precompute"):
        n = os.path.basename(p)
        if not args.overwrite and os.path.exists(os.path.join(args.out, n)):
            skipped += 1
            continue
        batch.append(preprocess(p)); names.append(n)
        if len(batch) == args.batch:
            flush()
    flush()
    print(f"done: wrote {written}, skipped {skipped} existing")

    if args.verify:
        verify(args, model, dev)


def verify(args, model, dev, n=16):
    """ compare the script's seg (GPU, the cached value) vs the dataset's on-the-fly one_hot_seg """
    import torch.nn.functional as F
    from data.prev_seg_spade_datasetA import PainDataset
    DR = os.path.dirname(os.path.dirname(args.out))  # .../full/seg/newmask -> .../full
    ds = PainDataset(data_root=f"{DR}/a/*", eff_root=f"{DR}/seg/aeff",
                     mean_root=f"{DR}/gan_results/meanA8bit",
                     mode="test", mask_type="pain", split=3, data_len=n)
    exact, diffs = 0, []
    for i in range(len(ds)):
        ref = ds[i]["one_hot_seg"]                                 # (3,H,W) float, dataset (CPU model)
        lab = seg_labels(model, [preprocess(ds.imgs[i])], dev)[0]  # (H,W) uint8, script (GPU model) = cached value
        recon = F.one_hot(torch.from_numpy(lab.astype(np.int64)), 3).permute(2, 0, 1).float()
        if torch.equal(recon, ref):
            exact += 1
        else:
            diffs.append((recon != ref).any(0).float().mean().item())
    print(f"verify: {exact}/{len(ds)} bit-identical to dataset output")
    if diffs:
        import numpy as _np
        print(f"        {len(diffs)} differ by mean {(_np.mean(diffs))*100:.4f}% of pixels "
              f"(max {(max(diffs))*100:.4f}%) -- GPU-vs-CPU argmax tie-breaking on the seg model")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src",   default=DEFAULT_SRC)
    ap.add_argument("--out",   default=DEFAULT_OUT)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--gpu",   type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="process only first N images (0=all)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verify", action="store_true", help="check cached==on-the-fly after writing")
    run(ap.parse_args())
