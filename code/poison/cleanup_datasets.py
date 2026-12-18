"""Make 'cleaned' copies of a CIFAR-10 .npz (what a scraper might do before training).
Same keys, shapes and dtype as the input, so the existing training commands work unchanged.

  python cleanup_datasets.py --data cifar10_poison_ijepa.npz --tag ijepa
  -> cifar10_poison_ijepa_jpeg10.npz, ..._blur.npz, ..._resize.npz   (and a .meta.json each)

Transforms (applied to the TRAINING images only):
  jpeg10 : JPEG re-encode at quality 10
  blur   : Gaussian blur, sigma 1.0 (radius 1 px kernel)
  resize : downsample 32 -> 16 (bilinear), upsample 16 -> 32 (bilinear)
"""
import argparse, io, json, os, hashlib
import numpy as np
from PIL import Image, ImageFilter

def to_u8_nhwc(a):
    nhwc = a.shape[-1] == 3
    x = a if nhwc else a.transpose(0, 2, 3, 1)
    if x.dtype == np.uint8:
        return np.ascontiguousarray(x), dict(nhwc=nhwc, dtype=a.dtype, scale=None)
    scale = 255.0 if float(x.max()) <= 1.0 + 1e-6 else 1.0
    return np.clip(np.rint(x * scale), 0, 255).astype(np.uint8), dict(nhwc=nhwc, dtype=a.dtype, scale=scale)

def from_u8_nhwc(u8, r):
    a = u8 if r["scale"] is None else (u8.astype(np.float64) / r["scale"]).astype(r["dtype"])
    return np.ascontiguousarray(a if r["nhwc"] else a.transpose(0, 3, 1, 2))

def jpeg10(im):
    b = io.BytesIO(); im.save(b, format="JPEG", quality=10); b.seek(0)
    return Image.open(b).convert("RGB")
def blur(im):   return im.filter(ImageFilter.GaussianBlur(radius=1.0))
def resize(im): return im.resize((im.width // 2, im.height // 2), Image.BILINEAR).resize((im.width, im.height), Image.BILINEAR)
OPS = {"jpeg10": jpeg10, "blur": blur, "resize": resize}

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--tag", required=True, help="e.g. ijepa, mae, simclr, clean (used in the output names)")
    p.add_argument("--img-key", default=None)
    p.add_argument("--ops", default="jpeg10,blur,resize")
    a = p.parse_args()
    z = np.load(a.data, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    cands = [k for k, v in d.items() if v.ndim == 4 and 3 in (v.shape[1], v.shape[-1])]
    ik = a.img_key or (cands[0] if len(cands) == 1 else None)
    if ik is None:
        raise SystemExit(f"pick --img-key from {list(d)}")
    u8, r = to_u8_nhwc(d[ik])
    for op in a.ops.split(","):
        out = np.stack([np.asarray(OPS[op](Image.fromarray(x))) for x in u8])
        nd = dict(d); nd[ik] = from_u8_nhwc(out, r)
        assert nd[ik].shape == d[ik].shape and nd[ik].dtype == d[ik].dtype
        path = f"cifar10_{'poison_' if a.tag != 'clean' else ''}{a.tag}_{op}.npz"
        np.savez(path, **nd)
        mad = float(np.abs(out.astype(np.int16) - u8.astype(np.int16)).mean())
        json.dump(dict(source=os.path.basename(a.data), op=op, mean_abs_change=mad, sha256=sha(path)), open(path.replace(".npz", ".meta.json"), "w"), indent=2)
        print(f"saved {path}  mean |change| {mad:.2f}/255")

if __name__ == "__main__":
    main()
