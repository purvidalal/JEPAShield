"""Cleanup test: make 'cleaned-up' copies of a training set, as a scraper might.

For each input .npz (keys x [N,32,32,3] uint8, y [N]) this writes one new .npz per cleanup:
  jpeg   JPEG re-encode at quality 10            (plan: JPEG q = 10)
  blur   Gaussian blur, 3x3 kernel, sigma = 1.0
  resize downscale 32 -> 16 then back to 32 (bilinear)
Output names: <input>_jpeg10.npz, <input>_blur.npz, <input>_resize16.npz  (same x / y keys, labels unchanged).

How the test works (plan section 6)
  1. Run this on every poisoned set AND on cifar10_clean.npz (the "clean+cleanup" control).
  2. Train one encoder (seed 0) per method on each cleaned set, exactly as the normal runs,
     saving to runs/<method>/<setname>_s0/ (e.g. runs/simclr/simclr_poison_jpeg10_s0/).
  3. reeval.py scores them; aggregate.py reports
        recovered = acc(poison + cleanup) - acc(poison)             (how much accuracy the cleanup gives back)
        gap       = acc(clean + cleanup) - acc(poison + cleanup)    (protection still left after cleanup)

Usage
  python cleanup.py datasets/cifar10_clean.npz datasets/cifar10_simclr_poison.npz ...
"""
import io
import json
import os
import sys

import numpy as np
from PIL import Image, ImageFilter


def jpeg(img, q=10):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=q)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def blur(img):
    # explicit 3x3 Gaussian kernel (sigma = 1) so the result does not depend on PIL's blur approximation
    k = np.exp(-np.array([1, 0, 1]) ** 2 / 2.0)
    k = np.outer(k, k)
    k = (k / k.sum()).flatten().tolist()
    return np.asarray(Image.fromarray(img).filter(ImageFilter.Kernel((3, 3), k, scale=1)))


def resize(img, small=16):
    return np.asarray(Image.fromarray(img).resize((small, small), Image.BILINEAR).resize((32, 32), Image.BILINEAR))


CLEANUPS = {"jpeg10": jpeg, "blur": blur, "resize16": resize}


def main(paths):
    for p in paths:
        d = np.load(p)
        x, y = d["x"], d["y"]
        for name, fn in CLEANUPS.items():
            out = p.replace(".npz", f"_{name}.npz")
            xc = np.stack([fn(im) for im in x]).astype(np.uint8)
            np.savez(out, x=xc, y=y)
            meta = {"source": os.path.basename(p), "cleanup": name,
                    "mean_abs_change_levels": float(np.abs(xc.astype(np.int16) - x.astype(np.int16)).mean())}
            json.dump(meta, open(out.replace(".npz", ".meta.json"), "w"), indent=2)
            print(out, meta, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
