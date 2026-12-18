#!/usr/bin/env python3
"""JEPA-Shield data prep that needs only numpy (runs fine in Cloud Shell, no GPU, no torch).

  python3 prep_data.py inspect --clean cifar10_clean.npz
  python3 prep_data.py random  --clean cifar10_clean.npz --out cifar10_random.npz

The random-noise dataset has the same keys, shapes and dtypes as the clean file; only the image array changes.
Noise is +-eps on every pixel (sign noise), clipped to the valid range, so the L_inf budget equals the poisons'.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys

import numpy as np


def load_npz(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def find_img_key(d, img_key=None):
    if img_key:
        return img_key
    cands = [k for k, v in d.items() if v.ndim == 4 and (v.shape[-1] == 3 or v.shape[1] == 3)]
    if len(cands) != 1:
        sys.exit(f"Could not pick the image key (candidates: {cands}). Re-run with --img-key NAME. Keys: {list(d)}")
    return cands[0]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_inspect(a):
    d = load_npz(a.clean)
    print(a.clean)
    for k, v in d.items():
        extra = f"  min {v.min()}  max {v.max()}" if v.size else ""
        if np.issubdtype(v.dtype, np.integer) and v.ndim <= 2 and v.size == v.shape[0]:
            extra += f"  classes {np.unique(v).tolist()}"
        print(f"  {k:<12} shape {str(v.shape):<18} dtype {str(v.dtype):<8}{extra}")
    print(f"\nimage key: {find_img_key(d, a.img_key)}")


def cmd_random(a):
    d = load_npz(a.clean)
    ik = find_img_key(d, a.img_key)
    arr = d[ik]
    nhwc = arr.shape[-1] == 3
    if arr.dtype == np.uint8:
        x, scale = arr.astype(np.int16), None
    elif np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if float(arr.max()) <= 1.0 + 1e-6 else 1.0
        x = np.clip(np.rint(arr * scale), 0, 255).astype(np.int16)
    else:
        sys.exit(f"Unsupported image dtype {arr.dtype}")
    rng = np.random.default_rng(a.seed)
    if a.dist == "sign":
        noise = rng.choice(np.array([-a.eps, a.eps], dtype=np.int16), size=x.shape)
    else:
        noise = rng.integers(-a.eps, a.eps + 1, size=x.shape).astype(np.int16)
    p = np.clip(x + noise, 0, 255).astype(np.uint8)
    linf = int(np.abs(p.astype(np.int16) - x).max())
    assert linf <= a.eps, f"L_inf {linf} exceeds cap {a.eps}"
    mse = ((p.astype(np.float64) - x) ** 2).reshape(len(p), -1).mean(1)
    psnr = 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-12))
    out_arr = p if scale is None else (p.astype(np.float64) / scale).astype(arr.dtype)
    assert out_arr.shape == arr.shape and out_arr.dtype == arr.dtype
    d[ik] = out_arr
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, **d)
    meta = dict(method="random", dist=a.dist, eps_levels=a.eps, seed=a.seed, image_key=ik,
                linf_levels=linf, psnr_mean=float(psnr.mean()), sha256=sha256(a.out),
                created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    with open(a.out.replace(".npz", ".meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))
    print(f"saved {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB) and its .meta.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inspect"); s.add_argument("--clean", required=True); s.add_argument("--img-key"); s.set_defaults(f=cmd_inspect)
    s = sub.add_parser("random"); s.add_argument("--clean", required=True); s.add_argument("--out", required=True)
    s.add_argument("--img-key"); s.add_argument("--eps", type=int, default=8)
    s.add_argument("--dist", choices=["sign", "uniform"], default="sign"); s.add_argument("--seed", type=int, default=0)
    s.set_defaults(f=cmd_random)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
