#!/usr/bin/env python3
"""Data helpers and the random-noise baseline.
  python poison_baselines.py inspect --clean cifar10_clean.npz
  python poison_baselines.py random  --clean cifar10_clean.npz --out cifar10_random.npz
"""
import argparse
import contextlib
import datetime
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from poison_common import *  # noqa: F401,F403



def cmd_inspect(a):
    d = load_npz(a.clean)
    print(f"{a.clean}")
    for k, v in d.items():
        extra = ""
        if v.ndim >= 1 and v.size:
            extra = f"  min {v.min()}  max {v.max()}"
            if np.issubdtype(v.dtype, np.integer) and v.ndim <= 2 and v.size == v.shape[0]:
                extra += f"  classes {np.unique(v).tolist()}"
        print(f"  {k:<12} shape {str(v.shape):<18} dtype {str(v.dtype):<8}{extra}")
    ik, lk = find_keys(d, a.img_key, a.label_key)
    print(f"\nimage key: {ik}   label key: {lk}")


def cmd_random(a):
    d, ik, lk, x, y, recipe = get_images_labels(a.clean, a.img_key, a.label_key)
    rng = np.random.default_rng(a.seed)
    eps = a.eps
    if a.dist == "sign":
        noise = rng.choice([-eps, eps], size=x.shape)
    else:
        noise = rng.integers(-eps, eps + 1, size=x.shape)
    poison = np.clip(x.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    rep = quality_report(x, poison, eps)
    print(json.dumps(rep, indent=2))
    save_dataset(d, ik, recipe, poison, a.out,
                 dict(method="random", dist=a.dist, eps_levels=eps, seed=a.seed, image_key=ik, **rep))



def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s):
        s.add_argument("--img-key", default=None)
        s.add_argument("--label-key", default=None)
        s.add_argument("--device", default="auto")

    s = sub.add_parser("inspect"); s.add_argument("--clean", required=True); common(s); s.set_defaults(f=cmd_inspect)

    s = sub.add_parser("random"); common(s)
    s.add_argument("--clean", required=True); s.add_argument("--out", required=True)
    s.add_argument("--eps", type=int, default=8, help="L_inf cap in 8-bit levels (8 = 8/255)")
    s.add_argument("--dist", choices=["sign", "uniform"], default="sign")
    s.add_argument("--seed", type=int, default=0); s.set_defaults(f=cmd_random)

    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
