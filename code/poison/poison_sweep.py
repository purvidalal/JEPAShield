#!/usr/bin/env python3
"""Quick settings test for the SimCLR poison on a subset (block size x momentum). Dev tool, not part of the final pipeline.
  python poison_sweep.py --clean cifar10_clean.npz --test cifar10_test.npz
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
from poison_simclr import run_simclr, features, mean_loss



def cmd_sweep(a):
    """Quick settings test on a subset: for each block size, build a poison on the first --subset images, train a fresh
    victim SimCLR on it, probe on CLEAN data. Baselines: clean subset and random +-eps subset. Same victim recipe for all."""
    dev = get_device(a.device)
    _, _, _, x_all, y_all, _ = get_images_labels(a.clean, a.img_key, a.label_key)
    _, _, _, x_te, y_te, _ = get_images_labels(a.test, a.img_key, a.label_key)
    xs = x_all[:a.subset]
    ytr, yte = torch.from_numpy(y_all).to(dev), torch.from_numpy(y_te).to(dev)
    xtr_t, xte_t = torch.from_numpy(x_all), torch.from_numpy(x_te)
    eps = a.eps / 255
    quiet = lambda s: None
    results = []

    def victim(name, x_np, extra=None):
        t0 = time.time()
        xg = torch.from_numpy(np.ascontiguousarray(x_np)).to(dev)
        net = run_simclr(xg, a.victim_epochs, a.bs, a.lr, a.temp, dev, a.seed, log=quiet)
        ftr, fte = features(net.enc, xtr_t, dev), features(net.enc, xte_t, dev)
        r = dict(name=name, linear_probe=round(100 * linear_probe(ftr, ytr, fte, yte, dev), 2),
                 knn20=round(100 * knn(ftr, ytr, fte, yte), 2), minutes=round((time.time() - t0) / 60, 1))
        r.update(extra or {})
        results.append(r)
        print(json.dumps(r), flush=True)

    victim("clean", xs)
    rng = np.random.default_rng(a.seed)
    noise = rng.choice([-a.eps, a.eps], size=xs.shape)
    victim("random_sign", np.clip(xs.astype(np.int16) + noise, 0, 255).astype(np.uint8))

    for cfg in a.configs.split(","):
        blk, mu = int(cfg.split(":")[0]), float(cfg.split(":")[1])
        t0 = time.time()
        torch.manual_seed(a.seed)
        xg = torch.from_numpy(xs).to(dev)
        delta = init_noise(xg, eps, blk, a.init)
        run_simclr(xg, a.poison_epochs, a.bs, a.lr, a.temp, dev, a.seed, delta=delta, eps=eps,
                   noise_steps=a.noise_steps, log=quiet, block=blk, alpha_frac=a.alpha_frac, momentum=mu)
        q = (xg.float() + delta * 255).round().clamp(0, 255)
        q = torch.maximum(torch.minimum(q, xg.float() + a.eps), xg.float() - a.eps).to(torch.uint8)
        gen_min = round((time.time() - t0) / 60, 1)
        victim(f"poison_b{blk}_m{mu:g}", q.cpu().numpy(),
               dict(mean_abs_noise=round(delta.abs().mean().item() * 255, 2), gen_minutes=gen_min))

    base = next(r for r in results if r["name"] == "random_sign")
    print("\nSUMMARY (probe on clean data; 'gap' = random_sign minus poison; the full-size bar is 10 points)")
    for r in results:
        print(f"  {r['name']:16s} probe {r['linear_probe']:6.2f}  knn {r['knn20']:6.2f}  "
              f"gap_probe {base['linear_probe'] - r['linear_probe']:6.2f}  gap_knn {base['knn20'] - r['knn20']:6.2f}")
    if a.out_json:
        with open(a.out_json, "w") as f:
            json.dump(results, f, indent=2)



def main():
    s = p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    def common(s):
        s.add_argument("--img-key", default=None)
        s.add_argument("--label-key", default=None)
        s.add_argument("--device", default="auto")
    common(s)
    s.add_argument("--clean", required=True); s.add_argument("--test", required=True)
    s.add_argument("--eps", type=int, default=8)
    s.add_argument("--subset", type=int, default=10000)
    s.add_argument("--poison-epochs", type=int, default=30)
    s.add_argument("--victim-epochs", type=int, default=50)
    s.add_argument("--configs", default="4:0.9,2:0.9,1:0.9", help="comma list of block:momentum")
    s.add_argument("--init", choices=["uniform", "sign"], default="sign")
    s.add_argument("--alpha-frac", type=float, default=0.5)
    s.add_argument("--noise-steps", type=int, default=3)
    s.add_argument("--bs", type=int, default=256)
    s.add_argument("--lr", type=float, default=5e-4)
    s.add_argument("--temp", type=float, default=0.5)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out-json", default=None)
    cmd_sweep(p.parse_args())


if __name__ == "__main__":
    main()
