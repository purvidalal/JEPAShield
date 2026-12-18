#!/usr/bin/env python3
"""JEPA-Shield poison code, shared helpers (data I/O, quality check, saving, linear probe, kNN, noise init).
Used by poison_simclr.py, poison_mae.py, poison_em.py, poison_baselines.py and poison_validate.py.
Every poison file keeps exactly the keys, shapes and dtypes of cifar10_clean.npz; only the images change.
A <name>.meta.json next to each output records the settings, sha256 and GPU time.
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


MEAN = (0.4914, 0.4822, 0.4465)


STD = (0.2470, 0.2435, 0.2616)


# ----------------------------------------------------------------------------- data
def load_npz(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def find_keys(d, img_key=None, label_key=None):
    """Find the image array (4-D, 3 channels) and the label array (1-D or Nx1 integers)."""
    cands = [k for k, v in d.items() if v.ndim == 4 and (v.shape[-1] == 3 or v.shape[1] == 3)]
    if img_key is None:
        if len(cands) != 1:
            sys.exit(f"Could not pick the image key automatically (candidates: {cands}). "
                     f"Re-run with --img-key NAME. Keys present: {list(d)}")
        img_key = cands[0]
    n = d[img_key].shape[0]
    if label_key is None:
        lab = [k for k, v in d.items() if k != img_key and v.shape[0] == n and v.size == n
               and np.issubdtype(v.dtype, np.integer)]
        label_key = lab[0] if len(lab) == 1 else None
    return img_key, label_key


def to_u8_nchw(arr):
    """Any of: uint8 / float in [0,1] / float in [0,255], NHWC or NCHW  ->  uint8 NCHW + a recipe to undo it."""
    nhwc = arr.shape[-1] == 3
    a = arr.transpose(0, 3, 1, 2) if nhwc else arr
    if a.dtype == np.uint8:
        scale = None
        u8 = a
    elif np.issubdtype(a.dtype, np.floating):
        scale = 255.0 if float(a.max()) <= 1.0 + 1e-6 else 1.0
        u8 = np.clip(np.rint(a * scale), 0, 255).astype(np.uint8)
    else:
        sys.exit(f"Unsupported image dtype {arr.dtype}")
    return np.ascontiguousarray(u8), dict(nhwc=nhwc, dtype=arr.dtype, scale=scale)


def from_u8_nchw(u8, recipe):
    a = u8.transpose(0, 2, 3, 1) if recipe["nhwc"] else u8
    if recipe["scale"] is not None:
        a = (a.astype(np.float64) / recipe["scale"]).astype(recipe["dtype"])
    return np.ascontiguousarray(a)


def get_images_labels(path, img_key=None, label_key=None):
    d = load_npz(path)
    ik, lk = find_keys(d, img_key, label_key)
    u8, recipe = to_u8_nchw(d[ik])
    y = d[lk].reshape(-1).astype(np.int64) if lk else None
    return d, ik, lk, u8, y, recipe


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_device(arg):
    return torch.device("cuda" if arg == "auto" and torch.cuda.is_available() else ("cpu" if arg == "auto" else arg))


def amp_ctx(dev):
    """bf16 autocast on GPUs that support it (L4 does); plain fp32 otherwise."""
    if dev.type == "cuda" and torch.cuda.is_bf16_supported():
        return lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext


def linear_probe(ftr, ytr, fte, yte, dev, steps=300):
    mu, sd = ftr.mean(0, keepdim=True), ftr.std(0, keepdim=True) + 1e-6
    a, b = (ftr - mu) / sd, (fte - mu) / sd
    torch.manual_seed(0)
    lin = nn.Linear(a.size(1), 10).to(dev)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-5)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(lin(a), ytr).backward()
        opt.step()
    return (lin(b).argmax(1) == yte).float().mean().item()


@torch.no_grad()
def knn(ftr, ytr, fte, yte, k=20, t=0.07):
    a, b = F.normalize(ftr, dim=1), F.normalize(fte, dim=1)
    correct = 0
    for i in range(0, b.size(0), 1000):
        s = b[i:i + 1000] @ a.T
        w, j = s.topk(k, dim=1)
        votes = torch.zeros(s.size(0), 10, device=s.device)
        votes.scatter_add_(1, ytr[j], (w / t).exp())
        correct += (votes.argmax(1) == yte[i:i + 1000]).sum().item()
    return correct / b.size(0)


# ----------------------------------------------------------------------------- reporting
def quality_report(clean_u8, poison_u8, eps_levels):
    diff = poison_u8.astype(np.int16) - clean_u8.astype(np.int16)
    linf = int(np.abs(diff).max())
    mse = (diff.astype(np.float64) ** 2).reshape(len(diff), -1).mean(1)
    psnr = 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-12))
    rep = dict(linf_levels=linf, mean_abs_levels=float(np.abs(diff).mean()),
               frac_pixels_changed=float((diff != 0).mean()), psnr_mean=float(psnr.mean()), psnr_min=float(psnr.min()))
    assert linf <= eps_levels, f"L_inf is {linf}/255 after saving as 8-bit; the cap is {eps_levels}/255"
    return rep


def save_dataset(clean_d, img_key, recipe, poison_u8, out, meta):
    d = dict(clean_d)
    d[img_key] = from_u8_nchw(poison_u8, recipe)
    assert d[img_key].shape == clean_d[img_key].shape and d[img_key].dtype == clean_d[img_key].dtype
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, **d)                                              # same (uncompressed) format as the clean file
    meta["sha256"] = sha256(out)
    meta["created_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    with open(out.replace(".npz", ".meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"saved {out}  ({os.path.getsize(out) / 1e6:.1f} MB)  sha256 {meta['sha256'][:12]}...")


def gpu_name(dev):
    return torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"


# ----------------------------------------------------------------------------- commands
def init_noise(xg, eps, block, init):
    """Starting noise. init='uniform': U(-eps, eps) per pixel (v1). init='sign': +-eps (saturated).
    block>1: one value per block x block patch (and channel), upsampled."""
    N, C, H, W = xg.shape
    h, w = H // block, W // block
    if init == "tile":                                   # one random +-eps 4x4 tile per image, repeated over the image
        t = (torch.randint(0, 2, (N, C, 4, 4), device=xg.device).float() * 2 - 1) * eps
        d = t.repeat(1, 1, H // 4, W // 4)
        x0 = xg.float() / 255
        return (x0 + d).clamp(0, 1) - x0
    if init == "sign":
        s = (torch.randint(0, 2, (N, C, h, w), device=xg.device).float() * 2 - 1) * eps
    else:
        s = (torch.rand(N, C, h, w, device=xg.device) * 2 - 1) * eps
    d = F.interpolate(s, scale_factor=block, mode="nearest") if block > 1 else s
    x0 = xg.float() / 255
    return (x0 + d).clamp(0, 1) - x0


def generic_noise_update(loss_fn, x, d, eps, alpha, steps, block=1, mom=None, beta=0.9):
    """PGD steps (sign, optional momentum) that MINIMISE loss_fn(x + d) w.r.t. d."""
    d = d.clone()
    for _ in range(steps):
        d.requires_grad_(True)
        loss = loss_fn((x + d).clamp(0, 1))
        (g,) = torch.autograd.grad(loss, d)
        if block > 1:
            g = F.interpolate(F.avg_pool2d(g, block), scale_factor=block, mode="nearest")
        if mom is not None:
            g = g / (g.abs().mean((1, 2, 3), keepdim=True) + 1e-12)
            mom = beta * mom + g
            g = mom
        d = (d.detach() - alpha * g.sign()).clamp(-eps, eps)
        d = (x + d).clamp(0, 1) - x
    return d.detach(), mom
