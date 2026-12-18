#!/usr/bin/env python3
"""I-JEPA-targeted poison: error-minimizing noise for the team's I-JEPA (ijepa.py, ViT-Tiny, EMA target encoder).

Uses the model, masking, augmentation and loss of ijepa.py directly (it must sit in the same folder), so the poison is
built against exactly the victim the team trains. Min-min loop: after every model step the noise gets a few PGD steps
that make the I-JEPA loss LOWER (the noise becomes a shortcut for predicting target-block features from the context).
The noise gradient flows through the context branch AND the (normally stop-gradient) target branch, because the noise is
part of the data and changes the targets too (--grad-target 0 turns this off).

  python poison_ijepa.py --clean cifar10_clean.npz --out cifar10_poison_ijepa.npz --epochs 40
Smoke test (saves nothing):  add  --max-images 5000 --epochs 2
"""
import argparse
import contextlib
import copy
import datetime
import hashlib
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from poison_common import *  # noqa: F401,F403
import ijepa as J  # Rakshita's I-JEPA (Encoder, Predictor, sample_masks, augment, normalize, gather, features)


def ijepa_loss(enc, pred, target, x01, amp, grad_target=True):
    """The loss of ijepa.py on [0,1] images (augmentation and masks are sampled inside, as in training)."""
    x = J.normalize(J.augment(x01 * 255))          # ijepa.py augments in the 0..255 range, then normalizes
    keep, tgts = J.sample_masks(len(x), x.device)
    with amp():
        if grad_target:
            h = target(x)
        else:
            with torch.no_grad():
                h = target(x)
        h = F.layer_norm(h, h.shape[-1:])
        ctx = enc(x, keep)
        return sum(F.smooth_l1_loss(pred(ctx, keep, t), J.gather(h, t)) for t in tgts) / len(tgts)


def run_ijepa(x_u8, epochs, bs, lr, dev, seed, delta=None, eps=None, steps=0, alpha_frac=0.5, block=1, momentum=0.9,
              grad_target=True, log=print):
    """Train I-JEPA exactly like ijepa.py (AdamW, warmup + cosine, grad clip 3, EMA 0.996 -> 1). If `delta` is given,
    refine the noise after every model step. Returns (encoder, predictor, target_encoder)."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    enc, pred = J.Encoder().to(dev), J.Predictor().to(dev)
    target = copy.deepcopy(enc).requires_grad_(False)
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    N = x_u8.size(0)
    spe = max(1, N // bs)
    total, warm = epochs * spe, min(10, epochs // 10) * spe
    amp = amp_ctx(dev)
    alpha = None if eps is None else eps * alpha_frac
    mom = torch.zeros_like(delta) if (delta is not None and momentum > 0) else None

    def loss_fn(xp):
        return ijepa_loss(enc, pred, target, xp, amp, grad_target)

    for epoch in range(epochs):
        enc.train(); pred.train()
        perm = torch.randperm(N, device=dev)
        t0, run = time.time(), 0.0
        for i in range(spe):
            step = epoch * spe + i
            if step < warm:
                cur = lr * (step + 1) / warm
            else:
                cur = lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g in opt.param_groups:
                g["lr"] = cur
            idx = perm[i * bs:(i + 1) * bs]
            x = x_u8[idx].float() / 255
            xin = x if delta is None else (x + delta[idx]).clamp(0, 1)
            loss = loss_fn(xin)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
            with torch.no_grad():
                m = 1 - 0.004 * (1 - step / total)
                for pt, pc in zip(target.parameters(), enc.parameters()):
                    pt.lerp_(pc, 1 - m)
            run += loss.item()
            if delta is not None and steps > 0:
                d_new, m_new = generic_noise_update(loss_fn, x, delta[idx], eps, alpha, steps, block,
                                                    None if mom is None else mom[idx], momentum)
                delta[idx] = d_new
                if mom is not None:
                    mom[idx] = m_new
        msg = f"epoch {epoch + 1:3d}/{epochs}  loss {run / spe:.4f}  {time.time() - t0:5.1f}s"
        if delta is not None:
            msg += f"  mean|noise| {delta.abs().mean().item() * 255:.2f}/255"
        log(msg)
    return enc, pred, target


@torch.no_grad()
def ijepa_mean_loss(models, x_u8, delta, dev, n=2048, bs=512, seed=123):
    enc, pred, target = models
    enc.eval(); pred.eval()
    random.seed(seed); torch.manual_seed(seed)              # same masks and crops for clean and poisoned
    idx_all = torch.randperm(x_u8.size(0), generator=torch.Generator().manual_seed(seed))[:n].to(dev)
    amp, tot = amp_ctx(dev), 0.0
    for i in range(0, len(idx_all), bs):
        idx = idx_all[i:i + bs]
        x = x_u8[idx].float() / 255
        if delta is not None:
            x = (x + delta[idx]).clamp(0, 1)
        tot += ijepa_loss(enc, pred, target, x, amp, False).item() * len(idx)
    return tot / len(idx_all)


@torch.no_grad()
def features_ijepa(target, x_u8, dev):
    """Features exactly as ijepa.py evaluates them: the EMA target encoder, mean over patch tokens."""
    return J.features(target, x_u8, dev).float()


def cmd_ijepa(a):
    dev = get_device(a.device)
    d, ik, lk, x, y, recipe = get_images_labels(a.clean, a.img_key, a.label_key)
    if a.max_images:
        x = x[:a.max_images]
    eps = a.eps / 255
    torch.manual_seed(a.seed)
    xg = torch.from_numpy(x).to(dev)
    delta = init_noise(xg, eps, a.block, a.init)
    print(f"device {dev} ({gpu_name(dev)})  images {len(x)}  eps {a.eps}/255  epochs {a.epochs}  bs {a.bs}  lr {a.lr}  "
          f"noise_steps {a.steps}  block {a.block}  init {a.init}  alpha {a.alpha_frac}*eps  momentum {a.momentum}  "
          f"grad_target {a.grad_target}", flush=True)
    t0 = time.time()
    models = run_ijepa(xg, a.epochs, a.bs, a.lr, dev, a.seed, delta=delta, eps=eps, steps=a.steps,
                       alpha_frac=a.alpha_frac, block=a.block, momentum=a.momentum,
                       grad_target=bool(a.grad_target), log=lambda s: print(s, flush=True))
    q = (xg.float() + delta * 255).round().clamp(0, 255)
    q = torch.maximum(torch.minimum(q, xg.float() + a.eps), xg.float() - a.eps)
    poison = q.to(torch.uint8)
    dq = (poison.float() - xg.float()) / 255
    loss_clean, loss_poison = ijepa_mean_loss(models, xg, None, dev), ijepa_mean_loss(models, xg, dq, dev)
    minutes = (time.time() - t0) / 60
    poison_np = poison.cpu().numpy()
    rep = quality_report(x, poison_np, a.eps)
    print(json.dumps(rep, indent=2))
    print(f"I-JEPA loss of the final model: on clean {loss_clean:.4f}   on poisoned {loss_poison:.4f}   "
          f"(poisoned should be clearly LOWER if the noise acts as a shortcut)", flush=True)
    if a.max_images:
        print("smoke test (--max-images): nothing saved")
        print(f"time {minutes:.1f} min for {len(x)} images x {a.epochs} epochs")
        return
    save_dataset(d, ik, recipe, poison_np, a.out,
                 dict(method="ijepa", eps_levels=a.eps, epochs=a.epochs, batch_size=a.bs, lr=a.lr,
                      noise_steps=a.steps, block=a.block, init=a.init, alpha_frac=a.alpha_frac,
                      momentum=a.momentum, grad_target=a.grad_target, seed=a.seed, image_key=ik,
                      gpu=gpu_name(dev), gpu_minutes=round(minutes, 1),
                      loss_clean=loss_clean, loss_poisoned=loss_poison, **rep))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--img-key", default=None)
    p.add_argument("--label-key", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--clean", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--eps", type=int, default=8)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--bs", type=int, default=512, help="same as ijepa.py; use 256 with --lr 5e-4 if the GPU runs out of memory")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--steps", type=int, default=2, help="PGD steps on the noise after each model step")
    p.add_argument("--block", type=int, default=1)
    p.add_argument("--init", choices=["uniform", "sign", "tile"], default="tile")
    p.add_argument("--alpha-frac", type=float, default=0.5)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--grad-target", type=int, default=1, help="1: noise gradient also flows through the target branch")
    p.add_argument("--max-images", type=int, default=0, help="smoke test on the first N images, saves nothing")
    p.add_argument("--seed", type=int, default=0)
    cmd_ijepa(p.parse_args())


if __name__ == "__main__":
    main()
