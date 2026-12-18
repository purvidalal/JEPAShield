#!/usr/bin/env python3
"""SimCLR-targeted poison (label-free, contrastive-poisoning style: min-min with differentiable augmentations).
The poison that was used:
  python poison_simclr.py --clean cifar10_clean.npz --out cifar10_poison_simclr.npz --epochs 60 --block 4 --init sign --alpha-frac 0.5 --noise-steps 3 --momentum 0.9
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



# ----------------------------------------------------------------------------- model (agreed ViT-Tiny)
class Block(nn.Module):
    def __init__(self, d, heads, mlp=4):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d))

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.n2(x))


class ViTTiny(nn.Module):
    """Team config: patch 4, dim 192, depth 12, heads 3 (~5.36M params), mean-pooled features."""

    def __init__(self, img=32, patch=4, dim=192, depth=12, heads=3):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, patch, patch)
        self.pos = nn.Parameter(torch.zeros(1, (img // patch) ** 2, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.dim = dim

    def forward(self, x):  # x already normalised, B x 3 x 32 x 32
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        for b in self.blocks:
            x = b(x)
        return self.norm(x).mean(1)


class SimCLRNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = ViTTiny()
        self.proj = nn.Sequential(nn.Linear(192, 512), nn.GELU(), nn.Linear(512, 128))

    def forward(self, x):
        return self.proj(self.enc(x))


# ----------------------------------------------------------------------------- differentiable SimCLR augmentations
def _norm(x):
    m = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def _gray(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def augment(x):
    """x: B x 3 x 32 x 32 in [0,1]. Random resized crop + flip + colour jitter (no hue) + grayscale.
    Every op is differentiable w.r.t. x, so the noise can be optimised *through* the augmentations."""
    B, dev = x.size(0), x.device
    u = lambda lo, hi: torch.empty(B, device=dev).uniform_(lo, hi)
    area = u(0.2, 1.0)
    r = torch.exp(u(math.log(3 / 4), math.log(4 / 3)))
    w, h = torch.sqrt(area * r).clamp(max=1.0), torch.sqrt(area / r).clamp(max=1.0)
    cx, cy = u(-1, 1) * (1 - w), u(-1, 1) * (1 - h)
    flip = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = w * flip, cx, h, cy
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    v = lambda: torch.empty(B, 1, 1, 1, device=dev).uniform_(-0.4, 0.4)
    y = x * (1 + v())                                              # brightness
    m = _gray(y).mean((1, 2, 3), keepdim=True)
    y = (y - m) * (1 + v()) + m                                    # contrast
    g = _gray(y)
    y = (g + (y - g) * (1 + v())).clamp(0, 1)                      # saturation
    jit = (torch.rand(B, 1, 1, 1, device=dev) < 0.8).float()
    x = jit * y + (1 - jit) * x
    gs = (torch.rand(B, 1, 1, 1, device=dev) < 0.2).float()
    x = gs * _gray(x).expand_as(x) + (1 - gs) * x
    return _norm(x)


def nt_xent(z, temp):
    """z: (2n) x d, first n rows = view 1, last n rows = view 2 of the same images."""
    z = F.normalize(z.float(), dim=1)
    n = z.size(0) // 2
    sim = z @ z.T / temp
    sim = sim.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z.device), -1e9)
    tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, tgt)


# ----------------------------------------------------------------------------- SimCLR training (+ optional noise optimisation)
def noise_update(net, x, d, eps, alpha, steps, temp, amp, block=1, mom=None, beta=0.9):
    """PGD steps that MINIMISE the contrastive loss w.r.t. the noise d (error-minimising / shortcut noise)."""
    d = d.clone()
    for _ in range(steps):
        d.requires_grad_(True)
        xp = (x + d).clamp(0, 1)
        with amp():
            z = net(torch.cat([augment(xp), augment(xp)]))
        loss = nt_xent(z, temp)
        (g,) = torch.autograd.grad(loss, d)
        if block > 1:                                              # block-constant noise: average the gradient per block
            g = F.interpolate(F.avg_pool2d(g, block), scale_factor=block, mode="nearest")
        if mom is not None:                                        # momentum across steps/epochs: keeps only the consistent
            g = g / (g.abs().mean((1, 2, 3), keepdim=True) + 1e-12)   # part of the (very noisy) gradient
            mom = beta * mom + g
            g = mom
        d = (d.detach() - alpha * g.sign()).clamp(-eps, eps)
        d = (x + d).clamp(0, 1) - x                                 # keep pixels valid
    return d.detach(), mom


def run_simclr(x_u8, epochs, bs, lr, temp, dev, seed, delta=None, eps=None, noise_steps=0, log=print,
               block=1, alpha_frac=0.25, momentum=0.0):
    """Train ViT-Tiny SimCLR on x_u8 (uint8 N x 3 x 32 x 32 on `dev`).
    If `delta` is given (N x 3 x 32 x 32, in [0,1] units), it is added to the images and refined after
    every model step: min over model AND noise of the SimCLR loss (contrastive poisoning)."""
    torch.manual_seed(seed)
    N = x_u8.size(0)
    net = SimCLRNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    steps_per_epoch = N // bs
    total, warm = epochs * steps_per_epoch, max(1, int(0.05 * epochs * steps_per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))
    amp = amp_ctx(dev)
    alpha = None if eps is None else eps * alpha_frac
    mom = torch.zeros_like(delta) if (delta is not None and momentum > 0) else None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(N, device=dev)
        t0, run = time.time(), 0.0
        for i in range(steps_per_epoch):
            idx = perm[i * bs:(i + 1) * bs]
            x = x_u8[idx].float() / 255
            if delta is not None:
                x = (x + delta[idx]).clamp(0, 1)
            with amp():
                z = net(torch.cat([augment(x), augment(x)]))
            loss = nt_xent(z, temp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            sched.step()
            run += loss.item()
            if delta is not None and noise_steps > 0:
                x0 = x_u8[idx].float() / 255
                d_new, m_new = noise_update(net, x0, delta[idx], eps, alpha, noise_steps, temp, amp, block,
                                            None if mom is None else mom[idx], momentum)
                delta[idx] = d_new
                if mom is not None:
                    mom[idx] = m_new
        msg = f"epoch {ep + 1:3d}/{epochs}  loss {run / steps_per_epoch:.4f}  {time.time() - t0:5.1f}s"
        if delta is not None:
            msg += f"  mean|noise| {delta.abs().mean().item() * 255:.2f}/255"
        if ep >= 2 and run / steps_per_epoch > math.log(2 * bs - 1) - 0.05:
            msg += "  WARNING: loss is at ln(2*bs-1), the encoder has collapsed (try a lower --lr)"
        log(msg)
    return net


@torch.no_grad()
def mean_loss(net, x_u8, delta, temp, dev, n=4096, bs=512, seed=123):
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx_all = torch.randperm(x_u8.size(0), generator=g)[:n].to(dev)
    amp, tot, cnt = amp_ctx(dev), 0.0, 0
    for i in range(0, len(idx_all), bs):
        idx = idx_all[i:i + bs]
        x = x_u8[idx].float() / 255
        if delta is not None:
            x = (x + delta[idx]).clamp(0, 1)
        with amp():
            z = net(torch.cat([augment(x), augment(x)]))
        tot += nt_xent(z, temp).item() * len(idx)
        cnt += len(idx)
    return tot / cnt


# ----------------------------------------------------------------------------- evaluation helpers
@torch.no_grad()
def features(enc, x_u8, dev, bs=1000):
    enc.eval()
    out = []
    for i in range(0, x_u8.size(0), bs):
        x = _norm(x_u8[i:i + bs].to(dev).float() / 255)
        out.append(enc(x).float())
    return torch.cat(out)


def cmd_simclr(a):
    dev = get_device(a.device)
    d, ik, lk, x, y, recipe = get_images_labels(a.clean, a.img_key, a.label_key)
    if a.max_images:
        x = x[:a.max_images]
    eps = a.eps / 255
    torch.manual_seed(a.seed)
    xg = torch.from_numpy(x).to(dev)
    delta = init_noise(xg, eps, a.block, a.init)
    print(f"device {dev} ({gpu_name(dev)})  images {len(x)}  eps {a.eps}/255  epochs {a.epochs}  bs {a.bs}  "
          f"noise_steps {a.noise_steps}  block {a.block}  init {a.init}  alpha {a.alpha_frac}*eps  momentum {a.momentum}")
    t0 = time.time()
    net = run_simclr(xg, a.epochs, a.bs, a.lr, a.temp, dev, a.seed, delta=delta, eps=eps, noise_steps=a.noise_steps,
                     block=a.block, alpha_frac=a.alpha_frac, momentum=a.momentum)
    # quantise to 8-bit exactly as it will be saved, then check the cap on the saved bytes
    q = (xg.float() + delta * 255).round().clamp(0, 255)
    q = torch.maximum(torch.minimum(q, xg.float() + a.eps), xg.float() - a.eps)
    poison = q.to(torch.uint8)
    dq = (poison.float() - xg.float()) / 255
    loss_clean = mean_loss(net, xg, None, a.temp, dev)
    loss_poison = mean_loss(net, xg, dq, a.temp, dev)
    minutes = (time.time() - t0) / 60
    poison_np = poison.cpu().numpy()
    rep = quality_report(x, poison_np, a.eps)
    print(json.dumps(rep, indent=2))
    print(f"SimCLR loss of the final model: on clean {loss_clean:.3f}   on poisoned {loss_poison:.3f}   "
          f"(poisoned should be clearly LOWER if the noise acts as a shortcut)")
    if a.max_images:
        print("smoke test (--max-images): nothing saved")
        print(f"time {minutes:.1f} min for {len(x)} images x {a.epochs} epochs")
        return
    save_dataset(d, ik, recipe, poison_np, a.out,
                 dict(method="simclr", eps_levels=a.eps, epochs=a.epochs, batch_size=a.bs, lr=a.lr, temp=a.temp,
                      noise_steps=a.noise_steps, block=a.block, init=a.init, alpha_frac=a.alpha_frac, momentum=a.momentum, seed=a.seed, image_key=ik, gpu=gpu_name(dev),
                      gpu_minutes=round(minutes, 1), loss_clean=loss_clean, loss_poisoned=loss_poison, **rep))



def main():
    s = p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    def common(s):
        s.add_argument("--img-key", default=None)
        s.add_argument("--label-key", default=None)
        s.add_argument("--device", default="auto")
    common(s)
    s.add_argument("--clean", required=True); s.add_argument("--out", required=True)
    s.add_argument("--eps", type=int, default=8)
    s.add_argument("--epochs", type=int, default=80)
    s.add_argument("--bs", type=int, default=512)
    s.add_argument("--lr", type=float, default=5e-4)
    s.add_argument("--temp", type=float, default=0.5)
    s.add_argument("--noise-steps", type=int, default=2, help="PGD steps on the noise after each model step")
    s.add_argument("--block", type=int, default=1, help="noise is constant over block x block pixels (4 = ViT patch size)")
    s.add_argument("--init", choices=["uniform", "sign"], default="uniform", help="starting noise (sign = saturated +-eps)")
    s.add_argument("--alpha-frac", type=float, default=0.25, help="PGD step size as a fraction of eps")
    s.add_argument("--momentum", type=float, default=0.0, help="momentum on the noise gradient (0 = off, v1 behaviour)")
    s.add_argument("--max-images", type=int, default=0, help="smoke test on the first N images, saves nothing")
    s.add_argument("--seed", type=int, default=0)
    cmd_simclr(p.parse_args())


if __name__ == "__main__":
    main()
