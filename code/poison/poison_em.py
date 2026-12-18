#!/usr/bin/env python3
"""Supervised error-minimizing noise (Huang et al. 2021), the proposal's Option A baseline. Needs labels.
  python poison_em.py --clean cifar10_clean.npz --test cifar10_test.npz --out cifar10_poison_em.npz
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
from poison_simclr import ViTTiny, _norm



class ViTClf(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc, self.head = ViTTiny(), nn.Linear(192, 10)

    def forward(self, x):
        return self.head(self.enc(x))


def light_aug(x, pad=4):
    """flip + random translation (offsets shared across the batch). Differentiable w.r.t. x."""
    flip = torch.rand(x.size(0), 1, 1, 1, device=x.device) < 0.5
    x = torch.where(flip, x.flip(3), x)
    xp = F.pad(x, (pad,) * 4, mode="reflect")
    i, j = np.random.randint(0, 2 * pad + 1, 2)
    return xp[:, :, i:i + x.size(2), j:j + x.size(3)]


def em_noise_update(net, x, y, d, eps, alpha, steps, amp, block=1):
    """PGD steps that MINIMISE cross-entropy w.r.t. the noise (error-minimising noise, Huang et al. 2021)."""
    d = d.clone()
    for _ in range(steps):
        d.requires_grad_(True)
        xp = (x + d).clamp(0, 1)
        with amp():
            loss = F.cross_entropy(net(_norm(light_aug(xp))).float(), y)
        (g,) = torch.autograd.grad(loss, d)
        if block > 1:
            g = F.interpolate(F.avg_pool2d(g, block), scale_factor=block, mode="nearest")
        d = (d.detach() - alpha * g.sign()).clamp(-eps, eps)
        d = (x + d).clamp(0, 1) - x
    return d.detach()


def run_em(x_u8, y, epochs, bs, lr, dev, seed, delta=None, eps=None, steps=0, alpha_frac=0.25, block=1,
           stop_acc=1.1, log=print):
    """Supervised ViT-Tiny training. If `delta` is given, min-min: after every model step the noise is refined
    (error-minimising). Stops once running train accuracy on the poisoned images reaches `stop_acc`."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    N = x_u8.size(0)
    net = ViTClf().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    spe = N // bs
    total, warm = epochs * spe, max(1, 2 * spe)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))
    amp = amp_ctx(dev)
    alpha = None if eps is None else eps * alpha_frac
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(N, device=dev)
        t0, run, hit = time.time(), 0.0, 0
        for i in range(spe):
            idx = perm[i * bs:(i + 1) * bs]
            x, yb = x_u8[idx].float() / 255, y[idx]
            xin = x if delta is None else (x + delta[idx]).clamp(0, 1)
            with amp():
                logits = net(_norm(light_aug(xin))).float()
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            sched.step()
            run += loss.item()
            hit += (logits.argmax(1) == yb).sum().item()
            if delta is not None and steps > 0:
                delta[idx] = em_noise_update(net, x, yb, delta[idx], eps, alpha, steps, amp, block)
        acc = hit / (spe * bs)
        msg = f"epoch {ep + 1:3d}/{epochs}  loss {run / spe:.4f}  train_acc {acc:.4f}  {time.time() - t0:5.1f}s"
        if delta is not None:
            msg += f"  mean|noise| {delta.abs().mean().item() * 255:.2f}/255"
        log(msg)
        if delta is not None and acc >= stop_acc:
            log(f"train accuracy on poisoned data reached {acc:.4f} >= {stop_acc}: stopping")
            break
    return net


@torch.no_grad()
def clf_acc(net, x_u8, y, dev, bs=1000):
    net.eval()
    ok = 0
    for i in range(0, x_u8.size(0), bs):
        ok += (net(_norm(x_u8[i:i + bs].to(dev).float() / 255)).argmax(1) == y[i:i + bs]).sum().item()
    return ok / x_u8.size(0)


def cmd_em(a):
    dev = get_device(a.device)
    d, ik, lk, x, y, recipe = get_images_labels(a.clean, a.img_key, a.label_key)
    _, _, _, x_te, y_te, _ = get_images_labels(a.test, a.img_key, a.label_key)
    assert y is not None and y_te is not None, "need labels (use --label-key)"
    if a.max_images:
        x, y, x_te, y_te = x[:a.max_images], y[:a.max_images], x_te[:a.max_images], y_te[:a.max_images]
    eps = a.eps / 255
    torch.manual_seed(a.seed)
    xg, yg = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
    xt, yt = torch.from_numpy(x_te).to(dev), torch.from_numpy(y_te).to(dev)
    delta = init_noise(xg, eps, a.block, a.init)
    print(f"device {dev} ({gpu_name(dev)})  images {len(x)}  eps {a.eps}/255  epochs {a.epochs}  bs {a.bs}  "
          f"noise_steps {a.steps}  block {a.block}  stop_acc {a.stop_acc}", flush=True)
    t0 = time.time()
    run_em(xg, yg, a.epochs, a.bs, a.lr, dev, a.seed, delta=delta, eps=eps, steps=a.steps,
           alpha_frac=a.alpha_frac, block=a.block, stop_acc=a.stop_acc)
    minutes = (time.time() - t0) / 60
    q = (xg.float() + delta * 255).round().clamp(0, 255)
    q = torch.maximum(torch.minimum(q, xg.float() + a.eps), xg.float() - a.eps)
    poison = q.to(torch.uint8)
    poison_np = poison.cpu().numpy()
    rep = quality_report(x, poison_np, a.eps)
    print(json.dumps(rep, indent=2), flush=True)
    if not a.max_images:
        save_dataset(d, ik, recipe, poison_np, a.out,
                     dict(method="em_supervised", eps_levels=a.eps, epochs=a.epochs, batch_size=a.bs, lr=a.lr,
                          noise_steps=a.steps, block=a.block, alpha_frac=a.alpha_frac, stop_acc=a.stop_acc,
                          seed=a.seed, image_key=ik, gpu=gpu_name(dev), gpu_minutes=round(minutes, 1), **rep))
    if a.check_epochs:
        res = {}
        for name, xin in (("clean", xg), ("em_poison", poison)):
            net = run_em(xin, yg, a.check_epochs, a.bs, a.lr, dev, a.seed + 1, log=lambda s: None)
            res[name] = round(100 * clf_acc(net, xt, yt, dev), 2)
            print(f"fresh supervised ViT-Tiny trained on {name}: clean TEST accuracy {res[name]}", flush=True)
        print("(if the noise works against supervised learning, em_poison should be far below clean)")



def main():
    s = p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    def common(s):
        s.add_argument("--img-key", default=None)
        s.add_argument("--label-key", default=None)
        s.add_argument("--device", default="auto")
    common(s)
    s.add_argument("--clean", required=True); s.add_argument("--test", required=True); s.add_argument("--out", required=True)
    s.add_argument("--eps", type=int, default=8)
    s.add_argument("--epochs", type=int, default=30)
    s.add_argument("--bs", type=int, default=256)
    s.add_argument("--lr", type=float, default=1e-3)
    s.add_argument("--steps", type=int, default=4, help="PGD steps on the noise after each model step")
    s.add_argument("--alpha-frac", type=float, default=0.25)
    s.add_argument("--block", type=int, default=1)
    s.add_argument("--init", choices=["uniform", "sign"], default="uniform")
    s.add_argument("--stop-acc", type=float, default=0.99, help="stop when train acc on poisoned data reaches this")
    s.add_argument("--check-epochs", type=int, default=20, help="fresh supervised models on clean vs poison (0=skip)")
    s.add_argument("--max-images", type=int, default=0)
    s.add_argument("--seed", type=int, default=0)
    cmd_em(p.parse_args())


if __name__ == "__main__":
    main()
