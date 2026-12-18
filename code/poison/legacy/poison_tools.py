#!/usr/bin/env python3
"""JEPA-Shield poison tools (Aniket's workstream).

Subcommands
  inspect   print keys/shapes/dtypes of an .npz so we know the data interface
  random    make the random-noise baseline dataset (same L_inf budget as the poisons)
  simclr    make the SimCLR-targeted poison (label-free, contrastive poisoning style)
  validate  train a ViT-Tiny SimCLR on a dataset, then linear-probe + kNN on CLEAN data

Every output .npz has exactly the same keys, shapes and dtypes as cifar10_clean.npz,
with only the image array replaced, so teammates can swap the file name and nothing else.
A <name>.meta.json file next to each output records the settings, hash and GPU time.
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


# ----------------------------------------------------------------------------- MAE (matches the team's train_mae.py)
MAE_MEAN, MAE_STD = [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]
_NP, _DIM, _PS = 64, 192, 4


class MAEEncoder(nn.Module):
    def __init__(self, depth=12):
        super().__init__()
        self.register_buffer("pixel_mean", torch.tensor(MAE_MEAN).view(1, 3, 1, 1))
        self.register_buffer("pixel_std", torch.tensor(MAE_STD).view(1, 3, 1, 1))
        self.patch_embedding = nn.Conv2d(3, _DIM, kernel_size=_PS, stride=_PS)
        self.position_embedding = nn.Parameter(torch.zeros(1, _NP, _DIM))
        nn.init.normal_(self.position_embedding, std=0.02)
        self.transformer_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=_DIM, nhead=3, dim_feedforward=_DIM * 4, dropout=0.0,
                                       activation="gelu", batch_first=True, norm_first=True) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(_DIM)

    def embed_patches(self, images):                       # images in [0, 1]
        x = self.patch_embedding((images - self.pixel_mean) / self.pixel_std)
        return x.flatten(2).transpose(1, 2) + self.position_embedding

    def forward_tokens(self, tokens):
        for b in self.transformer_blocks:
            tokens = b(tokens)
        return self.final_norm(tokens)

    def forward(self, images):
        return self.forward_tokens(self.embed_patches(images)).mean(dim=1)


def _patchify(images):
    B, ps, side = images.shape[0], _PS, 32 // _PS
    p = images.reshape(B, 3, side, ps, side, ps).permute(0, 2, 4, 3, 5, 1)
    return p.reshape(B, _NP, ps * ps * 3)


class MAEModel(nn.Module):
    def __init__(self, depth=12, mask_ratio=0.75, dec_dim=128, dec_depth=4, dec_heads=4):
        super().__init__()
        self.encoder = MAEEncoder(depth)
        self.n_vis = int(_NP * (1 - mask_ratio))
        self.dec_dim = dec_dim
        self.decoder_input_projection = nn.Linear(_DIM, dec_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.decoder_position_embedding = nn.Parameter(torch.zeros(1, _NP, dec_dim))
        nn.init.normal_(self.decoder_position_embedding, std=0.02)
        self.decoder_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=dec_dim, nhead=dec_heads, dim_feedforward=dec_dim * 4, dropout=0.0,
                                       activation="gelu", batch_first=True, norm_first=True) for _ in range(dec_depth)])
        self.decoder_norm = nn.LayerNorm(dec_dim)
        self.pixel_prediction_head = nn.Linear(dec_dim, _PS * _PS * 3)

    def forward(self, images):                              # [0,1] images in, scalar loss out
        tokens = self.encoder.embed_patches(images)
        B = tokens.size(0)
        order = torch.argsort(torch.rand(B, _NP, device=tokens.device), dim=1)
        restore = torch.argsort(order, dim=1)
        vis_idx = order[:, :self.n_vis]
        visible = torch.gather(tokens, 1, vis_idx.unsqueeze(-1).repeat(1, 1, _DIM))
        mask = torch.ones(B, _NP, device=tokens.device)
        mask[:, :self.n_vis] = 0
        mask = torch.gather(mask, 1, restore)
        dec = self.decoder_input_projection(self.encoder.forward_tokens(visible))
        dec = torch.cat([dec, self.mask_token.repeat(B, _NP - self.n_vis, 1)], dim=1)
        dec = torch.gather(dec, 1, restore.unsqueeze(-1).repeat(1, 1, self.dec_dim)) + self.decoder_position_embedding
        for b in self.decoder_blocks:
            dec = b(dec)
        pred = self.pixel_prediction_head(self.decoder_norm(dec)).float()
        tgt = _patchify(images.float())
        tgt = (tgt - tgt.mean(-1, keepdim=True)) / torch.sqrt(tgt.var(-1, keepdim=True) + 1e-6)
        err = ((pred - tgt) ** 2).mean(-1)
        return (err * mask).sum() / mask.sum()


def mae_aug(x):
    """RandomCrop(32, padding=4) + horizontal flip, per sample, differentiable w.r.t. x (integer shifts, zero padding)."""
    B, dev = x.size(0), x.device
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    theta[:, 1, 1] = 1
    theta[:, 0, 2] = 2 * torch.randint(-4, 5, (B,), device=dev).float() / 32
    theta[:, 1, 2] = 2 * torch.randint(-4, 5, (B,), device=dev).float() / 32
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="nearest", padding_mode="zeros", align_corners=False)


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


def run_mae(x_u8, epochs, bs, lr, dev, seed, delta=None, eps=None, steps=0, alpha_frac=0.5, block=1, momentum=0.9,
            log=print):
    """Train the team's MAE (ViT-Tiny enc, 75% mask). If `delta` is given: min-min contrastive-poisoning-style loop,
    the noise is refined after every model step so that the MAE reconstruction loss gets LOWER."""
    torch.manual_seed(seed)
    N = x_u8.size(0)
    model = MAEModel().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    spe = N // bs
    total, warm = epochs * spe, max(1, int(0.05 * epochs * spe))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))
    amp = amp_ctx(dev)
    alpha = None if eps is None else eps * alpha_frac
    mom = torch.zeros_like(delta) if (delta is not None and momentum > 0) else None

    def loss_fn(xp):
        with amp():
            return model(mae_aug(xp))

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=dev)
        t0, run = time.time(), 0.0
        for i in range(spe):
            idx = perm[i * bs:(i + 1) * bs]
            x = x_u8[idx].float() / 255
            xin = x if delta is None else (x + delta[idx]).clamp(0, 1)
            loss = loss_fn(xin)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()
            if delta is not None and steps > 0:
                d_new, m_new = generic_noise_update(loss_fn, x, delta[idx], eps, alpha, steps, block,
                                                    None if mom is None else mom[idx], momentum)
                delta[idx] = d_new
                if mom is not None:
                    mom[idx] = m_new
        msg = f"epoch {ep + 1:3d}/{epochs}  loss {run / spe:.4f}  {time.time() - t0:5.1f}s"
        if delta is not None:
            msg += f"  mean|noise| {delta.abs().mean().item() * 255:.2f}/255"
        log(msg)
    return model


@torch.no_grad()
def mae_mean_loss(model, x_u8, delta, dev, n=4096, bs=512, seed=123):
    model.eval()
    torch.manual_seed(seed)                               # same masks for clean and poisoned
    idx_all = torch.randperm(x_u8.size(0), generator=torch.Generator().manual_seed(seed))[:n].to(dev)
    amp, tot = amp_ctx(dev), 0.0
    for i in range(0, len(idx_all), bs):
        idx = idx_all[i:i + bs]
        x = x_u8[idx].float() / 255
        if delta is not None:
            x = (x + delta[idx]).clamp(0, 1)
        with amp():
            tot += model(x).item() * len(idx)
    return tot / len(idx_all)


@torch.no_grad()
def features_mae(enc, x_u8, dev, bs=1000):
    enc.eval()
    return torch.cat([enc(x_u8[i:i + bs].to(dev).float() / 255).float() for i in range(0, x_u8.size(0), bs)])


def cmd_mae(a):
    dev = get_device(a.device)
    d, ik, lk, x, y, recipe = get_images_labels(a.clean, a.img_key, a.label_key)
    if a.max_images:
        x = x[:a.max_images]
    eps = a.eps / 255
    torch.manual_seed(a.seed)
    xg = torch.from_numpy(x).to(dev)
    delta = init_noise(xg, eps, a.block, a.init)
    print(f"device {dev} ({gpu_name(dev)})  images {len(x)}  eps {a.eps}/255  epochs {a.epochs}  bs {a.bs}  "
          f"noise_steps {a.steps}  block {a.block}  init {a.init}  alpha {a.alpha_frac}*eps  momentum {a.momentum}",
          flush=True)
    t0 = time.time()
    model = run_mae(xg, a.epochs, a.bs, a.lr, dev, a.seed, delta=delta, eps=eps, steps=a.steps,
                    alpha_frac=a.alpha_frac, block=a.block, momentum=a.momentum,
                    log=lambda s: print(s, flush=True))
    q = (xg.float() + delta * 255).round().clamp(0, 255)
    q = torch.maximum(torch.minimum(q, xg.float() + a.eps), xg.float() - a.eps)
    poison = q.to(torch.uint8)
    dq = (poison.float() - xg.float()) / 255
    loss_clean, loss_poison = mae_mean_loss(model, xg, None, dev), mae_mean_loss(model, xg, dq, dev)
    minutes = (time.time() - t0) / 60
    poison_np = poison.cpu().numpy()
    rep = quality_report(x, poison_np, a.eps)
    print(json.dumps(rep, indent=2))
    print(f"MAE loss of the final model: on clean {loss_clean:.4f}   on poisoned {loss_poison:.4f}   "
          f"(poisoned should be clearly LOWER if the noise acts as a shortcut)", flush=True)
    if a.max_images:
        print("smoke test (--max-images): nothing saved")
        print(f"time {minutes:.1f} min for {len(x)} images x {a.epochs} epochs")
        return
    save_dataset(d, ik, recipe, poison_np, a.out,
                 dict(method="mae", eps_levels=a.eps, epochs=a.epochs, batch_size=a.bs, lr=a.lr,
                      noise_steps=a.steps, block=a.block, init=a.init, alpha_frac=a.alpha_frac,
                      momentum=a.momentum, seed=a.seed, image_key=ik, gpu=gpu_name(dev),
                      gpu_minutes=round(minutes, 1), loss_clean=loss_clean, loss_poisoned=loss_poison, **rep))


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


def cmd_validate(a):
    dev = get_device(a.device)
    _, _, _, x_train_data, _, _ = get_images_labels(a.data, a.img_key, a.label_key)       # data to TRAIN the encoder on
    _, _, _, x_clean, y_clean, _ = get_images_labels(a.clean, a.img_key, a.label_key)     # clean train images + labels (probe)
    _, _, _, x_test, y_test, _ = get_images_labels(a.test, a.img_key, a.label_key)
    assert y_clean is not None and y_test is not None, "need labels in the clean and test files (use --label-key)"
    if a.max_images:
        x_train_data, x_clean, y_clean = x_train_data[:a.max_images], x_clean[:a.max_images], y_clean[:a.max_images]
        x_test, y_test = x_test[:a.max_images], y_test[:a.max_images]
    print(f"device {dev} ({gpu_name(dev)})  training on {a.data}  epochs {a.epochs}  seed {a.seed}")
    t0 = time.time()
    xg = torch.from_numpy(x_train_data).to(dev)
    if a.method == "mae":
        net = run_mae(xg, a.epochs, a.bs, a.lr, dev, a.seed)
        ffun = lambda xx: features_mae(net.encoder, xx, dev)
    else:
        net = run_simclr(xg, a.epochs, a.bs, a.lr, a.temp, dev, a.seed)
        ffun = lambda xx: features(net.enc, xx, dev)
    minutes = (time.time() - t0) / 60
    ytr, yte = torch.from_numpy(y_clean).to(dev), torch.from_numpy(y_test).to(dev)
    ftr, fte = ffun(torch.from_numpy(x_clean)), ffun(torch.from_numpy(x_test))
    res = dict(method=a.method, data=os.path.basename(a.data), epochs=a.epochs, seed=a.seed, gpu_minutes=round(minutes, 1),
               linear_probe=linear_probe(ftr, ytr, fte, yte, dev), knn20=knn(ftr, ytr, fte, yte))
    torch.manual_seed(a.seed)
    rnd = ViTTiny().to(dev)
    f1, f2 = features(rnd, torch.from_numpy(x_clean), dev), features(rnd, torch.from_numpy(x_test), dev)
    res["untrained_linear_probe"] = linear_probe(f1, ytr, f2, yte, dev)
    print(json.dumps(res, indent=2))
    if a.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
        with open(a.out_json, "w") as f:
            json.dump(res, f, indent=2)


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

    s = sub.add_parser("simclr"); common(s)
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
    s.add_argument("--seed", type=int, default=0); s.set_defaults(f=cmd_simclr)

    s = sub.add_parser("validate"); common(s)
    s.add_argument("--data", required=True, help="dataset to TRAIN the encoder on (clean / random / poison)")
    s.add_argument("--clean", required=True, help="clean train file (images + labels for the probe)")
    s.add_argument("--test", required=True)
    s.add_argument("--epochs", type=int, default=30)
    s.add_argument("--bs", type=int, default=512)
    s.add_argument("--lr", type=float, default=5e-4)
    s.add_argument("--temp", type=float, default=0.5)
    s.add_argument("--max-images", type=int, default=0)
    s.add_argument("--method", choices=["simclr", "mae"], default="simclr", help="victim to train for the check")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out-json", default=None); s.set_defaults(f=cmd_validate)

    s = sub.add_parser("mae"); common(s)
    s.add_argument("--clean", required=True); s.add_argument("--out", required=True)
    s.add_argument("--eps", type=int, default=8)
    s.add_argument("--epochs", type=int, default=60)
    s.add_argument("--bs", type=int, default=256)
    s.add_argument("--lr", type=float, default=5e-4)
    s.add_argument("--steps", type=int, default=3, help="PGD steps on the noise after each model step")
    s.add_argument("--block", type=int, default=1)
    s.add_argument("--init", choices=["uniform", "sign", "tile"], default="tile")
    s.add_argument("--alpha-frac", type=float, default=0.5)
    s.add_argument("--momentum", type=float, default=0.9)
    s.add_argument("--max-images", type=int, default=0)
    s.add_argument("--seed", type=int, default=0); s.set_defaults(f=cmd_mae)

    s = sub.add_parser("em"); common(s)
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
    s.add_argument("--seed", type=int, default=0); s.set_defaults(f=cmd_em)

    s = sub.add_parser("sweep"); common(s)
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
    s.add_argument("--out-json", default=None); s.set_defaults(f=cmd_sweep)

    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
