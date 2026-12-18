#!/usr/bin/env python3
"""MAE-targeted poison: error-minimizing noise for the team's MAE (ViT-Tiny, mask 0.75, per-patch normalised target).
  python poison_mae.py --clean cifar10_clean.npz --out cifar10_poison_mae.npz --epochs 60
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


def main():
    s = p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    def common(s):
        s.add_argument("--img-key", default=None)
        s.add_argument("--label-key", default=None)
        s.add_argument("--device", default="auto")
    common(s)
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
    s.add_argument("--seed", type=int, default=0)
    cmd_mae(p.parse_args())


if __name__ == "__main__":
    main()
