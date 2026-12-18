"""SimCLR-targeted unlearnable noise (my support piece for the noise loop).

Sample-wise contrastive error-minimizing noise ("min-min" against the NT-Xent/InfoNCE loss, as in He, Zha & Katabi 2023
and the unlearnable-examples recipe of Huang et al. 2021):

  repeat outer_iters times:
     1. train a SimCLR ViT-Tiny for --train_steps steps on the current poisoned images x + delta
     2. for every image, run --pgd_steps of signed-gradient DESCENT on delta to MINIMISE the SimCLR loss,
        with gradients taken THROUGH the random augmentations (expectation over transforms),
        then project to ||delta||_inf <= 8/255 and keep x + delta in [0, 1]
  stop early when the contrastive loss on poisoned data drops below --stop_loss

The noise is then quantised to uint8 and the 8/255 cap is re-checked on the SAVED images.
Resumable: state is written to <out>.state.pt after every outer iteration.

For Aniket's generic loop, the only SimCLR-specific piece needed is `simclr_objective(model, x)` below.

  python scripts/simclr_poison.py --clean_npz data/cifar10_clean.npz --out_npz data/cifar10_poison_simclr.npz
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from jshield.augment import simclr_augment  # noqa: E402
from jshield.data import EPS_UINT8, check_linf, load_npz, save_npz, to_gpu_tensor  # noqa: E402
from jshield.models import SimCLR, vit_tiny_cifar  # noqa: E402


def simclr_objective(model, x01):
    """SimCLR loss for a batch of images in [0,1]; differentiable w.r.t. x01 (through the augmentations)."""
    return model.loss(simclr_augment(x01), simclr_augment(x01))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clean_npz", default="data/cifar10_clean.npz")
    p.add_argument("--out_npz", default="data/cifar10_poison_simclr.npz")
    p.add_argument("--eps", type=int, default=EPS_UINT8, help="L-inf budget in /255 units")
    p.add_argument("--outer_iters", type=int, default=30)
    p.add_argument("--train_steps", type=int, default=100, help="encoder steps per outer iteration")
    p.add_argument("--pgd_steps", type=int, default=5, help="noise steps per image per outer iteration")
    p.add_argument("--pgd_alpha", type=float, default=0.8, help="PGD step size in /255 units")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--stop_loss", type=float, default=0.0, help="stop when mean poisoned loss < this (0 = never)")
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    a = p.parse_args()

    dev = torch.device(a.device if a.device != "auto" else
                       "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(a.seed)
    use_amp = dev.type == "cuda"
    eps, alpha = a.eps / 255.0, a.pgd_alpha / 255.0

    x_np, y_np = load_npz(a.clean_npz)
    x = to_gpu_tensor(x_np, dev).float() / 255.0
    n = x.shape[0]
    bs = min(a.batch, n)
    delta = torch.zeros_like(x)
    model = SimCLR(backbone=vit_tiny_cifar(depth=a.depth)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr * bs / 512, weight_decay=0.05)

    state_path = a.out_npz + ".state.pt"
    start, history = 0, []
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location=dev, weights_only=False)
        delta, start, history = st["delta"], st["iter"], st["history"]
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        print(f"[resume] outer iter {start}")

    def poisoned(idx):
        return (x[idx] + delta[idx]).clamp(0, 1)

    t_start = time.time()
    for it in range(start, a.outer_iters):
        # 1) encoder steps on poisoned data
        model.train()
        for p_ in model.parameters():
            p_.requires_grad_(True)
        tr_loss = 0.0
        for _ in range(a.train_steps):
            idx = torch.randint(0, n, (bs,), device=dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = simclr_objective(model, poisoned(idx))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tr_loss += loss.item()
        # 2) error-minimising noise update over the whole dataset
        for p_ in model.parameters():
            p_.requires_grad_(False)
        perm = torch.randperm(n, device=dev)
        pgd_loss, nb = 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if idx.numel() < 2:
                continue
            d = delta[idx].clone()
            for _ in range(a.pgd_steps):
                d.requires_grad_(True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    loss = simclr_objective(model, (x[idx] + d).clamp(0, 1))
                (g,) = torch.autograd.grad(loss, d)
                with torch.no_grad():
                    d = (d - alpha * g.sign()).clamp(-eps, eps)
                    d = (x[idx] + d).clamp(0, 1) - x[idx]
            delta[idx] = d.detach()
            pgd_loss += loss.item()
            nb += 1
        rec = {"iter": it + 1, "train_loss": tr_loss / a.train_steps, "noise_loss": pgd_loss / max(nb, 1),
               "minutes": round((time.time() - t_start) / 60, 1)}
        history.append(rec)
        print(json.dumps(rec), flush=True)
        torch.save({"delta": delta, "iter": it + 1, "history": history, "model": model.state_dict(),
                    "opt": opt.state_dict()}, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)
        if a.stop_loss and rec["noise_loss"] < a.stop_loss:
            print(f"[stop] noise loss {rec['noise_loss']:.3f} < {a.stop_loss}")
            break

    # quantise to 8-bit and enforce the cap on the saved images
    xp = (x + delta).clamp(0, 1).mul(255).round().to(torch.int16)
    x0 = to_gpu_tensor(x_np, dev).to(torch.int16)
    xp = torch.max(torch.min(xp, x0 + a.eps), x0 - a.eps).clamp(0, 255).to(torch.uint8)
    xp_np = xp.permute(0, 2, 3, 1).cpu().numpy()
    linf = check_linf(x_np, xp_np)
    assert linf <= a.eps, linf
    mse = np.mean((x_np.astype(np.float64) - xp_np.astype(np.float64)) ** 2)
    psnr = 10 * np.log10(255.0 ** 2 / max(mse, 1e-12))
    save_npz(a.out_npz, xp_np, y_np)
    with open(a.out_npz.replace(".npz", "_meta.json"), "w") as f:
        json.dump({"args": vars(a), "linf_uint8": linf, "psnr_db": round(float(psnr), 2), "history": history}, f, indent=2)
    print(f"wrote {a.out_npz}  max|diff|={linf}/255  PSNR={psnr:.1f} dB")


if __name__ == "__main__":
    main()
