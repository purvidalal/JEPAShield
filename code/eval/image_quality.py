"""Image-quality check for a protected (noised/poisoned) CIFAR-10 copy vs. the clean one.

Reports, per dataset:
  * L-inf in 8-bit levels, max over all images and the share of images within the 8/255 cap.
    Measured on the SAVED uint8 arrays, i.e. after 8-bit rounding, as the plan requires.
  * PSNR (dB)         higher = less visible; computed per image, then averaged
  * SSIM              1.0 = identical structure; Gaussian 11x11, sigma 1.5 (Wang et al. 2004 settings)
  * LPIPS (AlexNet)   0 = perceptually identical; on a fixed random subset (default 5,000 images)

Usage
  python image_quality.py --clean datasets/cifar10_clean.npz --protected datasets/cifar10_random.npz [more.npz ...]
Writes image_quality.csv (one row per protected dataset, appends/updates by name).
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F

CAP = 8  # 8/255


def _gauss_window(size=11, sigma=1.5):
    g = torch.arange(size, dtype=torch.float64) - size // 2
    g = torch.exp(-g ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).float()
    return (g[:, None] @ g[None, :]).expand(3, 1, size, size).contiguous()


def ssim_per_image(a, b, win):
    """a, b: [N,3,H,W] in [0,1]. Returns per-image SSIM (mean over pixels and channels)."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    conv = lambda x: F.conv2d(x, win, groups=3)          # 'valid' window, like skimage
    mu_a, mu_b = conv(a), conv(b)
    s_aa = conv(a * a) - mu_a ** 2
    s_bb = conv(b * b) - mu_b ** 2
    s_ab = conv(a * b) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))
    return m.flatten(1).mean(1)


def measure(clean_x, prot_x, lpips_n=5000, batch=1000, seed=0):
    assert clean_x.shape == prot_x.shape and prot_x.dtype == np.uint8
    diff = np.abs(prot_x.astype(np.int16) - clean_x.astype(np.int16)).reshape(len(clean_x), -1).max(1)
    out = {"n_images": len(clean_x), "linf_max_levels": int(diff.max()),
           "share_within_cap": float((diff <= CAP).mean()), "linf_mean_levels": float(diff.mean())}

    win = _gauss_window()
    psnr, ssim = [], []
    for i in range(0, len(clean_x), batch):
        a = torch.from_numpy(clean_x[i:i + batch]).permute(0, 3, 1, 2).float() / 255
        b = torch.from_numpy(prot_x[i:i + batch]).permute(0, 3, 1, 2).float() / 255
        mse = ((a - b) ** 2).flatten(1).mean(1).clamp_min(1e-12)
        psnr.append(10 * torch.log10(1 / mse))
        ssim.append(ssim_per_image(a, b, win))
    psnr, ssim = torch.cat(psnr), torch.cat(ssim)
    out.update(psnr_mean=psnr.mean().item(), psnr_min=psnr.min().item(),
               ssim_mean=ssim.mean().item(), ssim_min=ssim.min().item())

    if lpips_n:
        import lpips
        net = lpips.LPIPS(net="alex", verbose=False).eval()
        idx = np.random.default_rng(seed).choice(len(clean_x), min(lpips_n, len(clean_x)), replace=False)
        vals = []
        with torch.no_grad():
            for i in range(0, len(idx), 250):
                j = idx[i:i + 250]
                a = torch.from_numpy(clean_x[j]).permute(0, 3, 1, 2).float() / 127.5 - 1
                b = torch.from_numpy(prot_x[j]).permute(0, 3, 1, 2).float() / 127.5 - 1
                vals.append(net(a, b).flatten())
        vals = torch.cat(vals)
        out.update(lpips_mean=vals.mean().item(), lpips_n=len(idx))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--protected", nargs="+", required=True)
    ap.add_argument("--out", default="image_quality.csv")
    ap.add_argument("--lpips_n", type=int, default=5000)
    args = ap.parse_args()

    clean = np.load(args.clean)["x"]
    rows = {}
    if os.path.exists(args.out):
        rows = {r["dataset"]: r for r in csv.DictReader(open(args.out))}
    for p in args.protected:
        name = os.path.basename(p).replace("cifar10_", "").replace(".npz", "")
        r = {"dataset": name, **measure(clean, np.load(p)["x"], lpips_n=args.lpips_n)}
        r["passes_8_255_cap"] = r["linf_max_levels"] <= CAP
        rows[name] = r
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    fields = list(next(iter(rows.values())).keys())
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows.values())


if __name__ == "__main__":
    main()
