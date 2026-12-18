"""I-JEPA with ViT-Tiny on CIFAR-10 (JEPA-Shield).

Clean run:     python ijepa.py --condition clean --seed 0
Poisoned run:  python ijepa.py --condition poison_simclr --seed 0 --train-file FILE.npz
Untrained:     python ijepa.py --condition untrained --seed 0 --epochs 0
"""
import argparse, copy, csv, json, math, os, random, subprocess, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID = 8  # 32x32 image, 4x4 patches
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


# ---------------- model ----------------
class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, dim * 3), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(a)
        return x + self.mlp(self.n2(x))


def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def sincos_pos(dim):
    """Fixed 2D sin-cos position embedding, shape (1, GRID*GRID, dim)."""
    y, x = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
    omega = 1.0 / 10000 ** (torch.arange(dim // 4) / (dim // 4))
    parts = []
    for c in (y, x):
        a = c.flatten()[:, None] * omega[None]
        parts += [a.sin(), a.cos()]
    return torch.cat(parts, 1)[None]


def gather(x, idx):
    return torch.gather(x, 1, idx[..., None].expand(-1, -1, x.shape[-1]))


class Encoder(nn.Module):
    def __init__(self, dim=192, depth=12, heads=3):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, 4, 4)
        self.register_buffer("pos", sincos_pos(dim))
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.apply(init_weights)

    def forward(self, imgs, keep=None):
        x = self.patch(imgs).flatten(2).transpose(1, 2) + self.pos
        if keep is not None:  # context encoder only sees these patches
            x = gather(x, keep)
        for b in self.blocks:
            x = b(x)
        return self.norm(x)


class Predictor(nn.Module):
    def __init__(self, enc_dim=192, dim=96, depth=4, heads=3):
        super().__init__()
        self.inp, self.out = nn.Linear(enc_dim, dim), nn.Linear(dim, enc_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_buffer("pos", sincos_pos(dim))
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.apply(init_weights)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(self, ctx, keep, target):
        B = ctx.shape[0]
        pos = self.pos.expand(B, -1, -1)
        c = self.inp(ctx) + gather(pos, keep)
        q = self.mask_token + gather(pos, target)  # "predict what is HERE"
        x = torch.cat([c, q], 1)
        for b in self.blocks:
            x = b(x)
        return self.out(self.norm(x[:, c.shape[1]:]))


# ---------------- masking ----------------
def block_size(scale, ratio):
    area = random.uniform(*scale) * GRID * GRID
    ar = random.uniform(*ratio)
    h = min(GRID - 1, max(1, round(math.sqrt(area * ar))))
    w = min(GRID - 1, max(1, round(math.sqrt(area / ar))))
    return h, w


def place_block(B, h, w, device):
    """Boolean (B, 64) mask of an h x w block at a random position per image."""
    top = torch.randint(0, GRID - h + 1, (B, 1, 1), device=device)
    left = torch.randint(0, GRID - w + 1, (B, 1, 1), device=device)
    r = torch.arange(GRID, device=device).view(1, GRID, 1)
    c = torch.arange(GRID, device=device).view(1, 1, GRID)
    return ((r >= top) & (r < top + h) & (c >= left) & (c < left + w)).flatten(1)


def sample_masks(B, device, n_targets=4):
    h, w = block_size((0.15, 0.2), (0.75, 1.5))
    targets = [place_block(B, h, w, device) for _ in range(n_targets)]
    ch, cw = block_size((0.85, 1.0), (1.0, 1.0))
    ctx = place_block(B, ch, cw, device)
    for t in targets:
        ctx = ctx & ~t  # context never overlaps a target
    # every image in a batch must keep the same number of context patches
    n_ctx = max(1, int(ctx.sum(1).min()))
    keep = (ctx.float() + torch.rand(B, GRID * GRID, device=device)).topk(n_ctx, 1).indices
    tgt = [t.float().topk(h * w, 1).indices for t in targets]
    return keep, tgt


# ---------------- data ----------------
def load_cifar(root, train):
    """Clean CIFAR-10 without torchvision (same files and order torchvision uses)."""
    import pickle, tarfile, urllib.request
    d = os.path.join(root, "cifar-10-batches-py")
    if not os.path.isdir(d):
        os.makedirs(root, exist_ok=True)
        tgz = os.path.join(root, "cifar-10-python.tar.gz")
        if not os.path.exists(tgz):
            urllib.request.urlretrieve("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", tgz)
        with tarfile.open(tgz) as t:
            t.extractall(root)
    files = [f"data_batch_{i}" for i in range(1, 6)] if train else ["test_batch"]
    xs, ys = [], []
    for f in files:
        with open(os.path.join(d, f), "rb") as fh:
            b = pickle.load(fh, encoding="latin1")
        xs.append(b["data"]); ys += b["labels"]
    x = np.concatenate(xs).reshape(-1, 3, 32, 32)
    return torch.from_numpy(x), torch.tensor(ys)


def load_file(path):
    """.npz or .pt holding images (uint8, N x 32 x 32 x 3 or N x 3 x 32 x 32) and labels."""
    d = np.load(path) if path.endswith(".npz") else torch.load(path, map_location="cpu", weights_only=True)
    keys = list(d.files) if hasattr(d, "files") else list(d.keys())
    xk = "images" if "images" in keys else next(k for k in keys if np.asarray(d[k]).ndim == 4)
    yk = "labels" if "labels" in keys else next(k for k in keys if np.asarray(d[k]).ndim == 1)
    print(f"load_file: images <- '{xk}', labels <- '{yk}'")
    x, y = torch.as_tensor(np.asarray(d[xk])), torch.as_tensor(np.asarray(d[yk])).long()
    if x.shape[-1] == 3:
        x = x.permute(0, 3, 1, 2)
    assert x.dtype == torch.uint8, f"expected uint8 images, got {x.dtype}"
    assert x.shape[1:] == (3, 32, 32) and len(x) == len(y), f"bad shapes {x.shape} {y.shape}"
    return x.contiguous(), y


def fake_data(n):
    return torch.randint(0, 256, (n, 3, 32, 32), dtype=torch.uint8), torch.randint(0, 10, (n,))


def normalize(x):
    m = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x.float() / 255 - m) / s


def augment(x):
    """Random crop (4px reflect padding) and horizontal flip, on the GPU."""
    B = x.shape[0]
    p = F.pad(x.float(), (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (B, 2), device=x.device)
    r = torch.arange(32, device=x.device)
    rows, cols = i[:, 0, None] + r, i[:, 1, None] + r
    b = torch.arange(B, device=x.device)[:, None, None]
    out = p[b, :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)
    flip = torch.rand(B, device=x.device) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(-1), out)


# ---------------- evaluation ----------------
@torch.no_grad()
def features(enc, x, device):
    enc.eval()
    return torch.cat([enc(normalize(b.to(device))).mean(1) for b in x.split(1000)])


@torch.no_grad()
def rankme(z):
    s = torch.linalg.svdvals(z.float().cpu())
    p = s / s.sum() + 1e-7
    return float(torch.exp(-(p * p.log()).sum()))


def linear_probe(ztr, ytr, zte, yte, epochs=100):
    mu, sd = ztr.mean(0), ztr.std(0) + 1e-6
    ztr, zte = (ztr - mu) / sd, (zte - mu) / sd
    clf = nn.Linear(ztr.shape[1], 10).to(ztr.device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        for i in torch.randperm(len(ztr), device=ztr.device).split(512):
            opt.zero_grad()
            F.cross_entropy(clf(ztr[i]), ytr[i]).backward()
            opt.step()
        sch.step()
    with torch.no_grad():
        return float((clf(zte).argmax(1) == yte).float().mean()) * 100


@torch.no_grad()
def knn(ztr, ytr, zte, yte, k=200, t=0.1):
    ztr, zte = F.normalize(ztr, dim=1), F.normalize(zte, dim=1)
    correct = 0
    for z, y in zip(zte.split(500), yte.split(500)):
        sim, idx = (z @ ztr.T).topk(min(k, len(ztr)), 1)
        votes = torch.zeros(len(z), 10, device=z.device)
        votes.scatter_add_(1, ytr[idx], (sim / t).exp())
        correct += int((votes.argmax(1) == y).sum())
    return 100 * correct / len(yte)


# ---------------- bucket ----------------
def gcs(src, dst):
    r = subprocess.run(["gcloud", "storage", "cp", src, dst], capture_output=True, text=True)
    if r.returncode:
        print("WARNING: bucket copy failed:", r.stderr.strip()[-300:])
    return r.returncode == 0


# ---------------- training ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, help="clean, random, poison_simclr, poison_mae, poison_ijepa, untrained")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-file", help="poisoned/noisy training set; omit for clean CIFAR-10")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out", default="./runs")
    ap.add_argument("--bucket", help="e.g. gs://jepashield-data/results/ijepa")
    ap.add_argument("--subset", type=int, default=0, help="smoke test: use only N training images")
    ap.add_argument("--fake", action="store_true", help="random data, code test only")
    a = ap.parse_args()

    if a.condition not in ("clean", "untrained") and not (a.train_file or a.fake):
        ap.error("this condition needs --train-file, otherwise it would silently train on clean data")

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dict(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda")

    name = f"ijepa_{a.condition}_seed{a.seed}" + (f"_subset{a.subset}" if a.subset else "")
    run = os.path.join(a.out, name)
    os.makedirs(run, exist_ok=True)
    ckpt = os.path.join(run, "ckpt.pt")
    remote = f"{a.bucket.rstrip('/')}/{name}" if a.bucket else None
    if remote and not os.path.exists(ckpt):
        subprocess.run(["gcloud", "storage", "cp", f"{remote}/ckpt.pt", ckpt], capture_output=True)

    # probe train/test are ALWAYS clean CIFAR-10; only encoder training data changes
    if a.fake:
        clean_x, clean_y = fake_data(1024); test_x, test_y = fake_data(256)
    else:
        clean_x, clean_y = load_cifar(a.data_root, True); test_x, test_y = load_cifar(a.data_root, False)
    train_x = load_file(a.train_file)[0] if a.train_file else clean_x
    if a.subset:
        train_x = train_x[:a.subset]
    train_x = train_x.to(device)

    enc, pred = Encoder().to(device), Predictor().to(device)
    target = copy.deepcopy(enc).requires_grad_(False)
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.05)
    steps = max(1, len(train_x) // a.batch)
    total, warm = a.epochs * steps, min(10, a.epochs // 10) * steps
    start, seconds = 0, 0.0

    if os.path.exists(ckpt):
        s = torch.load(ckpt, map_location=device, weights_only=True)
        enc.load_state_dict(s["encoder"]); pred.load_state_dict(s["predictor"])
        target.load_state_dict(s["target_encoder"]); opt.load_state_dict(s["optimizer"])
        start, seconds = s["epoch"], s["seconds"]
        print(f"resumed from epoch {start}")

    def save(epoch):
        torch.save(dict(encoder=enc.state_dict(), predictor=pred.state_dict(),
                        target_encoder=target.state_dict(), optimizer=opt.state_dict(),
                        epoch=epoch, seconds=seconds, args=vars(a)), ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
        if remote:
            gcs(ckpt, f"{remote}/ckpt.pt")

    last_save = time.time()
    for epoch in range(start, a.epochs):
        t0 = time.time()
        enc.train(); pred.train()
        perm = torch.randperm(len(train_x), device=device)
        losses = []
        for i in range(steps):
            step = epoch * steps + i
            if step < warm:
                lr = a.lr * (step + 1) / warm
            else:
                lr = a.lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g in opt.param_groups:
                g["lr"] = lr
            x = normalize(augment(train_x[perm[i * a.batch:(i + 1) * a.batch]]))
            keep, tgts = sample_masks(len(x), device)
            with torch.autocast(**amp):
                with torch.no_grad():
                    h = target(x)
                    h = F.layer_norm(h, h.shape[-1:])
                ctx = enc(x, keep)
                loss = sum(F.smooth_l1_loss(pred(ctx, keep, t), gather(h, t)) for t in tgts) / len(tgts)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
            with torch.no_grad():  # EMA update, momentum 0.996 -> 1.0
                m = 1 - 0.004 * (1 - step / total)
                for pt, pc in zip(target.parameters(), enc.parameters()):
                    pt.lerp_(pc, 1 - m)
            losses.append(loss.detach())
        mean_loss = float(torch.stack(losses).mean())
        dt = time.time() - t0
        seconds += dt
        msg = dict(epoch=epoch + 1, loss=round(mean_loss, 4), sec=round(dt, 1))
        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch + 1 == a.epochs:
            z = features(target, test_x[:2048], device).float()
            msg["rankme"] = round(rankme(z), 1)
            msg["feat_std"] = round(float(F.normalize(z, dim=1).std(0).mean()), 4)  # ~0 means collapse
        print(msg, flush=True)
        with open(os.path.join(run, "log.jsonl"), "a") as f:
            f.write(json.dumps(msg) + "\n")
        if time.time() - last_save > 600 or epoch + 1 == a.epochs:
            save(epoch + 1)
            last_save = time.time()
    if a.epochs == 0:
        save(0)

    ztr, zte = features(target, clean_x, device).float(), features(target, test_x, device).float()
    ytr, yte = clean_y.to(device), test_y.to(device)
    result = dict(method="ijepa", condition=a.condition, seed=a.seed, epochs=a.epochs,
                  linear_probe=round(linear_probe(ztr, ytr, zte, yte), 2),
                  knn=round(knn(ztr, ytr, zte, yte), 2),
                  rankme=round(rankme(zte), 2),
                  gpu_hours=round(seconds / 3600, 3),
                  gpu=torch.cuda.get_device_name() if device == "cuda" else "cpu")
    print("RESULT", result)
    with open(os.path.join(run, "result.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=result.keys()); w.writeheader(); w.writerow(result)
    if remote:
        for fn in ("result.csv", "log.jsonl"):
            if os.path.exists(os.path.join(run, fn)):
                gcs(os.path.join(run, fn), f"{remote}/{fn}")


if __name__ == "__main__":
    main()
