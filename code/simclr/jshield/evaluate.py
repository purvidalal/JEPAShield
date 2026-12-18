"""Quick sanity evaluation of a frozen encoder (Purvi owns the official eval pipeline; this is for per-run sanity
and collapse checks so a broken run is caught on the VM, not after the grid finishes).

Linear probe: trained on CLEAN CIFAR-10 train features (labels), scored on the clean test set.
k-NN: weighted cosine k-NN (k=200, T=0.1) on the same features.
RankMe: effective rank of the test-feature matrix (Garrido et al., 2023). Very low => collapse.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def extract(encode_fn, x_uint8, batch=1024):
    feats = []
    for i in range(0, x_uint8.shape[0], batch):
        xb = x_uint8[i:i + batch].float() / 255.0
        feats.append(encode_fn(xb).float())
    return torch.cat(feats)


def linear_probe(ftr, ytr, fte, yte, epochs=100, lr=1e-3, wd=5e-6, batch=1024, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    mu, sd = ftr.mean(0, keepdim=True), ftr.std(0, keepdim=True) + 1e-6
    ftr, fte = (ftr - mu) / sd, (fte - mu) / sd
    clf = nn.Linear(ftr.shape[1], int(ytr.max()) + 1).to(ftr.device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = ftr.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g).to(ftr.device)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = F.cross_entropy(clf(ftr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        return (clf(fte).argmax(1) == yte).float().mean().item() * 100


@torch.no_grad()
def knn_acc(ftr, ytr, fte, yte, k=200, t=0.1, num_classes=10, batch=512):
    ftr, fte = F.normalize(ftr, dim=1), F.normalize(fte, dim=1)
    k = min(k, ftr.shape[0])
    correct = 0
    for i in range(0, fte.shape[0], batch):
        sim = fte[i:i + batch] @ ftr.t()
        w, idx = sim.topk(k, dim=1)
        w = (w / t).exp()
        votes = torch.zeros(sim.shape[0], num_classes, device=ftr.device)
        votes.scatter_add_(1, ytr[idx], w)
        correct += (votes.argmax(1) == yte[i:i + batch]).sum().item()
    return correct / fte.shape[0] * 100


@torch.no_grad()
def rankme(f, eps=1e-7):
    s = torch.linalg.svdvals(f.cpu().double())
    p = s / s.sum() + eps
    return float(torch.exp(-(p * p.log()).sum()))


def evaluate_encoder(encode_fn, xtr, ytr, xte, yte, probe_epochs=100):
    ftr, fte = extract(encode_fn, xtr), extract(encode_fn, xte)
    return {
        "linear_probe_acc": linear_probe(ftr, ytr, fte, yte, epochs=probe_epochs),
        "knn_acc": knn_acc(ftr, ytr, fte, yte),
        "rankme": rankme(fte),
        "feat_dim": ftr.shape[1],
    }
