"""Dataset format shared by the whole team.

Every training set (clean, random, poison_simclr, poison_mae, poison_ijepa, ...) is ONE .npz file:
    x : uint8, shape (N, 32, 32, 3)   -- already saved as 8-bit, so the 8/255 cap is checked on what is trained on
    y : int64, shape (N,)             -- labels (only used by the linear probe / sanity checks, never by SimCLR)
The clean CIFAR-10 test set is data/cifar10_test.npz in the same format.
"""
import os
import numpy as np
import torch

EPS_UINT8 = 8  # 8/255 L-inf budget


def load_npz(path):
    d = np.load(path)
    return d["x"], d["y"].astype(np.int64)


def save_npz(path, x, y):
    assert x.dtype == np.uint8 and x.ndim == 4 and x.shape[-1] == 3, (x.dtype, x.shape)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, x=x, y=y.astype(np.int64))


def to_gpu_tensor(x_uint8, device):
    """(N,32,32,3) uint8 numpy -> (N,3,32,32) uint8 tensor on device. Whole CIFAR-10 is ~150 MB, so it lives on the GPU
    and we never use a CPU DataLoader (the g2-standard-4 VM only has 4 vCPUs)."""
    return torch.from_numpy(x_uint8).permute(0, 3, 1, 2).contiguous().to(device)


def check_linf(x_clean, x_poison, eps=EPS_UINT8):
    diff = np.abs(x_clean.astype(np.int16) - x_poison.astype(np.int16))
    return int(diff.max())


def prepare_cifar10(root="data", subset=None, seed=0):
    """Download CIFAR-10 and write data/cifar10_clean.npz and data/cifar10_test.npz.
    subset=N keeps a class-balanced random N-image subset of train (for local smoke tests)."""
    import torchvision
    try:  # python.org macOS builds ship without root certs -> use certifi's bundle for the download
        import ssl
        import certifi
        ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    raw = os.path.join(root, "raw")
    tr = torchvision.datasets.CIFAR10(raw, train=True, download=True)
    te = torchvision.datasets.CIFAR10(raw, train=False, download=True)
    xtr, ytr = np.asarray(tr.data, dtype=np.uint8), np.asarray(tr.targets, dtype=np.int64)
    xte, yte = np.asarray(te.data, dtype=np.uint8), np.asarray(te.targets, dtype=np.int64)
    if subset:
        rng = np.random.default_rng(seed)
        idx = np.concatenate([rng.permutation(np.where(ytr == c)[0])[: subset // 10] for c in range(10)])
        xtr, ytr = xtr[idx], ytr[idx]
        tidx = rng.permutation(len(yte))[: max(subset // 5, 1000)]
        xte, yte = xte[tidx], yte[tidx]
    save_npz(os.path.join(root, "cifar10_clean.npz"), xtr, ytr)
    save_npz(os.path.join(root, "cifar10_test.npz"), xte, yte)
    return xtr, ytr


def make_random_noise(x_clean, eps=EPS_UINT8, seed=0):
    """Random-noise baseline at the same budget: i.i.d. uniform integer noise in [-eps, eps] per pixel, fixed per image."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(-eps, eps + 1, size=x_clean.shape, dtype=np.int16)
    return np.clip(x_clean.astype(np.int16) + noise, 0, 255).astype(np.uint8)
