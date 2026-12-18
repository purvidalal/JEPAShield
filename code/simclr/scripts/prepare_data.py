"""Download CIFAR-10 and write the clean, test and random-noise .npz files.

  python scripts/prepare_data.py                     # full CIFAR-10 (GCP)
  python scripts/prepare_data.py --subset 2000 --root data_smoke   # small local test
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from jshield.data import check_linf, make_random_noise, prepare_cifar10, save_npz  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--root", default="data")
p.add_argument("--subset", type=int, default=0)
a = p.parse_args()

x, y = prepare_cifar10(a.root, subset=a.subset or None)
xr = make_random_noise(x, seed=0)
save_npz(os.path.join(a.root, "cifar10_random.npz"), xr, y)
print(f"wrote {a.root}/cifar10_clean.npz {x.shape}, cifar10_test.npz, cifar10_random.npz (max |diff| = {check_linf(x, xr)}/255)")
