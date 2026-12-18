"""Check that torchvision's CIFAR-10 train set holds the same images and labels as datasets/cifar10_clean.npz.

Usage (from the eval/ folder):  python check_same_images.py ../datasets/cifar10_clean.npz
"""
import hashlib
import sys

import numpy as np
import torchvision

npz = np.load(sys.argv[1] if len(sys.argv) > 1 else "../datasets/cifar10_clean.npz")
tv = torchvision.datasets.CIFAR10("/tmp/cifar_tv", train=True, download=True)
tx, ty = tv.data, np.array(tv.targets)
nx, ny = npz["x"], npz["y"]

print("shapes:", tx.shape, nx.shape, "| dtypes:", tx.dtype, nx.dtype)
if tx.shape == nx.shape and (tx == nx).all() and (ty == ny).all():
    print("IDENTICAL: same images, same labels, same order.")
else:
    key = lambda x, y: sorted(hashlib.md5(im.tobytes() + bytes([int(l)])).hexdigest() for im, l in zip(x, y))
    same = key(tx, ty) == key(nx, ny)
    print("SAME SET, DIFFERENT ORDER (fine for training)." if same else
          "DIFFERENT: the images or labels do not match. Retrain on the npz.")
