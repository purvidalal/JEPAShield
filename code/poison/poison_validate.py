#!/usr/bin/env python3
"""Check a dataset: train a victim (SimCLR, MAE or I-JEPA) on it, then linear-probe + kNN on CLEAN images.
  python poison_validate.py --data cifar10_poison_mae.npz --clean cifar10_clean.npz --test cifar10_test.npz --method mae --epochs 30 --bs 256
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
from poison_simclr import ViTTiny, run_simclr, features
from poison_mae import run_mae, features_mae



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
    elif a.method == "ijepa":
        from poison_ijepa import run_ijepa, features_ijepa      # needs ijepa.py next to the scripts
        _, _, tgt = run_ijepa(xg, a.epochs, a.bs, a.lr, dev, a.seed)
        ffun = lambda xx: features_ijepa(tgt, xx, dev)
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



def main():
    s = p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    def common(s):
        s.add_argument("--img-key", default=None)
        s.add_argument("--label-key", default=None)
        s.add_argument("--device", default="auto")
    common(s)
    s.add_argument("--data", required=True, help="dataset to TRAIN the encoder on (clean / random / poison)")
    s.add_argument("--clean", required=True, help="clean train file (images + labels for the probe)")
    s.add_argument("--test", required=True)
    s.add_argument("--epochs", type=int, default=30)
    s.add_argument("--bs", type=int, default=512)
    s.add_argument("--lr", type=float, default=5e-4)
    s.add_argument("--temp", type=float, default=0.5)
    s.add_argument("--max-images", type=int, default=0)
    s.add_argument("--method", choices=["simclr", "mae", "ijepa"], default="simclr", help="victim to train for the check")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out-json", default=None)
    cmd_validate(p.parse_args())


if __name__ == "__main__":
    main()
