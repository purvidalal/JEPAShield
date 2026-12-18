"""Train a SimCLR ViT-Tiny encoder from scratch on one (clean / random / poisoned) CIFAR-10 .npz, then run a sanity eval.

Spot-VM safe: writes <out_dir>/ckpt.pt every --ckpt_minutes (default 10) and resumes from it automatically.
Outputs in <out_dir>/:
  encoder.pt     {"encoder": backbone state_dict, method, dataset, seed, epochs, config} (team format, for Purvi)
  results.json   config + linear probe / k-NN / RankMe + timing
  log.csv        per-epoch loss, lr, seconds

Example (GCP):
  python scripts/train_simclr.py --train_npz data/cifar10_poison_mae.npz --seed 1 --out_dir runs/simclr/poison_mae_s1
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from jshield.augment import simclr_augment  # noqa: E402
from jshield.data import load_npz, to_gpu_tensor  # noqa: E402
from jshield.evaluate import evaluate_encoder  # noqa: E402
from jshield.models import HAVE_LIGHTLY, SimCLR  # noqa: E402


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_npz", required=True, help="training set the encoder learns from (may be poisoned)")
    p.add_argument("--clean_npz", default="data/cifar10_clean.npz", help="clean train set, used ONLY to fit the linear probe")
    p.add_argument("--test_npz", default="data/cifar10_test.npz")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=200, help="same for every condition => equal GPU time")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3, help="AdamW lr at batch 512 (scaled linearly with batch)")
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=10, help="warmup epochs")
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--ckpt_minutes", type=float, default=10)
    p.add_argument("--max_minutes", type=float, default=0, help="safety stop (0 = off); run is resumable afterwards")
    p.add_argument("--probe_epochs", type=int, default=100)
    p.add_argument("--depth", type=int, default=12, help="ViT depth; keep 12 for real runs")
    p.add_argument("--compile", action="store_true", help="torch.compile the model (CUDA only)")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def lr_at(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * prog))


def save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    a = get_args()
    os.makedirs(a.out_dir, exist_ok=True)
    if os.path.exists(os.path.join(a.out_dir, "results.json")):
        print(f"[skip] {a.out_dir} already finished")
        return
    dev = pick_device(a.device)
    set_seed(a.seed)
    use_amp = dev.type == "cuda"
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    xtr_np, _ = load_npz(a.train_npz)
    xtr = to_gpu_tensor(xtr_np, dev)
    n = xtr.shape[0]
    bs = min(a.batch, n)
    steps_per_epoch = n // bs
    total_steps = a.epochs * steps_per_epoch
    warmup_steps = a.warmup * steps_per_epoch
    base_lr = a.lr * bs / 512

    from jshield.models import vit_tiny_cifar
    model = SimCLR(backbone=vit_tiny_cifar(depth=a.depth), temperature=a.temperature).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=a.wd)
    fwd_model = torch.compile(model) if (a.compile and dev.type == "cuda") else model

    ckpt_path = os.path.join(a.out_dir, "ckpt.pt")
    start_epoch, gpu_seconds = 0, 0.0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch, gpu_seconds = ck["epoch"], ck["gpu_seconds"]
        torch.set_rng_state(ck["rng_cpu"].cpu())  # map_location moved it to the GPU; RNG state must be a CPU ByteTensor
        if dev.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        print(f"[resume] epoch {start_epoch}, {gpu_seconds/60:.1f} min already trained")

    def checkpoint(epoch):
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch, "gpu_seconds": gpu_seconds,
                     "rng_cpu": torch.get_rng_state(),
                     "rng_cuda": torch.cuda.get_rng_state() if dev.type == "cuda" else None,
                     "args": vars(a)}, ckpt_path)

    print(f"device={dev} amp={use_amp} lightly={HAVE_LIGHTLY} n={n} batch={bs} epochs={a.epochs} "
          f"steps/epoch={steps_per_epoch} lr={base_lr:.2e}")
    log_path = os.path.join(a.out_dir, "log.csv")
    new_log = not os.path.exists(log_path)
    logf = open(log_path, "a", newline="")
    logw = csv.writer(logf)
    if new_log:
        logw.writerow(["epoch", "loss", "lr", "epoch_seconds", "total_minutes"])

    last_ckpt = time.time()
    session_start = time.time()
    model.train()
    for epoch in range(start_epoch, a.epochs):
        t0 = time.time()
        perm = torch.randperm(n, device=dev)
        tot, cnt = torch.zeros((), device=dev), 0
        for i in range(steps_per_epoch):
            step = epoch * steps_per_epoch + i
            lr = lr_at(step, total_steps, warmup_steps, base_lr)
            for g in opt.param_groups:
                g["lr"] = lr
            x = xtr[perm[i * bs:(i + 1) * bs]].float() / 255.0
            v0, v1 = simclr_augment(x), simclr_augment(x)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = fwd_model.loss(v0, v1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.detach()
            cnt += 1
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ep_sec = time.time() - t0
        gpu_seconds += ep_sec
        mean_loss = (tot / cnt).item()
        if not math.isfinite(mean_loss):
            raise RuntimeError(f"loss is {mean_loss} at epoch {epoch}; lower --lr")
        logw.writerow([epoch + 1, f"{mean_loss:.4f}", f"{lr:.2e}", f"{ep_sec:.1f}", f"{gpu_seconds/60:.1f}"])
        logf.flush()
        print(f"epoch {epoch+1:4d}/{a.epochs} loss {mean_loss:.4f} lr {lr:.2e} {ep_sec:.1f}s/epoch "
              f"(eta {(a.epochs-epoch-1)*ep_sec/60:.0f} min)", flush=True)
        if time.time() - last_ckpt > a.ckpt_minutes * 60:
            checkpoint(epoch + 1)
            last_ckpt = time.time()
        if a.max_minutes and (time.time() - session_start) > a.max_minutes * 60:
            checkpoint(epoch + 1)
            print("[stop] --max_minutes reached; rerun the same command to resume")
            return
    checkpoint(a.epochs)
    logf.close()

    # ---- sanity evaluation on frozen features ----
    model.eval()
    # team checkpoint format: encoder weights + method, dataset condition, seed, epochs, model config
    torch.save({"encoder": model.backbone.state_dict(), "method": "simclr",
                "dataset": os.path.basename(a.train_npz).replace("cifar10_", "").replace(".npz", ""),
                "seed": a.seed, "epochs": a.epochs,
                "config": {"img_size": 32, "patch_size": 4, "embed_dim": 192, "depth": a.depth, "num_heads": 3,
                           "mlp_ratio": 4, "global_pool": "avg"}},
               os.path.join(a.out_dir, "encoder.pt"))
    xc, yc = load_npz(a.clean_npz)
    xte, yte = load_npz(a.test_npz)
    t_ev = time.time()

    def encode(xb):  # bf16 only for feature extraction; the probe itself trains in fp32
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            return model.features(xb)

    metrics = evaluate_encoder(encode, to_gpu_tensor(xc, dev), torch.from_numpy(yc).to(dev),
                               to_gpu_tensor(xte, dev), torch.from_numpy(yte).to(dev), probe_epochs=a.probe_epochs)
    res = {"method": "simclr", "train_npz": os.path.basename(a.train_npz), "seed": a.seed, **metrics,
           "train_gpu_minutes": round(gpu_seconds / 60, 2), "eval_minutes": round((time.time() - t_ev) / 60, 2),
           "final_loss": mean_loss if a.epochs > start_epoch else None,
           "device": str(dev), "torch": torch.__version__, "lightly": HAVE_LIGHTLY, "args": vars(a)}
    with open(os.path.join(a.out_dir, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: res[k] for k in ["train_npz", "seed", "linear_probe_acc", "knn_acc", "rankme",
                                          "train_gpu_minutes"]}, indent=2))
    os.remove(ckpt_path)  # optimizer state no longer needed; encoder.pt is kept


if __name__ == "__main__":
    main()
