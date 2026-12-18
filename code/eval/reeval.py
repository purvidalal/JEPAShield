"""Official JEPA-Shield evaluation: re-score every trained encoder the same way.

Every encoder (any method, any training dataset) is frozen and scored on the
UNMODIFIED CIFAR-10 data with the team's own metric code (team_evaluate.py):
  * linear probe top-1 (trained on clean train features, tested on clean test)
  * weighted k-NN top-1 (k=200, T=0.1)
  * RankMe of the test features (collapse check)

Usage
  python reeval.py --root ~/jepashield-data --out eval_results.csv
Runs that are already in the output CSV are skipped, so you can re-run it after
teammates upload new runs and only the new ones get scored.

Options
  --only simclr/clean_s0 ...   score just these runs (substring match on the checkpoint path)
  --use_reported               don't recompute; copy each teammate's own numbers from results.json /
                               result.csv (marked scored_by=teammate). Useful on a laptop CPU, where a full
                               re-score takes ~8 min per encoder (seconds on the L4).
"""
import argparse
import csv
import glob
import os
import re
import time

import numpy as np
import torch

from encoders import load_encoder
from team_evaluate import evaluate_encoder

FIELDS = ["method", "train_set", "seed", "linear_probe", "knn", "rankme", "epochs_completed",
          "train_gpu_minutes", "gpu", "source_probe", "scored_by", "checkpoint"]


def find_checkpoints(root):
    """Yield (method, train_set, seed, ckpt_path, run_dir) for every run under root."""
    # Every run folder runs/<method>/<set>_s<seed>/ that has an encoder.pt or a results.json.
    # (The old 100-epoch I-JEPA runs in results/ijepa/ were superseded by the 60-min re-runs in runs/ijepa/.)
    dirs = {os.path.dirname(p) for pat in ("encoder.pt", "results.json")
            for p in glob.glob(os.path.join(root, "runs", "*", "*", pat))}
    for d in sorted(dirs):
        m = re.match(r"(.+)_s(\d+)$", os.path.basename(d))
        if not m:
            continue
        yield os.path.basename(os.path.dirname(d)), m.group(1), int(m.group(2)), os.path.join(d, "encoder.pt"), d


def run_metadata(run_dir):
    """Teammate's own record of the run: GPU minutes, GPU type, epochs done, probe / k-NN / RankMe."""
    import json
    j = os.path.join(run_dir, "results.json")
    if os.path.exists(j):
        r = json.load(open(j))
        epochs = None
        log = os.path.join(run_dir, "log.csv")
        if os.path.exists(log):
            rows = list(csv.DictReader(open(log)))
            epochs = int(rows[-1]["epoch"]) if rows and "epoch" in rows[-1] else None
        return {"gpu_min": r.get("train_gpu_minutes") or r.get("gpu_minutes") or (r.get("gpu_hours") or 0) * 60 or None,
                "gpu": r.get("gpu") or "L4", "epochs": epochs or r.get("epochs_completed") or r.get("epochs"),
                "probe": r.get("linear_probe_acc", r.get("linear_probe")), "knn": r.get("knn_acc", r.get("knn")),
                "rankme": r.get("rankme")}
    c = os.path.join(run_dir, "result.csv")
    if os.path.exists(c):
        r = next(csv.DictReader(open(c)))
        return {"gpu_min": float(r["gpu_hours"]) * 60, "gpu": r.get("gpu"), "epochs": int(r["epochs"]),
                "probe": float(r["linear_probe"]), "knn": float(r["knn"]), "rankme": float(r["rankme"])}
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="eval_results.csv")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--use_reported", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    done = set()
    if os.path.exists(args.out):
        done = {(r["method"], r["train_set"], r["seed"]) for r in csv.DictReader(open(args.out))}
    else:
        with open(args.out, "w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()

    if not args.use_reported:
        tr = np.load(os.path.join(args.root, "datasets", "cifar10_clean.npz"))
        te = np.load(os.path.join(args.root, "datasets", "cifar10_test.npz"))
        xtr, ytr = torch.from_numpy(tr["x"]).to(args.device), torch.from_numpy(tr["y"]).long().to(args.device)
        xte, yte = torch.from_numpy(te["x"]).to(args.device), torch.from_numpy(te["y"]).long().to(args.device)

    for method, train_set, seed, path, run_dir in find_checkpoints(args.root):
        if (method, train_set, str(seed)) in done:
            continue
        if args.only and not any(o in path for o in args.only):
            continue
        t0 = time.time()
        meta = run_metadata(run_dir)
        if args.use_reported:
            res = {"linear_probe_acc": meta["probe"], "knn_acc": meta["knn"], "rankme": meta["rankme"]}
            epochs = meta.get("epochs")
        else:
            encode_fn, info = load_encoder(path, device=args.device)
            res = evaluate_encoder(encode_fn, xtr, ytr, xte, yte, probe_epochs=100)
            epochs = meta.get("epochs") or info.get("epochs_completed")
        row = {"method": method, "train_set": train_set, "seed": seed,
               "linear_probe": round(res["linear_probe_acc"], 2), "knn": round(res["knn_acc"], 2),
               "rankme": round(res["rankme"], 1), "epochs_completed": epochs,
               "train_gpu_minutes": meta.get("gpu_min"), "gpu": meta.get("gpu"), "source_probe": meta.get("probe"),
               "scored_by": "teammate" if args.use_reported else "official_reeval",
               "checkpoint": os.path.relpath(path, args.root)}
        with open(args.out, "a", newline="") as f:
            csv.DictWriter(f, FIELDS).writerow(row)
        print(f"{method:6s} {train_set:14s} s{seed}  probe {row['linear_probe']:.2f} (theirs {meta.get("probe")})"
              f"  knn {row['knn']:.2f}  rankme {row['rankme']}  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
