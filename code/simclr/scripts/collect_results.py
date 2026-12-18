"""Summarise runs/**/results.json into a table (mean ± std over seeds) and runs_summary.csv.

  python scripts/collect_results.py runs/simclr
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "runs"
rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(root, "**", "results.json"), recursive=True))]
if not rows:
    sys.exit(f"no results.json under {root}")

groups = defaultdict(list)
for r in rows:
    groups[(r["method"], r["train_npz"])].append(r)

clean = {m: np.mean([r["linear_probe_acc"] for r in g]) for (m, ds), g in groups.items() if "clean" in ds}
out = []
print(f"{'method':8s} {'train set':30s} {'n':>2s} {'probe acc':>14s} {'drop vs clean':>14s} {'kNN acc':>14s} {'RankMe':>8s}")
for (m, ds), g in sorted(groups.items()):
    acc = np.array([r["linear_probe_acc"] for r in g])
    knn = np.array([r["knn_acc"] for r in g])
    rk = np.mean([r["rankme"] for r in g])
    drop = clean[m] - acc.mean() if m in clean else float("nan")
    print(f"{m:8s} {ds:30s} {len(g):2d} {acc.mean():7.2f} ± {acc.std():4.2f} {drop:14.2f} "
          f"{knn.mean():7.2f} ± {knn.std():4.2f} {rk:8.1f}")
    out.append({"method": m, "train_npz": ds, "seeds": len(g), "probe_mean": acc.mean(), "probe_std": acc.std(),
                "drop_vs_clean": drop, "knn_mean": knn.mean(), "knn_std": knn.std(), "rankme": rk})
path = os.path.join(root, "runs_summary.csv")
with open(path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
    w.writeheader()
    w.writerows(out)
print(f"\nwrote {path}")
