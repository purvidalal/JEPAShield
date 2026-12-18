"""Turn eval_results.csv into the JEPA-Shield results: accuracy table, drop grid, transfer scores, costs.

Definitions (proposal, sections 4 and 6)
  acc(P -> S)   linear-probe top-1 of an encoder trained with method S on training set P
  Δ(P -> S)     acc(clean -> S) - acc(P -> S), paired by seed, reported as mean ± std over seeds
  T(P -> S)     Δ(P -> S) / Δ(S -> S)  - near 1: noise built for P hurts S as much as S's own noise; near 0: no transfer
  Counts as transfer   Δ(P -> S) - Δ(random -> S) >= 5 points AND >= 2 seed std  (std of acc(P -> S) and acc(random -> S), larger one)
  Valid grid           every diagonal cell (S's own poison) must show a drop that beats random by the same rule

Training-set names: 'clean', 'random', '<target>_poison' (target = simclr / mae / ijepa), 'supervised_ue',
plus cleanup variants '<set>_jpeg10', '<set>_blur', '<set>_resize16'. Any name containing a method name is
read as noise built against that method.

Usage
  python aggregate.py --eval eval_results.csv --outdir report/
"""
import argparse
import math
import os
import re

import numpy as np
import pandas as pd

METHODS = ["simclr", "mae", "ijepa"]
LABEL = {"simclr": "SimCLR", "mae": "MAE", "ijepa": "I-JEPA"}
CLEANUPS = ("jpeg10", "blur", "resize16")
L4_ON_DEMAND, L4_SPOT = 0.71, 0.29      # $/hour, GCP g2-standard-4 (proposal section 7)
BUDGET_CAP = 150.0


def poison_target(train_set):
    for m in METHODS:
        if re.search(rf"(^|_){m}(_|$)", train_set):
            return m
    return None


def fmt(m, s):
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "—"
    return f"{m:.2f} ± {s:.2f}" if s == s and s is not None else f"{m:.2f}"


def cell_stats(df, method, train_set, metric="linear_probe"):
    d = df[(df.method == method) & (df.train_set == train_set)].set_index("seed")[metric]
    return d


def drop(df, method, train_set, metric="linear_probe"):
    """Δ paired by seed; falls back to unpaired difference of means if seeds don't line up."""
    clean, p = cell_stats(df, method, "clean", metric), cell_stats(df, method, train_set, metric)
    if clean.empty or p.empty:
        return None
    common = clean.index.intersection(p.index)
    if len(common) >= 2:
        d = clean[common] - p[common]
        return {"mean": d.mean(), "std": d.std(ddof=1), "n": len(common), "p_std": p.std(ddof=1)}
    return {"mean": clean.mean() - p.mean(), "std": float("nan"), "n": min(len(clean), len(p)),
            "p_std": p.std(ddof=1) if len(p) > 1 else float("nan")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="eval_results.csv")
    ap.add_argument("--outdir", default="report")
    ap.add_argument("--root", default=None, help="data folder; adds poison-generation GPU time from datasets/*.meta.json")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.eval)
    df["seed"] = df["seed"].astype(int)
    main_sets = [s for s in df.train_set.unique() if not s.endswith(CLEANUPS)]
    rank = lambda s: (METHODS.index(poison_target(s)) if poison_target(s) else len(METHODS), s)
    order = ["clean", "random"] + sorted((s for s in main_sets if s not in ("clean", "random")), key=rank)
    md = []

    # ---------------------------------------------------------------- 1. accuracy table
    acc = (df[df.train_set.isin(order)].groupby(["method", "train_set"])
           .agg(n=("seed", "count"), probe=("linear_probe", "mean"), probe_std=("linear_probe", "std"),
                knn=("knn", "mean"), knn_std=("knn", "std"), rankme=("rankme", "mean"),
                rankme_min=("rankme", "min"), their_probe=("source_probe", "mean"))
           .reset_index())
    acc.to_csv(os.path.join(args.outdir, "accuracy_by_cell.csv"), index=False)
    md.append("## 1. Linear-probe accuracy on clean CIFAR-10 test (mean ± std over seeds)\n")
    md.append("| Encoder | " + " | ".join(order) + " |")
    md.append("|---|" + "---|" * len(order))
    for m in METHODS:
        cells = []
        for s in order:
            r = acc[(acc.method == m) & (acc.train_set == s)]
            cells.append("—" if r.empty else f"{fmt(r.probe.iloc[0], r.probe_std.iloc[0])} (n={int(r.n.iloc[0])})")
        md.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")

    # ---------------------------------------------------------------- 2. drop grid
    poisons = [s for s in order if s != "clean"]
    rows = []
    for m in METHODS:
        rand = drop(df, m, "random")
        for s in poisons:
            d = drop(df, m, s)
            if d is None:
                continue
            row = {"encoder": m, "train_set": s, "target": poison_target(s), "delta": d["mean"],
                   "delta_std": d["std"], "n_seeds": d["n"]}
            if s != "random" and rand is not None:
                margin = d["mean"] - rand["mean"]
                thresh = max(5.0, 2 * np.nanmax([d["p_std"], rand["p_std"]]))
                row.update(beats_random_by=margin, threshold=thresh, counts=bool(margin >= thresh))
            rows.append(row)
    grid = pd.DataFrame(rows)

    # transfer ratio T(P->S) = Δ(P->S) / Δ(S->S)
    if not grid.empty:
        diag = {r.encoder: r.delta for r in grid.itertuples() if r.target == r.encoder}
        grid["T"] = [r.delta / diag[r.encoder] if r.encoder in diag and diag[r.encoder] > 0 and r.target else np.nan
                     for r in grid.itertuples()]
    grid.to_csv(os.path.join(args.outdir, "drop_grid.csv"), index=False)

    md.append("\n## 2. Accuracy drop Δ vs clean training (points, paired by seed)\n")
    md.append("| Encoder | " + " | ".join(poisons) + " |")
    md.append("|---|" + "---|" * len(poisons))
    for m in METHODS:
        cells = []
        for s in poisons:
            r = grid[(grid.encoder == m) & (grid.train_set == s)] if not grid.empty else grid
            if r.empty:
                cells.append("—")
                continue
            r = r.iloc[0]
            c = fmt(r.delta, r.delta_std)
            if s != "random" and "counts" in r and r.counts == r.counts:
                c += " ✔" if r.counts else " ✘"
            if r.n_seeds < 3:
                c += f" (n={int(r.n_seeds)}, provisional)"
            cells.append(c)
        md.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
    md.append("\n✔ / ✘ = beats random noise by ≥ 5 points and ≥ 2 seed std (the proposal's counting rule). "
              "Cells with fewer than 3 seeds are provisional: with 1 seed the std can't be estimated, so only the 5-point margin is checked.")

    # margin over random noise: the number the ✔/✘ rule actually tests
    md.append("\n**Margin over random noise** (Δ(P→S) − Δ(random→S); the bar is 5.00):\n")
    md.append("| Encoder | " + " | ".join(p for p in poisons if p != "random") + " |")
    md.append("|---|" + "---|" * (len(poisons) - 1))
    for m in METHODS:
        cells = []
        for s in poisons:
            if s == "random":
                continue
            r = grid[(grid.encoder == m) & (grid.train_set == s)] if not grid.empty else grid
            cells.append("—" if r.empty or "beats_random_by" not in r else f"{r.beats_random_by.iloc[0]:+.2f}")
        md.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")

    targets = [s for s in poisons if poison_target(s)]
    if targets:
        md.append("\n## 3. Transfer score T = Δ(P→S) / Δ(S→S)\n")
        md.append("| Encoder S \\ noise built for P | " + " | ".join(targets) + " |")
        md.append("|---|" + "---|" * len(targets))
        for m in METHODS:
            vals = []
            for s in targets:
                r = grid[(grid.encoder == m) & (grid.train_set == s)]
                vals.append("—" if r.empty or r["T"].isna().all() else f"{r['T'].iloc[0]:.2f}")
            md.append(f"| {LABEL[m]} | " + " | ".join(vals) + " |")
        missing_diag = [LABEL[m] for m in METHODS if not ((grid.encoder == m) & (grid.target == m)).any()]
        if missing_diag:
            md.append(f"\nDiagonal still missing for: {', '.join(missing_diag)} — T for those rows can't be computed yet.")
    else:
        md.append("\n## 3. Transfer score\n\nNo poisoned training sets have been evaluated yet, so T can't be computed. "
                  "It fills in automatically once runs named like `simclr_poison_s0` are scored.")

    # ---------------------------------------------------------------- 4. cleanup test
    cl = df[df.train_set.str.endswith(CLEANUPS)]
    md.append("\n## 4. Cleanup test (seed 0, all numbers from seed-0 runs)\n")
    if cl.empty:
        md.append("No cleanup runs yet. Make the cleaned datasets with `cleanup.py`, train one seed per method on each, "
                  "then re-run `reeval.py` and this script.")
    else:
        md.append("| Encoder | Cleanup | Clean | Poisoned | Clean + cleanup | Poisoned + cleanup | Poison effect before | Poison effect after | Cost of the cleanup itself |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        rows_c = []
        get = lambda m, t, sd: df[(df.method == m) & (df.train_set == t) & (df.seed == sd)].linear_probe
        for r in cl[~cl.train_set.str.startswith("clean_")].sort_values(["method", "train_set"]).itertuples():
            base, how = r.train_set.rsplit("_", 1)
            c, p_, cc = get(r.method, "clean", r.seed), get(r.method, base, r.seed), get(r.method, f"clean_{how}", r.seed)
            if not (len(c) and len(p_) and len(cc)):
                continue
            c, p_, cc, pc = c.iloc[0], p_.iloc[0], cc.iloc[0], r.linear_probe
            rows_c.append({"encoder": r.method, "cleanup": how, "clean": c, "poisoned": p_, "clean_cleanup": cc,
                           "poisoned_cleanup": pc, "effect_before": c - p_, "effect_after": cc - pc, "cleanup_cost": c - cc})
            md.append(f"| {LABEL[r.method]} | {how} | {c:.2f} | {p_:.2f} | {cc:.2f} | {pc:.2f} | {c - p_:.2f} | {cc - pc:+.2f} | {c - cc:.2f} |")
        pd.DataFrame(rows_c).to_csv(os.path.join(args.outdir, "cleanup.csv"), index=False)
        md.append("\nPoison effect before = clean − poisoned. Poison effect after = (clean + cleanup) − (poisoned + cleanup): "
                  "near 0 means the cleanup erased the protection. Cost of the cleanup itself = clean − (clean + cleanup).")

    # ---------------------------------------------------------------- 5. collapse + loader sanity
    md.append("\n## 5. Sanity checks\n")
    low = df[df.rankme < 20]
    md.append(f"- Collapse (RankMe < 20): {'none' if low.empty else ', '.join(f'{r.method}/{r.train_set}/s{r.seed}' for r in low.itertuples())}.")
    off = df[df.get("scored_by", pd.Series("official_reeval", index=df.index)) == "official_reeval"]
    diff = (off.linear_probe - off.source_probe).abs()
    if len(off) == 0:
        md.append("- All runs use the teammate's reported numbers (same evaluate.py code); see README for the loader checks.")
    else:
      md.append(f"- Independently re-scored {len(off)} run(s) ({', '.join(f'{r.method}/{r.train_set}/s{r.seed}' for r in off.itertuples())}); "
              f"probe matches the teammate's own number within {diff.max():.2f} points. "
              f"{len(df) - len(off)} run(s) use the teammate's reported numbers (same evaluate.py code).")

    per = df.groupby("method").agg(minutes=("train_gpu_minutes", "median"),
                                   gpus=("gpu", lambda g: ", ".join(sorted(g.fillna("L4").unique()))),
                                   epochs=("epochs_completed", lambda e: "/".join(str(int(v)) for v in sorted(e.dropna().unique()))))
    md.append("- Training budget per run (median GPU-minutes, GPU, epochs): " +
              "; ".join(f"{LABEL[m]} {r.minutes:.0f} min on {r.gpus}, {r.epochs or '?'} epochs" for m, r in per.iterrows()) + ".")
    l4_min = df[df.gpu.fillna("L4").str.contains("L4")].groupby("method").train_gpu_minutes.median()
    if len(l4_min) > 1 and l4_min.max() > 1.5 * l4_min.min():
        md.append(f"- ⚠ Unequal compute: on the L4, {LABEL[l4_min.idxmin()]} runs use {l4_min.min():.0f} min vs "
                  f"{l4_min.max():.0f} min for {LABEL[l4_min.idxmax()]}. The proposal promises equal GPU time; "
                  "either rerun at matched time or report the runs as epoch-matched and say so.")

    # ---------------------------------------------------------------- 6. costs
    c = df.copy()
    c["gpu_hours"] = c.train_gpu_minutes / 60
    c["billed"] = c.gpu.fillna("L4").str.contains("L4")      # Colab T4 runs are not on the GCP bill
    gcp = c[c.billed]
    gcp_h = gcp.gpu_hours.sum()
    md.append("\n## 6. Compute used (training runs only)\n")
    md.append("| Method | Runs | GPU-hours | GPU | Cost on demand | Cost spot |")
    md.append("|---|---|---|---|---|---|")
    for m in METHODS:
        x = c[c.method == m]
        if x.empty:
            continue
        gpu = ", ".join(sorted(x.gpu.fillna("L4").unique()))
        b = x[x.billed].gpu_hours.sum()
        note = f" ({(~x.billed).sum()} on Colab, not billed)" if (~x.billed).any() else ""
        md.append(f"| {LABEL[m]} | {len(x)}{note} | {x.gpu_hours.sum():.1f} | {gpu} | ${b * L4_ON_DEMAND:.2f} | ${b * L4_SPOT:.2f} |")
    if args.root:
        import glob, json
        for mp in sorted(glob.glob(os.path.join(args.root, "datasets", "*.meta.json"))):
            meta = json.load(open(mp))
            if meta.get("gpu_minutes"):
                h = meta["gpu_minutes"] / 60
                name = os.path.basename(mp).replace(".meta.json", "")
                gcp_h += h
                md.append(f"| Noise generation: {name} | 1 | {h:.1f} | {meta.get('gpu', 'L4')} | ${h * L4_ON_DEMAND:.2f} | ${h * L4_SPOT:.2f} |")
    md.append(f"| **Total on GCP** | | {gcp_h:.1f} | | **${gcp_h * L4_ON_DEMAND:.2f}** | ${gcp_h * L4_SPOT:.2f} |")
    planned_runs = 45 + 21
    left = max(planned_runs - len(df), 0)
    md.append(f"\nPlanned: {planned_runs} training runs (45 grid + 21 baseline/cleanup). Done: {len(df)}. "
              f"If the remaining {left} each take ~1 L4-hour: about ${left * L4_ON_DEMAND:.0f} more on demand "
              f"(${left * L4_SPOT:.0f} spot), on top of debugging/poison-generation time not logged here. "
              f"Cap: ${BUDGET_CAP:.0f}. The real bill is in GCP Billing → Reports; these numbers only count logged training time.")

    open(os.path.join(args.outdir, "results.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
