"""Report figures from report/accuracy_by_cell.csv and report/drop_grid.csv.

fig_accuracy.png  grouped bars: linear-probe accuracy per encoder, one bar per training set (mean, ± std whisker)
fig_transfer.png  heatmap of the transfer score T (only once poisoned runs exist)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# categorical slots in fixed order (validated default palette): clean, random, then each poison
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
LABEL = {"simclr": "SimCLR", "mae": "MAE", "ijepa": "I-JEPA"}
METHODS = ["simclr", "mae", "ijepa"]


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_accuracy(acc, out):
    key = lambda s: next((i for i, m in enumerate(METHODS) if m in s.split("_")), 9)
    sets = ["clean", "random"] + sorted((s for s in acc.train_set.unique() if s not in ("clean", "random")), key=key)
    methods = [m for m in METHODS if m in acc.method.unique()]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    w = 0.8 / len(sets)
    x = np.arange(len(methods))
    for i, s in enumerate(sets):
        vals, errs = [], []
        for m in methods:
            r = acc[(acc.method == m) & (acc.train_set == s)]
            vals.append(r.probe.iloc[0] if len(r) else np.nan)
            errs.append(r.probe_std.iloc[0] if len(r) and r.n.iloc[0] > 1 else 0)
        xs = x - 0.4 + w * (i + 0.5)
        cmap = {"clean": "#8a8a8a", "random": SERIES[1], "poison_simclr": SERIES[0], "poison_mae": SERIES[4],
                "poison_ijepa": SERIES[2], "poison_em": SERIES[3]}
        ax.bar(xs, vals, w - 0.02, color=cmap.get(s, SERIES[5]), label=s, edgecolor="white", linewidth=1)
        ax.errorbar(xs, vals, yerr=errs, fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
        for xi, v, m, e in zip(xs, vals, methods, errs):
            if not np.isnan(v):
                n = acc[(acc.method == m) & (acc.train_set == s)].n.iloc[0]
                ax.text(xi, v + e + 0.5, f"{v:.1f}" + ("" if n >= 3 else f"\n(n={n})"), ha="center", va="bottom",
                        fontsize=7, color=TEXT)
    ax.set_xticks(x, [LABEL[m] for m in methods], color=TEXT)
    ax.set_ylabel("Linear-probe top-1 on clean test (%)", color=TEXT2, fontsize=9)
    lo = np.nanmin(acc.probe) - 8
    ax.set_ylim(max(0, 5 * np.floor(lo / 5)), 90)
    style(ax)
    ax.legend(title="Training set", frameon=False, fontsize=8, title_fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.1), ncol=len(sets))
    ax.set_title("Encoder quality by training set (mean ± std over seeds)", color=TEXT, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_transfer(grid, out):
    g = grid.dropna(subset=["T"])
    if g.empty:
        return False
    targets = [t for t in METHODS if t in g.target.unique()]
    if len(targets) < 2:                      # a 1-column heatmap says nothing yet
        return False
    rows = [m for m in METHODS if m in g.encoder.unique()]
    M = np.full((len(rows), len(targets)), np.nan)
    for r in g.itertuples():
        if r.target in targets:
            M[rows.index(r.encoder), targets.index(r.target)] = r.T
    fig, ax = plt.subplots(figsize=(4.8, 3.8), dpi=200)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#257de0", "#0e3d7e"])
    im = ax.imshow(np.clip(M, 0, 1.2), cmap=cmap, vmin=0, vmax=1.2)
    for i in range(len(rows)):
        for j in range(len(targets)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if M[i, j] > 0.6 else TEXT)
    ax.set_xticks(range(len(targets)), [LABEL[t] for t in targets])
    ax.set_yticks(range(len(rows)), [LABEL[m] for m in rows])
    ax.set_xlabel("Noise built against", color=TEXT2, fontsize=9)
    ax.set_ylabel("Encoder trained with", color=TEXT2, fontsize=9)
    ax.set_title("Transfer score T (1 = full transfer)", color=TEXT, fontsize=10, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return True


def fig_drop(grid, out):
    """Grouped bars: accuracy drop vs clean for each encoder, one bar per training set; dashed line = random."""
    sets = ["random"] + [f"poison_{m}" for m in METHODS] + ["poison_em"]
    sets = [s for s in sets if s in set(grid.train_set)]
    methods = [m for m in METHODS if m in set(grid.encoder)]
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=200)
    w = 0.8 / len(sets)
    x = np.arange(len(methods))
    names = {"random": "random noise", "poison_em": "supervised EM (1 seed)"}
    for i, s in enumerate(sets):
        xs = x - 0.4 + w * (i + 0.5)
        vals, errs = [], []
        for m in methods:
            r = grid[(grid.encoder == m) & (grid.train_set == s)]
            vals.append(r.delta.iloc[0] if len(r) else np.nan)
            errs.append(r.delta_std.iloc[0] if len(r) and r.delta_std.iloc[0] == r.delta_std.iloc[0] else 0)
        label = names[s] if s in names else f"poison vs {LABEL[s.split('_')[1]]}"
        color = {"random": SERIES[1], "poison_simclr": SERIES[0], "poison_mae": SERIES[4],
                 "poison_ijepa": SERIES[2], "poison_em": SERIES[3]}[s]
        ax.bar(xs, vals, w - 0.02, color=color,
               label=label, edgecolor="white", linewidth=1)
        ax.errorbar(xs, vals, yerr=errs, fmt="none", ecolor=TEXT, elinewidth=1, capsize=2)
        for xi, v, e in zip(xs, vals, errs):
            if not np.isnan(v):
                ax.text(xi, v + (e + 0.3 if v >= 0 else -(e + 0.3)), f"{v:.1f}", ha="center", va="bottom" if v >= 0 else "top",
                        fontsize=7, color=TEXT)
    ax.axhline(0, color=GRID, linewidth=1)
    ax.set_xticks(x, [f"{LABEL[m]} encoder" for m in methods], color=TEXT)
    ax.set_ylabel("Accuracy drop vs clean training (points)", color=TEXT2, fontsize=9)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(sets))
    ax.set_title("How much each training set hurts each encoder (mean ± std over 3 seeds)", color=TEXT, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_cleanup(cl, out):
    """Per encoder: clean, poisoned, clean+JPEG, poisoned+JPEG (seed 0)."""
    cols = [("clean", "clean", "#8a8a8a"), ("poisoned", "poisoned (own noise)", SERIES[0]),
            ("clean_cleanup", "clean + JPEG q10", "#c7c7c7"), ("poisoned_cleanup", "poisoned + JPEG q10", "#9ec5f4")]
    methods = [m for m in METHODS if m in set(cl.encoder)]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    w = 0.8 / len(cols)
    x = np.arange(len(methods))
    for i, (k, lab, col) in enumerate(cols):
        xs = x - 0.4 + w * (i + 0.5)
        vals = [cl[cl.encoder == m][k].iloc[0] for m in methods]
        ax.bar(xs, vals, w - 0.02, color=col, label=lab, edgecolor="white", linewidth=1)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color=TEXT)
    ax.set_xticks(x, [f"{LABEL[m]} encoder" for m in methods], color=TEXT)
    ax.set_ylabel("Linear-probe top-1 on clean test (%)", color=TEXT2, fontsize=9)
    ax.set_ylim(40, 90)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
    ax.set_title("JPEG q10 erases the protection, but costs more than the poison did (seed 0)", color=TEXT, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "report"
    fig_accuracy(pd.read_csv(os.path.join(d, "accuracy_by_cell.csv")), os.path.join(d, "fig_accuracy.png"))
    grid_path = os.path.join(d, "drop_grid.csv")
    if os.path.exists(grid_path) and os.path.getsize(grid_path) > 1:
        g = pd.read_csv(grid_path)
        print("transfer figure:", fig_transfer(g, os.path.join(d, "fig_transfer.png")))
        fig_drop(g, os.path.join(d, "fig_drop.png"))
    cp = os.path.join(d, "cleanup.csv")
    if os.path.exists(cp) and os.path.getsize(cp) > 1:
        fig_cleanup(pd.read_csv(cp), os.path.join(d, "fig_cleanup.png"))
