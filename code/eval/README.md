# JEPA-Shield evaluation pipeline (Purvi)

The official evaluation for the project. Each teammate's `evaluate.py` is a quick per-run check. This folder
re-scores every encoder the same way and turns the runs into the report's tables and figures.

## Files

| File | What it does |
|---|---|
| `encoders.py` | Loads any team checkpoint (SimCLR `encoder.pt`, MAE `encoder.pt`, I-JEPA `ckpt.pt` or bare `encoder.pt`; I-JEPA uses the target/EMA encoder, like `ijepa.py`) as a frozen, mean-pooled 192-d feature function |
| `mae_encoder_def.py` | Aditya's `ViTTinyEncoder`, copied verbatim so MAE checkpoints load without running his training script |
| `team_evaluate.py` | Tamizhini's `evaluate.py`, unchanged: linear probe, k-NN, RankMe. Everything is scored with this exact code |
| `reeval.py` | Scores every run under `runs/` and `results/ijepa/` → `eval_results.csv`. Skips runs already scored, so just re-run it after new uploads |
| `aggregate.py` | `eval_results.csv` → `report/results.md`: accuracy table, Δ grid, ✔/✘ counting rule, transfer score T, cleanup table, sanity checks, GPU cost |
| `figures.py` | `report/fig_accuracy.png`, plus `report/fig_transfer.png` once poisoned runs exist |
| `image_quality.py` | PSNR, SSIM, LPIPS and the 8/255 L∞ check for a protected dataset vs clean → `image_quality.csv` |
| `cleanup.py` | Makes JPEG-q10 / blur / resize-16 copies of any dataset for the cleanup test |
| `run_all.sh` | Runs everything in order |

## Run it (on a GCP VM with the L4, where scoring takes seconds per encoder)

```
pip install timm lpips scikit-image pandas matplotlib
gcloud storage cp -r gs://jepashield-data/runs gs://jepashield-data/results gs://jepashield-data/datasets ~/data/
bash run_all.sh ~/data
```
On a laptop CPU, a full re-score takes ~8 min per encoder. Use `python reeval.py --root ~/data --use_reported`
to copy teammates' own numbers instead, and `--only simclr/clean_s0` to re-score single runs.

## Naming the team needs to keep

- Runs: `runs/<method>/<trainset>_s<seed>/encoder.pt` (+ `results.json`, `log.csv`). Method is `simclr`, `mae` or `ijepa`.
- Training sets: `clean`, `random`, `simclr_poison`, `mae_poison`, `ijepa_poison`, `supervised_ue`.
  Cleanup variants add a suffix: `simclr_poison_jpeg10`, `clean_blur`, ...
- The aggregate script reads the noise's target method from the set name, so `simclr_poison` must contain `simclr`.

## Checks done

- **Loaders reproduce each teammate's own probe score:** MAE clean s0 78.27 vs 78.26, SimCLR clean s0 82.24 vs 82.31,
  I-JEPA (60-min run, poison_ijepa s0) 64.00 vs 64.05, with identical k-NN (59.44) and RankMe (128.7). The small probe differences are run-to-run noise in the linear probe.
- **Pixel normalisation** was confirmed by k-NN accuracy. SimCLR and I-JEPA use the CIFAR mean/std outside the model.
  MAE normalises inside the model.
- **SSIM** implementation matches `skimage.metrics.structural_similarity` to 4 decimals.
- **Random-noise dataset:** PSNR 30.15 dB matches Aniket's `cifar10_random.meta.json`. The L∞ maximum is exactly 8 levels.
- **Aggregate logic** was tested on a synthetic full 3×3 grid, including the cleanup table.

LPIPS needs AlexNet weights from download.pytorch.org. That site wasn't reachable from where this was built,
so LPIPS still has to be run on a VM or laptop: `python image_quality.py --clean ... --protected ...`.

## Final run set (Dec 8)

48 runs: 3 methods × {clean, random, SimCLR/MAE/I-JEPA poison} × 3 seeds, plus 1 seed per method on the supervised EM poison. All at ~60 L4-minutes per run (I-JEPA re-run at 479 epochs; the earlier 100-epoch I-JEPA runs in results/ijepa/ are superseded and ignored). Report numbers are the teammates' own, computed with the same evaluate.py code.

## Cleanup test (Dec 18)

JPEG quality 10 on each method's own poison and on clean data, seed 0, 6 runs (54 runs in total). The cleaned datasets in datasets/cleanup/ were checked against cleanup.py: identical output at quality 10. Results in report/cleanup.csv and report/fig_cleanup.png. Blur and resize datasets exist but were not trained on.
