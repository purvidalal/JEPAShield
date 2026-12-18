# JEPA-Shield poison generation

Builds the poisoned CIFAR-10 training sets (L_inf <= 8/255, 8-bit) used in the study. Every output `.npz` has the same
keys, shapes and dtypes as `cifar10_clean.npz` (only the images change) and a `.meta.json` with settings, sha256, GPU time.

| File | Purpose |
|---|---|
| `poison_common.py` | shared helpers: data I/O, quality check, saving, linear probe, kNN, noise init |
| `poison_baselines.py` | `inspect` the npz keys, `random` noise baseline |
| `poison_simclr.py` | SimCLR-targeted poison (min-min, differentiable augmentations, momentum, block-constant noise) |
| `poison_mae.py` | MAE-targeted poison (matches the team's `train_mae.py`: mask 0.75, per-patch normalised target) |
| `poison_ijepa.py` | I-JEPA-targeted poison; imports `ijepa.py` (Rakshita's model, masking, augmentation and loss) so it matches the victim exactly |
| `ijepa.py` | the team's I-JEPA training script (copy of `code/rakshita/ijepa.py`, needed by `poison_ijepa.py` and by `--method ijepa`) |
| `poison_em.py` | supervised error-minimizing noise (Huang et al. 2021), baseline |
| `poison_validate.py` | train a victim (SimCLR or MAE) on a dataset, probe + kNN on CLEAN images |
| `poison_sweep.py` | dev tool: quick subset sweep of block size and momentum |
| `prep_data.py` | numpy-only helper: `inspect` an npz, build the random-noise dataset |
| `cleanup_datasets.py` | cleanup test: JPEG q=10 / blur / resize copies of any dataset (same keys, shapes, dtype) |
| `legacy/poison_tools.py` | the first single-file version. The SimCLR and supervised-EM datasets were first produced with it; the split files above are the same code, separated per method |

Keep all files in one folder; they import each other.

```
python poison_baselines.py inspect --clean cifar10_clean.npz
python poison_baselines.py random  --clean cifar10_clean.npz --out cifar10_random.npz
python poison_simclr.py --clean cifar10_clean.npz --out cifar10_poison_simclr.npz --epochs 60 --block 4 --init sign --alpha-frac 0.5 --noise-steps 3 --momentum 0.9
python poison_mae.py    --clean cifar10_clean.npz --out cifar10_poison_mae.npz --epochs 60
python poison_ijepa.py  --clean cifar10_clean.npz --out cifar10_poison_ijepa.npz --epochs 40
python poison_em.py     --clean cifar10_clean.npz --test cifar10_test.npz --out cifar10_poison_em.npz
python poison_validate.py --data cifar10_poison_mae.npz --clean cifar10_clean.npz --test cifar10_test.npz --method mae --epochs 30 --bs 256   # or --method simclr / ijepa
```
Add `--max-images 5000 --epochs 2` to any generator for a smoke test that saves nothing.

## Settings of the datasets used in the report (from the generation logs)

| Dataset | Script | Settings |
|---|---|---|
| `cifar10_poison_ijepa.npz` | `poison_ijepa.py` | `--epochs 60`, bs 512, lr 1e-3, 2 noise steps, block 1, init tile, alpha 0.5*eps, momentum 0.9, gradient through the target branch. 31.5 L4-min |
| `cifar10_poison_mae.npz` | `poison_mae.py` | `--epochs 60`, bs 256, 3 noise steps |
| `cifar10_poison_em.npz` | `poison_em.py` | up to 30 epochs, bs 256, 4 noise steps, stops at 99% train accuracy |
| `cifar10_poison_simclr.npz` | `poison_simclr.py` / `legacy/poison_tools.py` | exact settings are in `cifar10_poison_simclr.meta.json` next to the dataset in the bucket |

Every dataset has a `.meta.json` (settings, sha256, GPU minutes, quality numbers) in `gs://jepashield-data/datasets/`.

## Cleanup test

```
python cleanup_datasets.py --data cifar10_poison_ijepa.npz --tag ijepa     # also: --tag mae, simclr; and cifar10_clean.npz --tag clean
```
Writes `cifar10_poison_<tag>_{jpeg10,blur,resize}.npz` (training images only; the test set stays clean). The clean control is `cifar10_clean_<op>.npz`.
