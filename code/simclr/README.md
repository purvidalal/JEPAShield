# SimCLR (ViT-Tiny) for JEPA-Shield

SimCLR encoder training and evaluation for the JEPA-Shield transfer experiments. One script handles every dataset (clean, random noise, all poisons and the JPEG cleanup sets), and the dataset is chosen with `--train_npz`.

## Files

| Path | Purpose |
|---|---|
| `scripts/train_simclr.py` | Trains SimCLR on one CIFAR-10 `.npz` file, then scores the frozen encoder (linear probe, k-NN, RankMe). Writes `encoder.pt`, `results.json` and `log.csv` to `--out_dir` |
| `scripts/collect_results.py` | Prints the SimCLR results table from the `results.json` files and writes `runs_summary.csv` |
| `scripts/smoke_test.sh` | Runs every step on 2,000 images to check that the code works |
| `scripts/prepare_data.py` | Builds the clean, test and random-noise files from CIFAR-10. The smoke test uses it |
| `scripts/simclr_poison.py` | An early SimCLR noise generator, kept for the smoke test. It did **not** make the dataset in the report |
| `jshield/models.py` | Shared ViT-Tiny, projection head and NT-Xent loss |
| `jshield/augment.py` | SimCLR augmentations, run on the GPU |
| `jshield/evaluate.py` | Linear probe, k-NN and RankMe. The same code is in `code/eval/team_evaluate.py` |
| `jshield/data.py` | Loads and saves the `.npz` datasets and checks the 8/255 limit |
| `gcp/` | Scripts we used to create the Google Cloud VM and queue the runs |

The SimCLR noise used in the report comes from `code/poison/poison_simclr.py`.

## Setup

Python 3 and PyTorch are required. Our runs used PyTorch 2.9.1 with CUDA 12.9. Run all commands from `code/simclr/`:

```bash
git clone https://github.com/purvidalal/JEPAShield.git && cd JEPAShield/code/simclr
pip install torch torchvision timm numpy lightly certifi
```

The datasets are not in this repository. They are in the team bucket, which is publicly readable. This downloads all of them (9 files, about 1.3 GB):

```bash
BASE=https://storage.googleapis.com/jepashield-data/datasets
for d in clean test random poison_simclr poison_mae poison_ijepa poison_em; do
  curl -f --create-dirs -o data/cifar10_$d.npz $BASE/cifar10_$d.npz
done
for d in clean_jpeg10 poison_simclr_jpeg10; do
  curl -f --create-dirs -o data/cifar10_$d.npz $BASE/cleanup/cifar10_$d.npz
done
```

Use the bucket's `cifar10_random.npz` to reproduce the report. The file that `prepare_data.py` makes uses a different noise distribution.

To check the installation without a GPU, run `bash scripts/smoke_test.sh`. It downloads CIFAR-10 and ends with `SMOKE TEST PASSED`. The accuracies it prints mean nothing at this size.

## Reproducing the report

| Report result | Command | Needs a GPU? |
|---|---|---|
| SimCLR results, drops and per-seed accuracy | Main grid, below | Yes, about 16 L4-hours |
| SimCLR JPEG cleanup | JPEG pair, below | Yes, about 2 L4-hours |
| SimCLR tables from our finished runs | Tables only, below | No |
| SimCLR peak GPU memory | Peak memory, below | Yes, a few minutes |
| Tables and figures covering all three methods | See `code/eval/README.md` | See that file |

**Main grid** (16 runs, about 1 hour each on an NVIDIA L4):

```bash
for s in 0 1 2; do
  for d in clean random poison_simclr poison_mae poison_ijepa; do
    python scripts/train_simclr.py --train_npz data/cifar10_$d.npz --seed $s --epochs 165 --out_dir runs/simclr/${d}_s$s
  done
done
python scripts/train_simclr.py --train_npz data/cifar10_poison_em.npz --seed 0 --epochs 165 --out_dir runs/simclr/poison_em_s0
python scripts/collect_results.py runs/simclr
```

**JPEG pair** (2 runs):

```bash
for d in clean_jpeg10 poison_simclr_jpeg10; do
  python scripts/train_simclr.py --train_npz data/cifar10_$d.npz --seed 0 --epochs 165 --out_dir runs/simclr/${d}_s0
done
python scripts/collect_results.py runs/simclr
```

**Tables only** (no GPU, no training; downloads our 18 `results.json` files):

```bash
BASE=https://storage.googleapis.com/jepashield-data/runs/simclr
for r in {clean,random,poison_simclr,poison_mae,poison_ijepa}_s{0,1,2} poison_em_s0 clean_jpeg10_s0 poison_simclr_jpeg10_s0; do
  curl -sf --create-dirs -o runs/simclr/$r/results.json $BASE/$r/results.json
done
python scripts/collect_results.py runs/simclr
```

Download these into a fresh clone, or delete `runs/simclr` before training: `train_simclr.py` skips any run that already has a `results.json`.

**Peak memory** (3 epochs at the real training settings):

```bash
python - <<'EOF'
import runpy, sys, torch
sys.argv = ["train_simclr.py", "--train_npz", "data/cifar10_clean.npz", "--out_dir", "runs/memory_test",
            "--epochs", "3", "--warmup", "1"]
runpy.run_path("scripts/train_simclr.py", run_name="__main__")
print("allocated GiB:", torch.cuda.max_memory_allocated() / 2**30)
print("reserved GiB: ", torch.cuda.max_memory_reserved() / 2**30)
EOF
```

We measured 5.54 GiB allocated, 6.49 GiB reserved and 6,900 MiB in `nvidia-smi`.

## Results

Scored on the clean CIFAR-10 test set. ± is the sample standard deviation over 3 seeds.

| Training data | Linear probe (%) | Drop vs. clean | k-NN (%) | RankMe |
|---|---|---|---|---|
| Clean | 82.33 ± 0.10 | – | 78.98 | 82.3 |
| Random noise | 79.75 ± 0.15 | 2.58 | 76.78 | 82.7 |
| SimCLR noise | **74.85 ± 0.17** | **7.48** | 68.74 | 77.4 |
| MAE noise | 80.32 ± 0.31 | 2.01 | 77.09 | 81.8 |
| I-JEPA noise | 79.24 ± 0.11 | 3.09 | 75.99 | 82.2 |
| Supervised EM (1 seed) | 83.25 | −0.92 | 80.92 | 83.7 |
| Clean + JPEG-10 (1 seed) | 70.41 | 11.92 | 63.96 | 69.3 |
| SimCLR noise + JPEG-10 (1 seed) | 70.12 | 12.21 | 64.29 | 71.0 |

SimCLR noise hurts SimCLR most, at 4.90 points more than random noise. That is just under the project's 5-point bar. After JPEG at quality 10, training on protected and on clean images gives nearly the same accuracy, so the protection is gone.

`collect_results.py` prints slightly smaller ± values (for example 0.08 instead of 0.10 for clean) because it uses the population standard deviation. The means are the same.

## Settings used for all runs

- **Model:** ViT-Tiny (patch 4, 192-dim, 12 layers, 3 heads, about 5.4M parameters) with mean-pooled features, and a 192→512→128 projection head that is dropped after training.
- **Loss:** NT-Xent with temperature 0.5.
- **Training:** AdamW (lr 1e-3, weight decay 0.05), batch 512, 10 warmup epochs then cosine decay, bfloat16.
- **Budget:** 165 epochs, chosen to take about 60 minutes on one L4 (21.9 s per epoch). Logged times are 60.1 to 61.4 minutes, except `random_s0` at 73.7 minutes, which includes epochs repeated after an interruption.
- **Evaluation:** the linear probe and k-NN use features of the clean training images and are scored on the clean test set. Training never uses labels.
- **Interruptions:** a checkpoint is saved about every 10 minutes. Run the same command again to resume.

## Running on Google Cloud

Our runs used a `g2-standard-4` VM with one NVIDIA L4. The scripts in `gcp/` automate this, but they are set up for our own project and bucket, so edit `PROJECT_ID`, `ZONE` and `BUCKET` in `gcp/config.sh` first. `BUCKET` must be one you can write to, with the datasets under `datasets/`.

```bash
bash gcp/create_vm.sh        # on your computer: creates the VM and copies the code
bash gcp/setup_vm.sh         # on the VM, in ~/Jepa-Shield: installs packages and gets the data
EPOCHS=165 DATASETS="clean random poison_simclr poison_mae poison_ijepa" bash gcp/run_grid.sh   # on the VM
```

`run_grid.sh` uploads results to `BUCKET`, skips runs that are already finished there, and **shuts the VM down** when it is done. Set `AUTO_SHUTDOWN=0` to keep it on.

## Trained encoders

Trained weights are not in this repository. Each run's `encoder.pt` (21.5 MB), `results.json` and `log.csv` are in `gs://jepashield-data/runs/simclr/<dataset>_s<seed>/`, for example https://storage.googleapis.com/jepashield-data/runs/simclr/clean_s0/encoder.pt

To load one from `code/simclr/`:

```python
import torch
from jshield.models import Normalize, vit_tiny_cifar

ckpt = torch.load("encoder.pt", map_location="cpu")
encoder = vit_tiny_cifar()
encoder.load_state_dict(ckpt["encoder"])
encoder.eval()

images = torch.rand(8, 3, 32, 32)            # pixel values in [0, 1]
features = encoder(Normalize()(images))      # shape [8, 192]
```
