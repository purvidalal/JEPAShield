# I-JEPA (ViT-Tiny) for JEPA-Shield

I-JEPA encoder training and evaluation for the JEPA-Shield transfer experiments. One script handles every dataset (clean, random noise, all poisons and the JPEG cleanup sets), and the dataset is chosen with `--train-file` (omit it for clean CIFAR-10).

## Files

| File | Purpose |
|---|---|
| `ijepa.py` | Trains I-JEPA on a CIFAR-10 `.npz` file, then evaluates the frozen target (EMA) encoder with a linear probe, k-NN and RankMe. Writes `ckpt.pt`, `log.jsonl` and `result.csv` to `runs/ijepa/<condition>_s<seed>/`. |
| `export_runs.py` | Converts every finished run to the team format (`encoder.pt` + `results.json`) and uploads it with `log.jsonl` to `gs://jepashield-data/runs/ijepa/<condition>_s<seed>/`. |
| `run_all.sh` | Reproduces the 16 main I-JEPA runs (clean, random, SimCLR/MAE/I-JEPA poisons with seeds 0–2, supervised EM poison with seed 0), then exports them. |
| `run_cleanup.sh` | Reproduces the JPEG cleanup pair (poison_ijepa + JPEG-10 and clean + JPEG-10, seed 0), then exports them. |
| `make_summary.py` | Builds `ijepa_runs/runs_summary.csv` from the run folders and prints the I-JEPA results table (drops, margins, counting rule). |
| `measure_memory.py` | Measures peak GPU memory (PyTorch and nvidia-smi) at the exact training settings. |

## Setup

Requires PyTorch (we used 2.9 with CUDA 12.9) and numpy. **torchvision is not needed**: `ijepa.py` reads the official CIFAR-10 files itself, in the same order torchvision uses.

Put the datasets in `data/`:

```
data/cifar-10-python.tar.gz        # clean CIFAR-10 train/test, used for evaluation
data/cifar10_<condition>.npz       # training sets (random, poison_simclr, poison_mae, poison_ijepa, poison_em)
data/cifar10_<condition>_jpeg10.npz  # cleanup sets
```

If `data/cifar-10-python.tar.gz` is missing, `ijepa.py` downloads it from the official CIFAR-10 site. A VM without internet access (no external IP) cannot do that, so copy it from the bucket instead: `gs://jepashield-data/code/rakshita/cifar-10-python.tar.gz`. These are the same images as `cifar10_clean.npz`.

Training files can store the arrays under any names: `ijepa.py` takes the 4-D uint8 array as the images (N×32×32×3 or N×3×32×32) and the 1-D array as the labels, and prints which keys it used.

Datasets are not stored in this repository. They are in the team bucket, which is publicly readable: `gs://jepashield-data/datasets/` (main sets) and `gs://jepashield-data/datasets/cleanup/` (JPEG sets). Trained encoders, logs and results are in `gs://jepashield-data/runs/ijepa/`, and the training checkpoints in `gs://jepashield-data/results/ijepa_60min/`. Files can be downloaded with `gcloud storage cp` or in a browser, for example https://storage.googleapis.com/jepashield-data/runs/ijepa/poison_ijepa_s0/results.json

## Reproducing the report

| Report result | Command | Needs a GPU? |
|---|---|---|
| I-JEPA results grid, per-seed table and EM baseline | `bash run_all.sh` | Yes, about 16.4 L4-hours |
| I-JEPA JPEG cleanup pair | `bash run_cleanup.sh` | Yes, about 2.1 L4-hours |
| All I-JEPA tables from existing runs | `mkdir -p ijepa_runs && gcloud storage cp -r "gs://jepashield-data/runs/ijepa/*" ijepa_runs/` then `python3 make_summary.py` | No |
| I-JEPA peak GPU memory | `python3 measure_memory.py` | Yes, a few minutes |

Single run example:

```bash
python3 ijepa.py --condition poison_ijepa --seed 0 --train-file data/cifar10_poison_ijepa.npz \
  --epochs 479 --out runs/ijepa --bucket gs://jepashield-data/results/ijepa_60min
```

Quick code check (about a minute, no bucket): add `--subset 2048 --epochs 1`. The result line should end with `'gpu': 'NVIDIA L4'`; `'cpu'` means PyTorch cannot see the GPU.

## Running on Google Cloud

All I-JEPA runs used a g2-standard-4 VM (one NVIDIA L4) with Google's Deep Learning VM image, which already has PyTorch and CUDA. The grid ran on spot instances; the last runs used standard pricing after repeated preemptions.

```bash
gcloud compute instances create jepa-gpu --project=<your-project> --zone=us-central1-a \
  --machine-type=g2-standard-4 --provisioning-model=SPOT --instance-termination-action=STOP \
  --maintenance-policy=TERMINATE --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 \
  --image-project=deeplearning-platform-release --boot-disk-size=100GB --scopes=cloud-platform
```

Our organization did not allow external IPs, so we also added `--no-address`, enabled Private Google Access on the subnet, allowed SSH from 35.235.240.0/20 and connected with `gcloud compute ssh jepa-gpu --zone=us-central1-a --tunnel-through-iap`. L4 GPUs are often out of stock in a zone, so retrying later or in another US zone is normal.

On the VM, first stop automatic kernel updates. During our runs an automatic update installed a new kernel without the matching NVIDIA driver, and after the next restart training silently fell back to the CPU:

```bash
sudo systemctl disable --now unattended-upgrades
sudo apt-mark hold linux-image-gcp linux-headers-gcp linux-gcp
nvidia-smi   # must show the L4
```

If the VM's service account cannot read or write the team bucket (for example when the VM is in a different project), run `gcloud auth login --no-launch-browser` on the VM to use your own account.

Then:

```bash
git clone https://github.com/purvidalal/JEPAShield.git && cd JEPAShield/code/ijepa
mkdir -p data
gcloud storage cp gs://jepashield-data/code/rakshita/cifar-10-python.tar.gz data/
gcloud storage cp gs://jepashield-data/datasets/cifar10_*.npz data/
nohup bash run_all.sh > run_all.log 2>&1 &
```

For the cleanup pair, also copy the JPEG sets and run the cleanup script:

```bash
gcloud storage cp gs://jepashield-data/datasets/cleanup/cifar10_poison_ijepa_jpeg10.npz gs://jepashield-data/datasets/cleanup/cifar10_clean_jpeg10.npz data/
nohup bash run_cleanup.sh > run_cleanup.log 2>&1 &
```

The VM has `python3` but no `python` command; the scripts use `python3` (override with `PY=...`). The scripts skip finished runs and resume interrupted ones from their last checkpoint (kept on the VM and synced to the bucket every 10 minutes), so after a spot preemption just start the VM and run the same command again. Checkpoint syncing and the final export write to the team bucket and need write access. Without it, set `BUCKET=` (keep checkpoints on the VM only) and `DST=<your bucket or a local folder>` before the command, for example `BUCKET= DST=export bash run_all.sh`. Stop or delete the VM when the runs finish, since a stopped VM still bills for its disk.

## Settings used for all runs

- **Model.** ViT-Tiny context encoder (patch 4, 192-dim, 12 layers, 3 heads, ~5.4M params, fixed 2-D sin-cos position embeddings, no class token), mean-pooled features. Target encoder: EMA of the context encoder, momentum 0.996 → 1.0. Predictor: 96-dim, 4 layers, 3 heads, learned mask token. Multi-block masking: 4 target blocks of 15–20% of the 8×8 grid (aspect 0.75–1.5) and one context block of 85–100% with the targets removed. Loss: smooth-L1 between predicted and layer-normalised target features, averaged over the 4 blocks.
- **Training.** AdamW (lr 1e-3, weight decay 0.05), batch 512, 10 warm-up epochs then cosine decay to 0, gradient clipping at 3.0, bf16 autocast on an NVIDIA L4. Augmentation: random crop (4-pixel reflect padding) and horizontal flip only.
- **Budget.** A fixed 479 epochs per run, chosen by timing (~7.5 s per epoch) so one run takes about 60 L4-minutes, the budget shared by all methods. Fixing epochs rather than stopping at a time limit means every condition trains for exactly the same number of steps, even if a run is slowed or interrupted. Runs took 60.4–64.6 minutes; the time is in each `results.json` as `gpu_hours`.
- **Collapse monitoring.** RankMe and mean feature standard deviation on 2,048 test images every 5 epochs, in `log.jsonl`.
- **Evaluation.** The target (EMA) encoder is evaluated, as in the I-JEPA paper. The linear probe is always trained on clean CIFAR-10 train features and scored on the clean test set, so drops measure the effect of the training data only. The probe (standardised features, AdamW lr 1e-3, weight decay 1e-4, batch 512, 100 epochs, cosine), k-NN (k = 200, temperature 0.1) and RankMe follow the team protocol; re-scoring a run with the shared team evaluator changed the probe by 0.05 points, with identical k-NN and RankMe.
- **Spot VMs.** Checkpoints are saved every 10 minutes and runs resume automatically after a preemption, so `gpu_hours` counts total training time across interruptions. Checkpoints restore the model, target encoder and optimizer but not the random state, so resumed runs are not bit-for-bit reproducible.

## Loading an encoder

`encoder.pt` holds the target (EMA) encoder weights for the `Encoder` class in `ijepa.py` (not a timm model). Depending on the team format at export time it is either a plain `state_dict` or a dict with the weights under `encoder`; the snippet below handles both. Inputs are uint8 images `[B, 3, 32, 32]`; normalisation is done outside the model with `ijepa.normalize`.

```python
import torch, ijepa

ckpt = torch.load("encoder.pt", map_location="cpu", weights_only=True)
enc = ijepa.Encoder()
enc.load_state_dict(ckpt.get("encoder", ckpt))
enc.eval()
with torch.no_grad():
    features = enc(ijepa.normalize(images)).mean(1)   # [B, 192]
```
