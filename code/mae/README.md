# MAE (ViT-Tiny) for JEPA-Shield

MAE encoder training and evaluation for the JEPA-Shield transfer experiments. One script handles every dataset (clean, random noise, all poisons and the JPEG cleanup sets), and the dataset is chosen with `--train_npz`.

## Files

- **train_mae.py** Trains MAE on a CIFAR-10 `.npz` file, then evaluates the frozen encoder with the shared team evaluator (linear probe, k-NN, RankMe). Writes `encoder.pt`, `results.json` and `log.csv` to `--out_dir`.
- **run_all.sh** Reproduces the 16 main MAE runs (clean, random, SimCLR/MAE/I-JEPA poisons with seeds 0-2, supervised EM poison with seed 0) and uploads each run to `gs://jepashield-data/runs/mae/`.
- **run_cleanup.sh** Reproduces the JPEG cleanup pair (poison_mae + JPEG-10 and clean + JPEG-10, seed 0).
- **make_summary.py** Builds `mae_runs/runs_summary.csv` from the run folders and prints the MAE results tables.
- **measure_memory.py** Measures peak GPU memory at the exact training settings.

## Setup

Requires PyTorch (we used 2.9.1 with CUDA 12.9), torchvision and numpy. `train_mae.py` imports the shared team evaluator as `evaluate.py`. In this repo it lives at `code/eval/team_evaluate.py`, so copy it next to the training script first:

    cp ../eval/team_evaluate.py evaluate.py

Put the datasets in `data/`:

    data/cifar10_clean.npz   data/cifar10_test.npz   data/cifar10_<condition>.npz

Datasets are not stored in this repository. They are in the team bucket, which is publicly readable: `gs://jepashield-data/datasets/` (main sets) and `gs://jepashield-data/datasets/cleanup/` (JPEG sets). Trained encoders, logs and results are in `gs://jepashield-data/runs/mae/`. Files can be downloaded with `gcloud storage cp` or in a browser, for example https://storage.googleapis.com/jepashield-data/runs/mae/poison_mae_s0/results.json

## Reproducing the report

| Report result | Command | Needs a GPU? |
|---|---|---|
| MAE results grid, per-seed table and EM baseline | `bash run_all.sh` | Yes, about 16 L4-hours |
| MAE JPEG cleanup pair | `bash run_cleanup.sh` | Yes, about 2 L4-hours |
| All MAE tables from existing runs | `mkdir -p mae_runs && gcloud storage cp -r "gs://jepashield-data/runs/mae/*" mae_runs/` then `python3 make_summary.py` | No |
| MAE peak GPU memory | `python3 measure_memory.py` | Yes, a few minutes |

Single run example:

    python3 train_mae.py --train_npz data/cifar10_poison_mae.npz --seed 0 \
      --epochs 350 --warmup 10 --max_minutes 61 --ckpt_minutes 3 \
      --out_dir runs/mae/poison_mae_s0

## Running on Google Cloud

All MAE runs used a spot g2-standard-4 VM (one NVIDIA L4) with Google's Deep Learning VM image, which already has PyTorch and CUDA:

    gcloud compute instances create jepa-mae --project=<your-project> --zone=us-west1-a \
      --machine-type=g2-standard-4 --provisioning-model=SPOT --instance-termination-action=STOP \
      --maintenance-policy=TERMINATE --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 \
      --image-project=deeplearning-platform-release --boot-disk-size=100GB --scopes=cloud-platform

Our organization did not allow external IPs, so we also added `--no-address`, enabled Private Google Access on the subnet, allowed SSH from 35.235.240.0/20 and connected with `gcloud compute ssh jepa-mae --zone=us-west1-a --tunnel-through-iap`. L4 GPUs are often out of stock in a zone, so retrying in another US zone is normal.

On the VM:

    git clone https://github.com/purvidalal/JEPAShield.git && cd JEPAShield/code/mae
    cp ../eval/team_evaluate.py evaluate.py
    mkdir -p data && gcloud storage cp gs://jepashield-data/datasets/cifar10_*.npz data/
    nohup bash run_all.sh > run_all.log 2>&1 &

For the cleanup pair, also copy the JPEG sets and run the cleanup script:

    gcloud storage cp gs://jepashield-data/datasets/cleanup/cifar10_poison_mae_jpeg10.npz gs://jepashield-data/datasets/cleanup/cifar10_clean_jpeg10.npz data/
    nohup bash run_cleanup.sh > run_cleanup.log 2>&1 &

The scripts skip finished runs and resume from checkpoints, so after a spot preemption just start the VM and run the same command again. The upload line at the end of each job writes to the team bucket and needs write access. Without it, results still stay in `runs/mae/` on the VM, so remove that line or point it to your own bucket. Stop or delete the VM when the runs finish, since a stopped VM still bills for its disk.

## Settings used for all runs

- **Model** ViT-Tiny encoder (patch 4, 192-dim, 12 layers, 3 heads, ~5.4M params), mean-pooled features, 75% random masking, small decoder (128-dim, 4 layers, 4 heads), per-patch normalized pixel loss on masked patches.
- **Training** AdamW (lr 5e-4, betas 0.9/0.95, weight decay 0.05), batch 256, 10 warmup epochs then cosine decay to 1e-6 over a 350-epoch schedule, bf16 on an NVIDIA L4.
- **Budget** Each run is capped at 61 L4 GPU-minutes to match the other methods, so runs completed 321-350 epochs. The actual count is in each `log.csv` (and in `results.json` as `epochs_completed` for later runs).
- **Evaluation** The linear probe is always trained on clean CIFAR-10 train features and scored on the clean test set, so drops measure the effect of the training data only.
- **Spot VMs** Checkpoints are saved every few minutes and runs resume automatically after a preemption, so `train_gpu_minutes` counts total training time across interruptions. Resumed runs are not bit-for-bit reproducible, since the data-loader random state is not saved.

## Loading an encoder

`encoder.pt` holds the `ViTTinyEncoder` weights from `train_mae.py` (not a timm model), along with `method`, `dataset`, `seed`, `epochs`, `epochs_completed` and `config`. Build the encoder with the class from `train_mae.py` and load `checkpoint['encoder']`. A standalone copy of the class is in `code/eval/mae_encoder_def.py`. Inputs are `[B, 3, 32, 32]` in `[0, 1]`, since normalization happens inside the model.
