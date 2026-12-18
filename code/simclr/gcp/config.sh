# Edit these once. Sourced by the other gcp/*.sh scripts.
export PROJECT_ID="jepashield-tam"                # JepaShield-Tam
export CLOUDSDK_CORE_PROJECT="$PROJECT_ID"        # every gcloud command in these scripts uses this project
export ZONE="us-central1-a"                       # any zone with L4s: us-central1-a/b/c, us-east4-a, us-west1-a, europe-west4-a ...
export VM_NAME="jshield-simclr"
export BUCKET="gs://jepashield-data"              # shared team bucket (project jepashield, us-central1)
export DATA_DIR="datasets"                         # team convention: $BUCKET/datasets/*.npz ; my results go to $BUCKET/runs/simclr/
export SPOT="0"                                    # 1 = spot ($0.29/h), 0 = on-demand ($0.71/h). Switched to 0 on Dec 6 after 3 preemptions
export IMAGE_FAMILY="${IMAGE_FAMILY:-}"            # leave empty to auto-pick the newest Deep Learning VM PyTorch/CUDA image

# Training budget. EPOCHS=auto: the first time, run_grid.sh times 3 epochs on this GPU and picks
# EPOCHS = TRAIN_MINUTES / (seconds per epoch). The number is saved to runs/simclr/epochs.txt (and the bucket),
# so every later run (clean now, poisons later) uses exactly the same EPOCHS => equal GPU time.
# Set EPOCHS to a number instead to force it (e.g. to match what the team agrees).
export EPOCHS="${EPOCHS:-auto}"
export TRAIN_MINUTES="${TRAIN_MINUTES:-60}"        # proposal: ~1 L4-hour per run
export SEEDS="${SEEDS:-0 1 2}"
# Phase 1 (now): clean only. When Aniket's poisons are in $BUCKET/datasets/, run e.g.
#   DATASETS="random poison_simclr poison_mae poison_ijepa" bash gcp/run_grid.sh
# (if poison_simclr is listed but missing from the bucket, run_grid.sh builds its own with scripts/simclr_poison.py)
export DATASETS="${DATASETS:-clean}"
export AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"         # power the VM off when the queue is done (stops GPU billing)
