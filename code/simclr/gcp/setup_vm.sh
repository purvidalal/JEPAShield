#!/usr/bin/env bash
# Run ON THE VM once:  bash ~/Jepa-Shield/gcp/setup_vm.sh
# Installs Python deps, prepares CIFAR-10 (clean/test/random), uploads them to the team bucket.
set -euo pipefail
cd "$(dirname "$0")/.."
source gcp/config.sh

echo "Waiting for the NVIDIA driver (first boot installs it, can take ~5 min)..."
for i in $(seq 1 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done
nvidia-smi || { echo "No GPU driver. If prompted on SSH login to install it, answer y, then rerun."; exit 1; }

command -v tmux >/dev/null || { sudo apt-get update -qq && sudo apt-get install -y -qq tmux; }

VENV=~/jshield-venv
if [[ ! -d $VENV ]]; then
  python3 -m venv --system-site-packages $VENV 2>/dev/null || { sudo apt-get update && sudo apt-get install -y python3-venv && python3 -m venv --system-site-packages $VENV; }
fi
source $VENV/bin/activate
pip install -q --upgrade pip

# Reuse the image's CUDA PyTorch if it works; otherwise install a wheel matching the driver.
if ! python -c "import torch, torchvision; assert torch.cuda.is_available()" 2>/dev/null; then
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  if   (( DRV >= 570 )); then CU=cu128
  elif (( DRV >= 550 )); then CU=cu124
  else CU=cu121; fi
  echo "Installing torch for driver $DRV ($CU)"
  pip install -q torch torchvision --index-url https://download.pytorch.org/whl/$CU
fi
pip install -q timm numpy lightly
python - <<'EOF'
import torch, timm
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0), "| timm", timm.__version__)
try:
    import lightly; print("lightly", lightly.__version__)
except Exception as e:
    print("lightly not importable, using built-in NT-Xent:", e)
EOF

# Plain (non-composite) uploads: composite objects have no MD5 and can fail to download with gsutil / Colab.
gcloud config set storage/parallel_composite_upload_enabled False >/dev/null 2>&1

# Bucket access: the VM's own service account is not on the team bucket, so use your Columbia login here.
if ! echo ok | gcloud storage cp - "$BUCKET/runs/simclr/.write_test" >/dev/null 2>&1; then
  echo "Cannot write to $BUCKET. Sign in with your Columbia account (the one on the bucket), then rerun this script:"
  echo "   gcloud auth login --no-launch-browser"
  exit 1
fi
gcloud storage rm "$BUCKET/runs/simclr/.write_test" >/dev/null 2>&1 || true
echo "Bucket access OK: $BUCKET"

# Data: reuse the team's files; create clean/test/random only if nobody has uploaded them yet.
mkdir -p data/raw
for f in cifar10_clean.npz cifar10_test.npz cifar10_random.npz; do
  gcloud storage cp -n "$BUCKET/$DATA_DIR/$f" data/ >/dev/null 2>&1 || true
done
if [[ ! -f data/cifar10_clean.npz || ! -f data/cifar10_test.npz || ! -f data/cifar10_random.npz ]]; then
  # team's CIFAR-10 archive in the bucket is much faster than the Toronto server
  [[ -f data/raw/cifar-10-python.tar.gz ]] || gcloud storage cp "$BUCKET/$DATA_DIR/cifar-10-python.tar.gz" data/raw/ || true
  python scripts/prepare_data.py --root data
  gcloud storage cp -n data/cifar10_clean.npz data/cifar10_test.npz "$BUCKET/$DATA_DIR/"   # random is shared once it's used
fi
ls -lh data/*.npz
echo
echo "Setup OK. Next (inside tmux):  tmux new -s grid   then   bash gcp/timed_run.sh   or   bash gcp/run_grid.sh"
