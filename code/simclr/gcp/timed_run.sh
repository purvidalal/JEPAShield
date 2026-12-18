#!/usr/bin/env bash
# Run ON THE VM. Measures seconds/epoch for SimCLR ViT-Tiny on the full 50k set (5 epochs) so the team can fix
# EPOCHS for ~1 L4-hour per run (equal GPU time across conditions). Also prints the poison-generation speed.
set -euo pipefail
cd "$(dirname "$0")/.."
source ~/jshield-venv/bin/activate
OUT=runs/timing/simclr_$(date +%s)
python scripts/train_simclr.py --train_npz data/cifar10_clean.npz --out_dir $OUT --epochs 5 --warmup 1 --probe_epochs 10
SEC=$(python -c "import csv;r=list(csv.DictReader(open('$OUT/log.csv')));s=[float(x['epoch_seconds']) for x in r[1:]];print(sum(s)/len(s))")
python - <<EOF
sec=$SEC
print(f"\n=== {sec:.1f} s/epoch on this GPU ===")
for mins in (45, 60):
    print(f"  {mins} min of training  ->  EPOCHS={int(mins*60/sec)}")
print("Put the chosen value in gcp/config.sh (EPOCHS) and tell the team (MAE / I-JEPA should match the GPU time).")
EOF
