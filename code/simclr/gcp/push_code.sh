#!/usr/bin/env bash
# Run on your LAPTOP. Copies the code (not data/runs/venv) to ~/Jepa-Shield on the VM. Re-run after editing code.
# The VM has no public IP (Columbia policy), so this goes through the IAP tunnel.
set -euo pipefail
cd "$(dirname "$0")/.."
source gcp/config.sh
SSH=(gcloud compute ssh "$VM_NAME" --zone="$ZONE" --tunnel-through-iap --quiet)
TGZ=$(mktemp -t jshield_code).tgz
# list exactly what to send (exclude patterns like 'data*' also matched jshield/data.py on macOS tar)
COPYFILE_DISABLE=1 tar czf "$TGZ" --exclude='__pycache__' --exclude='*.pyc' gcp jshield scripts
gcloud compute scp "$TGZ" "$VM_NAME":~/jshield_code.tgz --zone="$ZONE" --tunnel-through-iap --quiet
"${SSH[@]}" --command="mkdir -p ~/Jepa-Shield && tar xzf ~/jshield_code.tgz -C ~/Jepa-Shield 2>/dev/null && rm ~/jshield_code.tgz"
rm -f "$TGZ"
# CIFAR-10 is fetched on the VM from the team bucket (fast); copying it through the IAP tunnel would be slow.
echo "code copied to $VM_NAME:~/Jepa-Shield"
