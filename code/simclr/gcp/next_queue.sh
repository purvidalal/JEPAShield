#!/usr/bin/env bash
# Run ON THE VM, in a second tmux window, while a run_grid.sh queue is still going:
#   bash gcp/next_queue.sh "poison_em"
# Waits for the current queue to finish, cancels its automatic power-off, installs updated code
# from ~/jshield_code_next.tgz (if present), then starts run_grid.sh with the next DATASETS.
set -uo pipefail
NEXT="${1:?usage: next_queue.sh \"dataset1 dataset2 ...\"}"
D=~/Jepa-Shield
echo "[$(date)] waiting for the current run_grid.sh queue to finish (next: $NEXT)"
while pgrep -f "^bash /home/[^ ]*/gcp/run_grid\.sh$" >/dev/null; do sleep 5; done
sudo shutdown -c 2>/dev/null && echo "[$(date)] cancelled the scheduled power-off"
if [[ -f ~/jshield_code_next.tgz ]]; then
  tar xzf ~/jshield_code_next.tgz -C "$D" && rm ~/jshield_code_next.tgz && echo "[$(date)] code updated"
fi
cd "$D" && DATASETS="$NEXT" exec bash gcp/run_grid.sh
