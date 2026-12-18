#!/usr/bin/env bash
# VM startup script (runs as root on every boot). If the grid was running when a spot VM was preempted,
# restart it in tmux as the user who started it; training resumes from the last 10-minute checkpoint.
# Finds the user by the flag file, so it also works with OS Login usernames (e.g. name_gmail_com).
FLAG=$(ls /home/*/Jepa-Shield/.grid_enabled 2>/dev/null | head -1)
[[ -n "$FLAG" ]] || exit 0
D=$(dirname "$FLAG")
U=$(stat -c %U "$D")
for i in $(seq 1 60); do nvidia-smi >/dev/null 2>&1 && break; sleep 10; done
# Restore the queue's DATASETS/SEEDS: saved in the flag file by run_grid.sh, or (older runs, empty flag)
# from the VM metadata key grid-datasets. Without this the queue would fall back to DATASETS=clean.
ENV=""
if [[ -s "$FLAG" ]]; then
  ENV="source $FLAG;"
else
  MD=$(curl -sf -H 'Metadata-Flavor: Google' \
       http://metadata.google.internal/computeMetadata/v1/instance/attributes/grid-datasets || true)
  [[ -n "$MD" ]] && ENV="export DATASETS=\"$MD\";"
fi
su - "$U" -c "tmux new-session -d -s grid '$ENV bash $D/gcp/run_grid.sh; bash'"
