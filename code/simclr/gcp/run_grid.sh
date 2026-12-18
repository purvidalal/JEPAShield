#!/usr/bin/env bash
# Run ON THE VM (inside tmux). Runs my column of the transfer grid: SimCLR x {clean, random, each poison} x seeds.
#  - Skips runs whose results.json already exists (locally or in the bucket) => safe to re-run any time.
#  - Pulls new poisons from the bucket before every run, so teammates' MAE / I-JEPA poisons are picked up when ready;
#    datasets not uploaded yet are skipped (just re-run later).
#  - Syncs checkpoints/results to the bucket every 5 min; the spot VM's disk survives preemption and
#    gcp/startup.sh restarts this script automatically after the VM is started again.
#  - Powers the VM off when finished (AUTO_SHUTDOWN=1) so it stops billing GPU time.
set -uo pipefail
cd "$(dirname "$0")/.."
source gcp/config.sh
source ~/jshield-venv/bin/activate
mkdir -p logs runs/simclr data
# tells startup.sh to resume this queue after a spot preemption, with the same DATASETS / SEEDS
printf 'export DATASETS=%q SEEDS=%q\n' "$DATASETS" "$SEEDS" > .grid_enabled

# uploads results/encoders/logs only; temporary checkpoints stay on the VM disk (it survives spot preemption)
sync_up() { gcloud storage rsync runs/simclr "$BUCKET/runs/simclr" --recursive --quiet \
              --exclude='.*ckpt\.pt(\.tmp)?$' >/dev/null 2>&1 || true; }
( while true; do sleep 300; sync_up; done ) </dev/null >/dev/null 2>&1 & SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null; sync_up' EXIT

gcloud storage rsync "$BUCKET/runs/simclr" runs/simclr --recursive --quiet >/dev/null 2>&1 || true  # results done elsewhere

for f in cifar10_clean.npz cifar10_test.npz; do
  [[ -f data/$f ]] || gcloud storage cp "$BUCKET/$DATA_DIR/$f" data/ >/dev/null 2>&1 || true
  [[ -f data/$f ]] || { echo "data/$f missing: run gcp/setup_vm.sh first"; exit 1; }
done

# ---- EPOCHS=auto: time 3 epochs once, fix EPOCHS for all SimCLR runs (saved in runs/simclr/epochs.txt) ----
if [[ "$EPOCHS" == "auto" ]]; then
  if [[ ! -f runs/simclr/epochs.txt ]]; then
    echo "[$(date)] timing 3 epochs to pick EPOCHS for ${TRAIN_MINUTES} min/run" | tee -a logs/grid.log
    rm -rf runs/timing
    python scripts/train_simclr.py --train_npz data/cifar10_clean.npz --out_dir runs/timing \
        --epochs 3 --warmup 1 --probe_epochs 1 2>&1 | tee -a logs/timing.log
    python - "$TRAIN_MINUTES" <<'EOF' > runs/simclr/epochs.txt || { rm -f runs/simclr/epochs.txt; echo "timing failed, see logs/timing.log"; exit 1; }
import csv, sys
rows = list(csv.DictReader(open("runs/timing/log.csv")))
sec = sum(float(r["epoch_seconds"]) for r in rows[1:]) / len(rows[1:])   # skip epoch 1 (start-up overhead)
print(max(1, int(float(sys.argv[1]) * 60 / sec)))
EOF
    sync_up
  fi
  EPOCHS=$(cat runs/simclr/epochs.txt)
fi
echo "[$(date)] EPOCHS=$EPOCHS  DATASETS=[$DATASETS]  SEEDS=[$SEEDS]" | tee -a logs/grid.log

# SimCLR-targeted poison: generate it here if the team bucket doesn't have it yet (my noise-loop support piece).
[[ " $DATASETS " == *" poison_simclr "* ]] && { gcloud storage cp -n "$BUCKET/$DATA_DIR/cifar10_poison_simclr.npz" data/ >/dev/null 2>&1 || true; }
if [[ " $DATASETS " == *" poison_simclr "* && ! -f data/cifar10_poison_simclr.npz ]]; then
  echo "[$(date)] generating SimCLR poison" | tee -a logs/grid.log
  python scripts/simclr_poison.py --clean_npz data/cifar10_clean.npz --out_npz data/cifar10_poison_simclr.npz \
      2>&1 | tee -a logs/poison_simclr.log
  [[ -f data/cifar10_poison_simclr.npz ]] && gcloud storage cp data/cifar10_poison_simclr.npz data/cifar10_poison_simclr_meta.json "$BUCKET/$DATA_DIR/"
fi

missing=0
for seed in $SEEDS; do
  for ds in $DATASETS; do
    out=runs/simclr/${ds}_s${seed}
    [[ -f $out/results.json ]] && continue
    gcloud storage cp -n "$BUCKET/$DATA_DIR/cifar10_${ds}.npz" data/ >/dev/null 2>&1 || true
    if [[ ! -f data/cifar10_${ds}.npz ]]; then
      echo "[$(date)] skip $ds (not in $BUCKET/$DATA_DIR yet)" | tee -a logs/grid.log; missing=1; continue
    fi
    echo "[$(date)] start simclr $ds seed $seed" | tee -a logs/grid.log
    python scripts/train_simclr.py --train_npz data/cifar10_${ds}.npz --seed $seed --out_dir $out \
        --epochs $EPOCHS 2>&1 | tee -a logs/${ds}_s${seed}.log
    # share the baseline datasets with the team if nobody has yet (-n never overwrites)
    [[ $ds == clean || $ds == random ]] && gcloud storage cp -n data/cifar10_${ds}.npz "$BUCKET/$DATA_DIR/" >/dev/null 2>&1
    sync_up
  done
done

python scripts/collect_results.py runs/simclr | tee -a logs/grid.log
sync_up
gcloud storage cp runs/simclr/runs_summary.csv "$BUCKET/runs/simclr/" >/dev/null 2>&1 || true

if [[ $missing == 1 ]]; then
  echo "[$(date)] some poisons are not uploaded yet; re-run gcp/run_grid.sh once they are." | tee -a logs/grid.log
fi
rm -f .grid_enabled
if [[ "$AUTO_SHUTDOWN" == "1" ]]; then
  echo "[$(date)] queue finished, powering off" | tee -a logs/grid.log
  sudo shutdown -h +1
fi
