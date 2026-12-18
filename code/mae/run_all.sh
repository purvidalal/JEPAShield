#!/bin/bash
# run_all.sh: reproduces all MAE runs for JEPA-Shield and uploads each to the bucket.
# Every run: 350-epoch cosine schedule, capped at 61 L4 GPU-minutes (matches SimCLR's ~60-min budget).
# Finished runs are skipped and interrupted runs resume from checkpoint, so it is safe to rerun after a spot preemption.

EPOCHS=350

# Each job is DATASET:SEED (the supervised EM poison is a single-seed contrast run)
JOBS="clean:0 random:0 clean:1 random:1 clean:2 random:2
poison_simclr:0 poison_simclr:1 poison_simclr:2
poison_mae:0 poison_mae:1 poison_mae:2
poison_ijepa:0 poison_ijepa:1 poison_ijepa:2
poison_em:0"

for JOB in $JOBS; do
  CONDITION=${JOB%:*}
  SEED=${JOB#*:}
  NAME=${CONDITION}_s${SEED}
  OUT=runs/mae/$NAME

  # Skip runs that already finished
  if [ -f $OUT/results.json ]; then
    echo "=== $NAME already done, skipping ==="
    continue
  fi

  echo "=== Starting $NAME at $(date) ==="
  python3 train_mae.py --train_npz data/cifar10_${CONDITION}.npz --seed $SEED \
    --epochs $EPOCHS --warmup 10 --max_minutes 61 --ckpt_minutes 3 --out_dir $OUT

  # Upload the 3 result files (not checkpoint.pt)
  gcloud storage cp $OUT/encoder.pt $OUT/log.csv $OUT/results.json gs://jepashield-data/runs/mae/$NAME/
  echo "=== Finished and uploaded $NAME at $(date) ==="
done

# Record the planned epoch count (like SimCLR's epochs.txt)
echo $EPOCHS > runs/mae/epochs.txt
gcloud storage cp runs/mae/epochs.txt gs://jepashield-data/runs/mae/epochs.txt
echo "=== ALL RUNS DONE at $(date) ==="