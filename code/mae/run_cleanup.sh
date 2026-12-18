#!/bin/bash
# run_cleanup.sh: the MAE JPEG cleanup pair (report Table 5.8) and upload to the bucket.
# Same settings as run_all.sh. Only the training set changes (JPEG quality 10, seed 0).
# Needs data/cifar10_poison_mae_jpeg10.npz and data/cifar10_clean_jpeg10.npz
# (from gs://jepashield-data/datasets/cleanup/).

EPOCHS=350

# Each job is DATASET:SEED
JOBS="poison_mae_jpeg10:0 clean_jpeg10:0"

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

echo "=== ALL CLEANUP RUNS DONE at $(date) ==="
