#!/usr/bin/env bash
# Local end-to-end test on a 2,000-image CIFAR-10 subset (Mac: uses Apple-GPU "mps" or CPU).
# Exercises every piece the GCP job uses: data prep -> SimCLR poison -> SimCLR training on 3 sets -> eval -> summary.
# Numbers are meaningless at this size; the point is that nothing crashes. Takes a few minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
D=data_smoke
R=runs_smoke/simclr

python scripts/prepare_data.py --subset 2000 --root $D
python scripts/simclr_poison.py --clean_npz $D/cifar10_clean.npz --out_npz $D/cifar10_poison_simclr.npz \
  --outer_iters 2 --train_steps 3 --pgd_steps 2 --batch 256 --depth 4

for ds in clean random poison_simclr; do
  python scripts/train_simclr.py --train_npz $D/cifar10_$ds.npz --clean_npz $D/cifar10_clean.npz \
    --test_npz $D/cifar10_test.npz --out_dir $R/${ds}_s0 --seed 0 \
    --epochs 3 --warmup 1 --batch 256 --depth 4 --probe_epochs 20
done

# resume test: start a run, stop it after a few seconds of training via --max_minutes, then resume
python scripts/train_simclr.py --train_npz $D/cifar10_clean.npz --clean_npz $D/cifar10_clean.npz \
  --test_npz $D/cifar10_test.npz --out_dir $R/resume_s0 --epochs 4 --warmup 1 --batch 256 --depth 4 \
  --probe_epochs 5 --max_minutes 0.001
python scripts/train_simclr.py --train_npz $D/cifar10_clean.npz --clean_npz $D/cifar10_clean.npz \
  --test_npz $D/cifar10_test.npz --out_dir $R/resume_s0 --epochs 4 --warmup 1 --batch 256 --depth 4 \
  --probe_epochs 5

python scripts/collect_results.py $R
echo "SMOKE TEST PASSED"
