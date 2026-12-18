#!/usr/bin/env bash
# Run ON THE VM, inside tmux. Phase 1 of my part: SimCLR on CLEAN CIFAR-10, 3 seeds.
#   1. times 3 epochs on the L4 and fixes EPOCHS for ~TRAIN_MINUTES (60) per run   (first time only)
#   2. trains clean_s0, clean_s1, clean_s2 (checkpoint every 10 min, auto-resume after spot preemption)
#   3. evaluates each (linear probe, k-NN, RankMe) and uploads results + encoders to $BUCKET/runs/simclr/
#   4. prints the mean ± std table and powers the VM off
# Later, for Aniket's poisons:  DATASETS="random poison_simclr ..." bash gcp/run_grid.sh   (same EPOCHS is reused)
cd "$(dirname "$0")/.."
DATASETS="clean" exec bash gcp/run_grid.sh
