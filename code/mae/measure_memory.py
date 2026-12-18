# measure_memory.py: peak GPU memory of MAE at the exact training settings (report Section 7.1)
# Runs train_mae.py unchanged for 1 epoch (plus evaluation) and prints PyTorch's peak memory.
# Usage (on a GPU machine, same folder as train_mae.py and evaluate.py):
#   python3 measure_memory.py
# For the nvidia-smi number, run this in a second terminal while it trains:
#   nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > mem.log
#   then: sort -n mem.log | tail -1
import sys
import runpy
import torch

# Same arguments as the real runs, but only 1 epoch and a short probe
sys.argv = ['train_mae.py',
            '--train_npz', 'data/cifar10_clean.npz',
            '--seed', '0',
            '--epochs', '1',
            '--warmup', '1',
            '--probe_epochs', '5',
            '--out_dir', 'memtest']

# Run train_mae.py in this same process, so PyTorch's memory counters cover it
runpy.run_path('train_mae.py', run_name='__main__')

# Peak memory over training and evaluation
gigabyte = 1024 ** 3
print('Peak allocated GiB:', round(torch.cuda.max_memory_allocated() / gigabyte, 2))
print('Peak reserved GiB:', round(torch.cuda.max_memory_reserved() / gigabyte, 2))
