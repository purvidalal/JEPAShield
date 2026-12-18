# Builds mae_runs/runs_summary.csv for all MAE conditions (report Tables 5.4, 5.5 and 5.8)
# Usage: copy the MAE run folders from the bucket into mae_runs/, then run python3 make_summary.py
#   mkdir -p mae_runs && gcloud storage cp -r "gs://jepashield-data/runs/mae/*" mae_runs/
import os
import json
import csv
import statistics

# Each condition and the seeds it should have
conditions = {
    'clean': [0, 1, 2],
    'random': [0, 1, 2],
    'poison_simclr': [0, 1, 2],
    'poison_mae': [0, 1, 2],
    'poison_ijepa': [0, 1, 2],
    'poison_em': [0],
}


def read_results(folder):
    # Load one run's results.json
    with open(folder + '/results.json') as results_file:
        return json.load(results_file)


def read_last_epoch(folder):
    # Last line of log.csv = final epoch actually trained
    # (remove null bytes, which a preempted VM can leave in the file)
    with open(folder + '/log.csv', errors='ignore') as log_file:
        text = log_file.read().replace('\x00', '')
    lines = text.strip().split('\n')
    return int(lines[-1].split(',')[0])


def std_or_blank(values):
    # Sample std (as in the report); blank if only one seed
    if len(values) < 2:
        return ''
    return statistics.stdev(values)


summary_rows = []
probes_by_condition = {}       # condition -> {seed: probe accuracy}, for the per-seed table
clean_probe_mean = None
random_probe_mean = None

for condition, seeds in conditions.items():
    probes = []
    knns = []
    rankmes = []
    epochs = []
    gpu_minutes = []
    probes_by_seed = {}

    for seed in seeds:
        folder = f'mae_runs/{condition}_s{seed}'
        if not os.path.exists(folder + '/results.json'):
            print(f'WARNING: missing {folder}, skipping it')
            continue
        results = read_results(folder)
        probes.append(results['linear_probe_acc'])
        knns.append(results['knn_acc'])
        rankmes.append(results['rankme'])
        gpu_minutes.append(results['train_gpu_minutes'])
        epochs.append(read_last_epoch(folder))
        probes_by_seed[seed] = results['linear_probe_acc']

    if len(probes) == 0:
        continue
    probes_by_condition[condition] = probes_by_seed

    probe_mean = statistics.mean(probes)
    if condition == 'clean':
        clean_probe_mean = probe_mean
    if condition == 'random':
        random_probe_mean = probe_mean

    # Drop vs clean, paired by seed (only seeds that exist for both)
    paired_drops = []
    for seed, probe in probes_by_seed.items():
        if seed in probes_by_condition['clean']:
            paired_drops.append(probes_by_condition['clean'][seed] - probe)

    summary_rows.append({
        'method': 'mae',
        'train_npz': f'cifar10_{condition}.npz',
        'seeds': len(probes),
        'probe_mean': probe_mean,
        'probe_std': std_or_blank(probes),
        'drop_vs_clean': clean_probe_mean - probe_mean,
        'knn_mean': statistics.mean(knns),
        'knn_std': std_or_blank(knns),
        'rankme': statistics.mean(rankmes),
        'epochs_completed': '/'.join(str(e) for e in epochs),
        'train_gpu_minutes_mean': statistics.mean(gpu_minutes),
        # below_random = margin over random noise in the report
        'below_random': '' if condition in ['clean', 'random'] else random_probe_mean - probe_mean,
        'drop_std': std_or_blank(paired_drops),
    })

# Write the CSV: SimCLR's columns first, then the extra columns
column_names = ['method', 'train_npz', 'seeds', 'probe_mean', 'probe_std', 'drop_vs_clean',
                'knn_mean', 'knn_std', 'rankme', 'epochs_completed', 'train_gpu_minutes_mean',
                'below_random', 'drop_std']
with open('mae_runs/runs_summary.csv', 'w', newline='') as output_file:
    writer = csv.DictWriter(output_file, fieldnames=column_names)
    writer.writeheader()
    for row in summary_rows:
        writer.writerow(row)

# Print a readable version (Table 5.4)
print('\nTable 5.4: MAE linear probe, mean ± sample std')
for row in summary_rows:
    std_text = f"{row['probe_std']:.2f}" if row['probe_std'] != '' else '-'
    drop_std_text = f"{row['drop_std']:.2f}" if row['drop_std'] != '' else '-'
    below_text = f"{row['below_random']:+.2f}" if row['below_random'] != '' else '-'
    print(f"{row['train_npz']:<26} seeds {row['seeds']} | probe {row['probe_mean']:.2f} ± {std_text} | "
          f"drop {row['drop_vs_clean']:.2f} ± {drop_std_text} | margin {below_text} | "
          f"kNN {row['knn_mean']:.2f} | RankMe {row['rankme']:.1f} | epochs {row['epochs_completed']}")

# Per-seed probe accuracy (Table 5.5)
print('\nTable 5.5: per-seed linear probe')
for condition, probes_by_seed in probes_by_condition.items():
    seed_texts = []
    for seed in [0, 1, 2]:
        if seed in probes_by_seed:
            seed_texts.append(f'{probes_by_seed[seed]:.2f}')
        else:
            seed_texts.append('-')
    print(f"{condition:<16} " + '  '.join(seed_texts))

# JPEG cleanup pair (Table 5.8), printed only if both runs are present
cleanup_runs = ['poison_mae_jpeg10_s0', 'clean_jpeg10_s0']
if all(os.path.exists(f'mae_runs/{name}/results.json') for name in cleanup_runs):
    print('\nTable 5.8: JPEG-10 cleanup (seed 0)')
    for name in cleanup_runs:
        results = read_results(f'mae_runs/{name}')
        print(f"{name:<22} probe {results['linear_probe_acc']:.2f} | kNN {results['knn_acc']:.2f} | "
              f"RankMe {results['rankme']:.1f} | final loss {results['final_loss']:.3f}")
