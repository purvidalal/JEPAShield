## 1. Linear-probe accuracy on clean CIFAR-10 test (mean ± std over seeds)

| Encoder | clean | random | poison_simclr | poison_mae | poison_ijepa | poison_em |
|---|---|---|---|---|---|---|
| SimCLR | 82.33 ± 0.10 (n=3) | 79.75 ± 0.15 (n=3) | 74.85 ± 0.17 (n=3) | 80.32 ± 0.31 (n=3) | 79.24 ± 0.11 (n=3) | 83.25 (n=1) |
| MAE | 78.38 ± 0.27 (n=3) | 77.60 ± 0.14 (n=3) | 75.54 ± 0.21 (n=3) | 74.66 ± 0.45 (n=3) | 75.69 ± 0.54 (n=3) | 72.27 (n=1) |
| I-JEPA | 76.68 ± 1.36 (n=3) | 75.42 ± 0.16 (n=3) | 75.15 ± 0.84 (n=3) | 74.77 ± 1.60 (n=3) | 63.52 ± 0.62 (n=3) | 67.54 (n=1) |

## 2. Accuracy drop Δ vs clean training (points, paired by seed)

| Encoder | random | poison_simclr | poison_mae | poison_ijepa | poison_em |
|---|---|---|---|---|---|
| SimCLR | 2.58 ± 0.22 | 7.48 ± 0.24 ✘ | 2.01 ± 0.39 ✘ | 3.09 ± 0.15 ✘ | -0.92 ✘ (n=1, provisional) |
| MAE | 0.78 ± 0.14 | 2.84 ± 0.37 ✘ | 3.72 ± 0.28 ✘ | 2.69 ± 0.78 ✘ | 6.11 ✔ (n=1, provisional) |
| I-JEPA | 1.26 ± 1.29 | 1.53 ± 1.12 ✘ | 1.91 ± 1.88 ✘ | 13.16 ± 0.78 ✔ | 9.14 ✔ (n=1, provisional) |

✔ / ✘ = beats random noise by ≥ 5 points and ≥ 2 seed std (the proposal's counting rule). Cells with fewer than 3 seeds are provisional: with 1 seed the std can't be estimated, so only the 5-point margin is checked.

**Margin over random noise** (Δ(P→S) − Δ(random→S); the bar is 5.00):

| Encoder | poison_simclr | poison_mae | poison_ijepa | poison_em |
|---|---|---|---|---|
| SimCLR | +4.90 | -0.57 | +0.51 | -3.50 |
| MAE | +2.06 | +2.94 | +1.91 | +5.33 |
| I-JEPA | +0.27 | +0.65 | +11.90 | +7.88 |

## 3. Transfer score T = Δ(P→S) / Δ(S→S)

| Encoder S \ noise built for P | poison_simclr | poison_mae | poison_ijepa |
|---|---|---|---|
| SimCLR | 1.00 | 0.27 | 0.41 |
| MAE | 0.76 | 1.00 | 0.72 |
| I-JEPA | 0.12 | 0.14 | 1.00 |

## 4. Cleanup test (seed 0, all numbers from seed-0 runs)

| Encoder | Cleanup | Clean | Poisoned | Clean + cleanup | Poisoned + cleanup | Poison effect before | Poison effect after | Cost of the cleanup itself |
|---|---|---|---|---|---|---|---|---|
| I-JEPA | jpeg10 | 78.07 | 64.05 | 50.41 | 50.36 | 14.02 | +0.05 | 27.66 |
| MAE | jpeg10 | 78.26 | 74.78 | 57.62 | 57.87 | 3.48 | -0.25 | 20.64 |
| SimCLR | jpeg10 | 82.31 | 74.71 | 70.41 | 70.12 | 7.60 | +0.29 | 11.90 |

Poison effect before = clean − poisoned. Poison effect after = (clean + cleanup) − (poisoned + cleanup): near 0 means the cleanup erased the protection. Cost of the cleanup itself = clean − (clean + cleanup).

## 5. Sanity checks

- Collapse (RankMe < 20): none.
- All runs use the teammate's reported numbers (same evaluate.py code); see README for the loader checks.
- Training budget per run (median GPU-minutes, GPU, epochs): I-JEPA 61 min on NVIDIA L4, 479 epochs; MAE 61 min on L4, 321/332/337/344/345/347/348/349/350 epochs; SimCLR 61 min on L4, 165 epochs.

## 6. Compute used (training runs only)

| Method | Runs | GPU-hours | GPU | Cost on demand | Cost spot |
|---|---|---|---|---|---|
| SimCLR | 18 | 18.4 | L4 | $13.06 | $5.33 |
| MAE | 18 | 18.1 | L4 | $12.86 | $5.25 |
| I-JEPA | 18 | 18.5 | NVIDIA L4 | $13.17 | $5.38 |
| Noise generation: cifar10_poison_em | 1 | 0.2 | NVIDIA L4 | $0.11 | $0.04 |
| Noise generation: cifar10_poison_ijepa | 1 | 0.5 | NVIDIA L4 | $0.37 | $0.15 |
| Noise generation: cifar10_poison_mae | 1 | 0.4 | NVIDIA L4 | $0.32 | $0.13 |
| Noise generation: cifar10_poison_simclr | 1 | 1.5 | NVIDIA L4 | $1.06 | $0.43 |
| **Total on GCP** | | 57.7 | | **$40.94** | $16.72 |

Planned: 66 training runs (45 grid + 21 baseline/cleanup). Done: 54. If the remaining 12 each take ~1 L4-hour: about $9 more on demand ($3 spot), on top of debugging/poison-generation time not logged here. Cap: $150. The real bill is in GCP Billing → Reports; these numbers only count logged training time.
