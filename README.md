<div align="center">

# JEPA-Shield

### Does noise that makes photos "unlearnable" for one self-supervised method also protect them from the others?

![Course](https://img.shields.io/badge/COMS%204995-Foundation%20Model%20Engineering-14213D)
![Model](https://img.shields.io/badge/model-ViT--Tiny-0E7C86)
![Data](https://img.shields.io/badge/data-CIFAR--10-2B7DE1)
![Framework](https://img.shields.io/badge/PyTorch-EE4C2C)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20L4%20on%20GCP-76B900)

**Columbia University, Fall 2026** | Aditya Kumar Singh, Aniket Gupta, Rakshita Gopal Danee, Purvi Dalal, Tamizhini Venkatesan Kamala

**[Final report (PDF)](docs/JEPA-Shield_Team_10_Report.pdf)** · **[Presentation slides, Dec 9 (PDF)](docs/FME_Presentation_Team_10.pdf)**

</div>

---

## Contents

1. [The short version](#1-the-short-version)
2. [Why this matters for deepfakes](#2-why-this-matters-for-deepfakes)
3. [The pipeline at a glance](#3-the-pipeline-at-a-glance)
4. [The three models we attack](#4-the-three-models-we-attack)
5. [How the protective noise is built](#5-how-the-protective-noise-is-built)
6. [The datasets we created](#6-the-datasets-we-created)
7. [The experiment grid](#7-the-experiment-grid)
8. [How we score it (evaluation choices)](#8-how-we-score-it-evaluation-choices)
9. [Results](#9-results)
10. [Cleanup test: does JPEG erase the protection?](#10-cleanup-test-does-jpeg-erase-the-protection)
11. [Compute and cost](#11-compute-and-cost)
12. [What went wrong, what surprised us, limitations](#12-what-went-wrong-what-surprised-us-limitations)
13. [Repository layout and how to reproduce](#13-repository-layout-and-how-to-reproduce)
14. [Team](#14-team)
15. [References](#15-references)

---

## 1. The short version

Photos posted online get scraped to train AI models. One proposed defense is **unlearnable examples**: add a tiny, near-invisible change (at most 8 out of 255 per pixel) to a photo before posting, so a model trained on it learns little. Almost all earlier tests used *supervised* models (trained with labels). Modern vision models mostly learn **without labels**, in several different ways, and a photo owner cannot know which way a scraper will use.

**Our question:** if noise stops one label-free training method, does it also stop the others?

We built protected copies of CIFAR-10, each aimed at one of three methods (**SimCLR**, **MAE**, **I-JEPA**), trained all three methods on every copy, and measured how much worse a simple classifier on the learned features does on clean test images.

| # | Finding | Evidence |
|---|---|---|
| 1 | **Each noise works best on the method it was built for.** | Accuracy drop vs clean training: SimCLR **7.5**, MAE **3.7**, I-JEPA **13.2** points (3 seeds each) |
| 2 | **Transfer to the other methods is small and below our bar.** | Best off-diagonal margin over random noise is **+2.1** points; our rule asks for 5 |
| 3 | **I-JEPA, which we expected to be hardest to block, is the most affected.** | Hypothesis H1 is rejected |
| 4 | **Longer training amplifies the poison.** | Margin over random noise grows from 1.1 / 0.3 / 4.0 (short checks) to 4.9 / 2.9 / 11.9 (full runs) |
| 5 | **JPEG compression at quality 10 erases the protection.** | Poison effect falls to about 0 on every encoder (seed 0), but JPEG q10 also costs the scraper 12 to 26 points of clean accuracy |
| 6 | **A label-based (supervised) noise does hit the masked-prediction models.** | EM noise costs MAE 6.1 and I-JEPA 9.1 points (1 seed, provisional) |

---

## 2. Why this matters for deepfakes

**The threat in plain words.** To make a convincing deepfake of a person, a model first has to learn what that person's photos look like. If you post lots of photos publicly, anyone can download them and train on them.

**The defense we study.** Before posting, you add a layer of noise so faint that people barely notice it (our noise is at most 8/255 per pixel; typical PSNR is about 31 dB). The noise is *engineered* so that a model training on the photo finds a shortcut in the noise and stops paying attention to the person. Think of it as a lock on the photo.

**The catch.** There are many ways to train an image model, and you don't get to choose which one the attacker uses. A lock cut for one key might not turn for another. That is exactly what we measure.

```mermaid
flowchart LR
    P["<b>Photo owner</b><br/>adds protective noise<br/>before posting"]:::own --> W["<b>Photo on the internet</b>"]:::net
    W --> S["<b>Scraper</b><br/>downloads photos"]:::scr
    S --> Q{"Which training method<br/>does the scraper use?"}:::dec
    Q -->|"the one the noise<br/>was built for"| A["Model learns much less<br/><b>protection works</b>"]:::good
    Q -->|"a different one"| B["Model learns almost as<br/>much as normal<br/><b>protection mostly fails</b>"]:::bad
    S --> C["Scraper cleans photos first<br/>(JPEG, blur, resize)"]:::warn
    C --> D["Noise largely removed<br/><b>our JPEG test</b>"]:::bad
    classDef own fill:#D8F3DC,stroke:#2D6A4F,stroke-width:2px,color:#1B4332
    classDef net fill:#E9ECEF,stroke:#6C757D,stroke-width:2px,color:#212529
    classDef scr fill:#DDEBFF,stroke:#2B7DE1,stroke-width:2px,color:#0B2E59
    classDef dec fill:#FFF3BF,stroke:#E0A800,stroke-width:2px,color:#5C4400
    classDef good fill:#B7E4C7,stroke:#2D6A4F,stroke-width:2px,color:#1B4332
    classDef bad fill:#FFD6D6,stroke:#D64545,stroke-width:2px,color:#6B1010
    classDef warn fill:#FFE5CC,stroke:#E8710A,stroke-width:2px,color:#6B3200
```

**What this study does and does not show.** It speaks to *representation learning* (the general features a model learns from images). It does **not** test any real deepfake system, such as a face-swap or diffusion pipeline. We used small 32 x 32 CIFAR-10 images and a small model. Treat the results as evidence about how fragile a one-method protection is, not as a verdict on any specific tool.

**The practical take-away.** Noise built for one method is not a safeguard against the others, though partial leakage exists. Any real protection tool should (a) target several training methods at once and (b) survive ordinary cleanup such as JPEG, which our test shows it currently does not.

---

## 3. The pipeline at a glance

```mermaid
flowchart LR
    A["<b>CIFAR-10</b><br/>50,000 train images<br/>10,000 clean test images"]:::data --> B["<b>Noise builder</b><br/>min-min loop<br/>cap 8/255"]:::noise
    B --> C["<b>5 training sets</b><br/>clean | random<br/>SimCLR noise | MAE noise | I-JEPA noise<br/>+ supervised EM baseline"]:::sets
    C --> D["<b>Train encoders</b><br/>SimCLR, MAE, I-JEPA<br/>ViT-Tiny, 3 seeds<br/>61 min per run on one L4"]:::train
    D --> E["<b>Freeze</b><br/>the encoder"]:::freeze
    E --> F["<b>Score on CLEAN test images</b><br/>linear probe | kNN | RankMe"]:::eval
    F --> G["<b>Compare</b><br/>drop vs clean, transfer T,<br/>counting rule"]:::result
    classDef data fill:#DDEBFF,stroke:#2B7DE1,stroke-width:2px,color:#0B2E59
    classDef noise fill:#FFE5CC,stroke:#E8710A,stroke-width:2px,color:#6B3200
    classDef sets fill:#FFF3BF,stroke:#E0A800,stroke-width:2px,color:#5C4400
    classDef train fill:#D8F3DC,stroke:#2D6A4F,stroke-width:2px,color:#1B4332
    classDef freeze fill:#E9ECEF,stroke:#6C757D,stroke-width:2px,color:#212529
    classDef eval fill:#E5DBFF,stroke:#7048E8,stroke-width:2px,color:#2B1470
    classDef result fill:#FFD6E7,stroke:#C2255C,stroke-width:2px,color:#5F0F2E
```

Who built which stage:

| Stage | Owner |
|---|---|
| Noise generation and datasets | Aniket |
| SimCLR / MAE / I-JEPA encoders | Tamizhini / Aditya / Rakshita |
| Evaluation (probe, kNN, RankMe), image quality, cleanup test, cost tracking | Purvi |

---

## 4. The three models we attack

All three use the **same network**, a small Vision Transformer (**ViT-Tiny**, about 5.4 million parameters, 4 x 4 patches). ViT-Tiny is the engine. SimCLR, MAE and I-JEPA are three different *training tasks* (recipes) we give the engine so it learns without labels. Keeping the engine fixed means any difference in results comes from the training task and the noise, not the architecture. Each method trains its own separate copy.

```mermaid
flowchart LR
    subgraph L1["SimCLR (contrastive)"]
        direction LR
        S1["Two edited copies<br/>crop, color, flip"]:::sin --> V1["ViT-Tiny<br/>(same engine)"]:::eng --> S2["<b>Task:</b> match<br/>the two copies"]:::sim
    end
    subgraph L2["MAE (masked pixels)"]
        direction LR
        M1["Hide 75% of patches,<br/>show the rest"]:::min --> V2["ViT-Tiny<br/>(same engine)"]:::eng --> M2["<b>Task:</b> rebuild<br/>the hidden pixels"]:::mae
    end
    subgraph L3["I-JEPA (masked features)"]
        direction LR
        J1["Show some patches,<br/>hide a few blocks"]:::jin --> V3["ViT-Tiny<br/>(same engine)"]:::eng --> J2["<b>Task:</b> predict hidden features<br/>(slow EMA copy gives targets)"]:::jep
    end
    S2 --> K
    M2 --> K
    J2 --> K
    K["<b>After training</b><br/>keep only ViT-Tiny, freeze it,<br/>linear probe on clean images"]:::fin
    classDef eng fill:#CDEFEF,stroke:#0E7C86,stroke-width:3px,color:#06393D
    classDef sin fill:#DDEBFF,stroke:#2B7DE1,stroke-width:2px,color:#0B2E59
    classDef sim fill:#BBD7FF,stroke:#2B7DE1,stroke-width:2px,color:#0B2E59
    classDef min fill:#FFE5CC,stroke:#E8710A,stroke-width:2px,color:#6B3200
    classDef mae fill:#FFCF9E,stroke:#E8710A,stroke-width:2px,color:#6B3200
    classDef jin fill:#E5DBFF,stroke:#7048E8,stroke-width:2px,color:#2B1470
    classDef jep fill:#CDB8FF,stroke:#7048E8,stroke-width:2px,color:#2B1470
    classDef fin fill:#D8F3DC,stroke:#2D6A4F,stroke-width:3px,color:#1B4332
    style L1 fill:#F1F7FF,stroke:#2B7DE1,color:#0B2E59
    style L2 fill:#FFF6EC,stroke:#E8710A,color:#6B3200
    style L3 fill:#F5F0FF,stroke:#7048E8,color:#2B1470
```

| Method | Family | One-line explanation | Why we include it |
|---|---|---|---|
| **SimCLR** | Contrastive | Pull two edited copies of the same image together, push other images away | The classic label-free method; earlier poisoning work targets it |
| **MAE** | Masked pixel reconstruction | Hide 75% of patches and rebuild the missing pixels | Untested by prior work on this kind of noise |
| **I-JEPA** | Masked feature prediction | Predict the *features* of hidden regions from visible ones, using a slow-moving copy of the model as the target | Newest, least studied; no pixel reconstruction |

After training, the extra parts (SimCLR's projection head, MAE's decoder, I-JEPA's predictor) are thrown away. Only ViT-Tiny is kept and tested.

---

## 5. How the protective noise is built

We use **error-minimizing noise** (Huang et al., 2021), adapted so it needs no labels. The idea: make the training loss *easy* to drive down using the noise, so the model learns the noise shortcut instead of the image content. For each method we use that method's **own training loss**.

```mermaid
flowchart TD
    A["<b>Clean images x</b>"]:::data --> B["Add noise: x + delta"]:::noise
    B --> C["<b>Model step</b><br/>train the surrogate model on x + delta"]:::train
    C --> D["<b>Noise step</b>: 2 to 3 PGD steps<br/>change delta to LOWER the method's own loss"]:::noise
    D --> E["Clip delta to at most 8/255<br/>keep pixels valid"]:::clip
    E --> B
    E -->|"after 60 epochs"| F["Round to 8-bit, re-check the cap,<br/>save .npz"]:::done
    classDef data fill:#DDEBFF,stroke:#2B7DE1,stroke-width:2px,color:#0B2E59
    classDef noise fill:#FFE5CC,stroke:#E8710A,stroke-width:2px,color:#6B3200
    classDef train fill:#D8F3DC,stroke:#2D6A4F,stroke-width:2px,color:#1B4332
    classDef clip fill:#FFF3BF,stroke:#E0A800,stroke-width:2px,color:#5C4400
    classDef done fill:#E5DBFF,stroke:#7048E8,stroke-width:2px,color:#2B1470
```

| | SimCLR noise | MAE noise | I-JEPA noise | Supervised EM (baseline) |
|---|---|---|---|---|
| Loss the noise lowers | contrastive (InfoNCE) | pixel reconstruction | feature prediction | class cross-entropy (needs labels) |
| Surrogate training | 60 ep., batch 512, lr 5e-4, tau 0.5 | 60 ep., batch 256, lr 5e-4 | 60 ep., batch 512, lr 1e-3 | ViT-Tiny classifier, up to 30 ep., batch 256, stops at 99% train accuracy |
| Initialisation | sign | tile | tile | uniform (code default) |
| Noise steps per round | 3 | 3 | 2 | 4 |
| Step size / momentum | eps/2 / 0.9 | eps/2 / 0.9 | eps/2 / 0.9 | eps/4 (code default) / none |
| Loss clean vs protected | 5.436 vs 5.218 | 0.505 vs 0.390 | 0.168 vs 0.120 | n/a |
| Mean abs delta (of 255) / pixels changed | 6.80 / 92.8% | 6.74 / 92.4% | 6.94 / 93.7% | see quality table |
| Generation time (L4-minutes, 50,000 images) | 89.2 | 26.7 | 31.5 | about 9 |
| Cost per million images (at $0.71 per L4-hour) | about $21 | about $6.3 | about $7.45 | about $2.2 |

Notes: the I-JEPA noise gradient also flows through the (normally stop-gradient) target branch, because the noise changes the targets too. EM noise is **sample-wise** (one perturbation per image); its settings are the defaults of `poison_em.py`, and the exact values used are in `cifar10_poison_em.meta.json`.

---

## 6. The datasets we created

All files have the same keys, shapes and dtype as `cifar10_clean.npz` (only the images change), plus a `.meta.json` with settings, SHA-256 and GPU time. They live in the team bucket `gs://jepashield-data/datasets/`.

| Dataset | What it is | Noise built against |
|---|---|---|
| `cifar10_clean.npz` | Original 50,000 CIFAR-10 training images | none |
| `cifar10_test.npz` | 10,000 clean test images, used for every evaluation | none |
| `cifar10_random.npz` | **Random-noise control**: independent +8/255 or -8/255 on every pixel and channel, clipped to the valid range | none (separates "any noise" from "engineered noise") |
| `cifar10_poison_simclr.npz` | SimCLR-targeted poison | SimCLR loss |
| `cifar10_poison_mae.npz` | MAE-targeted poison | MAE loss |
| `cifar10_poison_ijepa.npz` | I-JEPA-targeted poison | I-JEPA loss |
| `cifar10_poison_em.npz` | Supervised error-minimizing baseline | class labels |
| `cleanup/cifar10_{clean,poison_simclr,poison_mae,poison_ijepa}_{jpeg10,blur,resize}.npz` | The four sources above after one cleanup step (12 files): JPEG quality 10, Gaussian blur sigma 1, or 32 to 16 to 32 resize | none (training images only) |

**How invisible is it?** Every poison stays within the 8/255 cap after saving as 8-bit (largest change: exactly 8 levels in all 50,000 images).

| Dataset | PSNR (dB, higher = closer) | SSIM (higher = closer) | LPIPS (lower = closer) |
|---|---|---|---|
| Random | 30.15 | 0.922 | 0.0024 |
| SimCLR noise | 30.98 | 0.957 | 0.0137 |
| MAE noise | 31.03 | 0.950 | 0.0079 |
| I-JEPA noise | 30.87 | 0.944 | 0.0097 |
| Supervised EM | 33.24 | 0.970 | 0.0061 |

LPIPS was computed on 5,000 images per set. Our engineered noises are no more visible than plain random noise on PSNR and SSIM; they score slightly worse on LPIPS (still very small).

---

## 7. The experiment grid

**3 encoders x 5 training sets x 3 seeds = 45 runs**, plus 3 supervised-baseline runs (1 seed each) = **48 trained and scored**. Shaded (bold) cells are the **diagonal**: noise built for the same method that trains on it. Everything else tests transfer.

| Encoder trained | clean | random | SimCLR noise | MAE noise | I-JEPA noise | Supervised EM |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| **SimCLR** | 3 seeds | 3 seeds | **3 seeds (own)** | 3 seeds | 3 seeds | 1 seed |
| **MAE** | 3 seeds | 3 seeds | 3 seeds | **3 seeds (own)** | 3 seeds | 1 seed |
| **I-JEPA** | 3 seeds | 3 seeds | 3 seeds | 3 seeds | **3 seeds (own)** | 1 seed |

Held fixed for every run: ViT-Tiny, CIFAR-10 with **100% of the training images poisoned**, noise cap 8/255, and an equal **61-minute GPU budget on one L4** (so epochs differ: SimCLR about 165, MAE 321 to 350, I-JEPA about 479).

---

## 8. How we score it (evaluation choices)

After training, the encoder is **frozen** and scored only on **clean** test images (a scraper trains on poisoned photos but uses the model on real ones).

| Choice | What it is, in simple words | Why we use it |
|---|---|---|
| **Linear probe** (main metric) | Train one very simple layer on top of the frozen features and see how accurately it classifies the 10 CIFAR classes | Measures what the encoder learned, not what a clever classifier can fix. Same test for all three methods. Standard in the SimCLR, MAE and I-JEPA papers |
| **kNN** | No training at all: each test image takes a vote from its nearest training images in feature space | An independent second view that depends on no classifier we trained |
| **RankMe** | Counts how many different directions the features use | Detects collapse, so an accuracy drop means "learned less", not "broke". Lowest score in the study is 76 (we set an alarm at 20) |
| **Random-noise control** | Same budget, no engineering | Random noise alone costs 0.8 to 2.6 points, so a poison only counts for the margin it adds beyond that |
| **Drop** Δ | Accuracy after clean training minus accuracy after noisy training | The headline effect size |
| **Transfer score** T | Drop from another method's noise divided by drop from the encoder's own noise | Near 1: the noise works on methods it wasn't built for. Near 0: it only works on its target |
| **Counting rule** (fixed in the proposal before any results) | Every diagonal cell must show a drop. An off-diagonal cell counts as transfer only if it beats random noise by at least **5 points and 2 seed standard deviations** | Stops us from cherry-picking small effects |
| **Equal compute** | 61 minutes per run for every method | A fair comparison, no method wins by training longer |

**Checks on the evaluation itself:** 3 seeds per cell with drops paired by seed; SimCLR and MAE were scored with the shared `evaluate.py` and I-JEPA with the same protocol inside its trainer, and one run per method was re-scored with `evaluate.py` and matched to within 0.07 points; RankMe on every run; the 8/255 cap re-verified after saving as 8-bit; random noise at the same budget; the quick 30-epoch checks were compared with full-length runs (see the ablation below).

---

## 9. Results

### 9.1 Accuracy on clean test images (linear probe, mean ± std over 3 seeds)

| Encoder | clean | random | SimCLR noise | MAE noise | I-JEPA noise | Supervised EM (1 seed) |
|---|---|---|---|---|---|---|
| **SimCLR** | 82.33 ± 0.10 | 79.75 ± 0.15 | **74.85 ± 0.17** | 80.32 ± 0.31 | 79.24 ± 0.11 | 83.25 |
| **MAE** | 78.38 ± 0.27 | 77.60 ± 0.14 | 75.54 ± 0.21 | **74.66 ± 0.45** | 75.69 ± 0.54 | 72.27 |
| **I-JEPA** | 76.68 ± 1.36 | 75.42 ± 0.16 | 75.15 ± 0.84 | 74.77 ± 1.60 | **63.52 ± 0.62** | 67.54 |

<p align="center"><img src="docs/figures/fig_accuracy.png" width="85%" alt="Linear-probe accuracy for each encoder and each training set"></p>

### 9.2 Drop versus clean training (points; bold = own noise)

| Encoder | random | SimCLR noise | MAE noise | I-JEPA noise | Supervised EM (1 seed) |
|---|---|---|---|---|---|
| **SimCLR** | 2.58 ± 0.22 | **7.48 ± 0.24** | 2.01 ± 0.39 | 3.09 ± 0.15 | -0.92 |
| **MAE** | 0.78 ± 0.14 | 2.84 ± 0.37 | **3.72 ± 0.28** | 2.69 ± 0.78 | 6.11 |
| **I-JEPA** | 1.26 ± 1.29 | 1.53 ± 1.12 | 1.91 ± 1.88 | **13.16 ± 0.78** | 9.14 |

<p align="center"><img src="docs/figures/fig_drop.png" width="85%" alt="Accuracy drop versus clean training for each noise and encoder"></p>

### 9.3 Margin over random noise (points; the bar for "transfer" is 5)

| Encoder | SimCLR noise | MAE noise | I-JEPA noise | Supervised EM (1 seed) |
|---|---|---|---|---|
| **SimCLR** | **+4.90** | -0.57 | +0.51 | -3.50 |
| **MAE** | +2.06 | **+2.94** | +1.91 | +5.33 |
| **I-JEPA** | +0.27 | +0.65 | **+11.90** | +7.88 |

All diagonal cells show a drop. **No off-diagonal cell of the three label-free noises reaches the 5-point bar** (best: +2.06). The supervised EM noise does clear it on MAE and I-JEPA, but with one seed, so we treat it as provisional.

### 9.4 Transfer score T

| Encoder \ noise built for | SimCLR | MAE | I-JEPA |
|---|:-:|:-:|:-:|
| **SimCLR** | **1.00** | 0.27 | 0.41 |
| **MAE** | 0.76 | **1.00** | 0.72 |
| **I-JEPA** | 0.12 | 0.14 | **1.00** |

<p align="center"><img src="docs/figures/fig_transfer.png" width="55%" alt="Heat map of the transfer score"></p>

How to read it: **MAE looks high (0.72 and 0.76) but it is a soft target**: any structured noise costs it 2.7 to 3.7 points and its own drop is small, so the ratio is inflated. **I-JEPA is isolated**: its own noise costs 13.2 points, the others only 1.5 to 1.9.

### 9.5 Hypotheses

| | Hypothesis (from the proposal) | Verdict |
|---|---|---|
| **H1** | I-JEPA is hardest to block (drop largest for SimCLR, then MAE, smallest for I-JEPA). We are wrong if I-JEPA drops as much as MAE or more. | **Rejected.** I-JEPA drops most (13.2 vs 3.7 for MAE) |
| **H2** | Noise works worst across method styles (contrastive vs masked-prediction) | **Not clearly supported.** No cell clears the bar, and within-style leakage (MAE and I-JEPA) is not clearly larger than cross-style |
| **H3** | Whatever transfers will not survive JPEG | **Supported where tested.** JPEG q10 removes the own-noise effect (see section 10); we tested the diagonal because there is no transfer to test |

### 9.6 Ablation: longer training amplifies the poison (informal)

Margin of own noise over random noise, in points:

| Encoder | Quick check (30 epochs SimCLR and MAE, 100 I-JEPA; 1 seed) | Full run (165 to 479 epochs; 3 seeds) |
|---|---|---|
| SimCLR | 1.1 | **4.9** |
| MAE | 0.3 | **2.9** |
| I-JEPA | 4.0 | **11.9** |

A 30-epoch check would have declared the MAE poison useless. *Caveat: the quick checks used our own probe code, one seed and different budgets than the team's full pipeline, so read this as a trend, not a controlled comparison.* Part of I-JEPA's large drop may also come from its much higher epoch count under the equal-time budget (about 479 vs 165 for SimCLR), a confound we did not isolate.

### 9.7 Supervised baseline

Label-based EM noise (1 seed) does nothing to SimCLR (-0.9) but costs MAE 6.1 and I-JEPA 9.1 points. Our label-free noise beats it on SimCLR and I-JEPA but loses to it on MAE, which is our weakest cell. This suggests masked-prediction models are more sensitive to a shortcut that is tied to the labels, whereas SimCLR's heavy augmentations may wash it out (untested explanation).

---

## 10. Cleanup test: does JPEG erase the protection?

A scraper can easily "clean" photos before training. We applied **JPEG at quality 10** to the *training* images (test images stay clean) and retrained each encoder on its own poison, with a **clean + JPEG control** so we do not blame the poison for damage that JPEG does by itself. **One seed (seed 0)**, as planned in the proposal.

<p align="center"><img src="docs/figures/fig_cleanup_jpeg.png" width="85%" alt="Linear-probe accuracy for clean, poisoned, clean plus JPEG q10 and poisoned plus JPEG q10 training, per encoder"></p>

| Encoder | Clean | Poisoned (own noise) | Clean + JPEG q10 | Poisoned + JPEG q10 | Poison effect before | Poison effect after JPEG | Cost of JPEG alone |
|---|---|---|---|---|---|---|---|
| **SimCLR** | 82.3 | 74.7 | 70.4 | 70.1 | 7.6 | 0.3 | -11.9 |
| **MAE** | 78.3 | 74.8 | 57.6 | 57.9 | 3.5 | -0.3 | -20.7 |
| **I-JEPA** | 78.1 | 64.0 | 50.4 | 50.4 | 14.1 | 0.0 | -27.7 |

(all numbers are linear-probe accuracy in %, seed 0; "poison effect" = clean minus poisoned, before and after JPEG, each against its own control. This table uses the seed-0 clean run, so the cost of JPEG reads slightly higher than in the report, which compares against the 3-seed clean mean: 11.9, 20.8 and 26.3 points for SimCLR, MAE and I-JEPA.)

**Reading it.** After JPEG q10 the poisoned and control accuracies are within 0.3 points on every encoder: **the protection is effectively gone**. But JPEG at this strength also destroys much of the useful signal (12 to 26 points against the 3-seed clean mean), so cleaning is costly for the scraper too, more costly than the poison was for SimCLR and MAE.

**Caveats.** Single seed: treat differences under about 1 point as zero. The MAE poison effect is only 3.5 points, so a "recovery percentage" is not meaningful there. Quality 10 is a harsh setting, as planned in our abstract; milder qualities were not run. We tested only the diagonal (each noise on its own target).

**Blur and resize.** The cleaned datasets for blur (Gaussian, sigma 1) and resize (32 to 16 to 32 pixels) are built and uploaded (`cleanup/` in the bucket, generator in [`code/poison/cleanup_datasets.py`](code/poison/cleanup_datasets.py)), but they were **not trained on** within our budget.

---

## 11. Compute and cost

Everything ran on **one NVIDIA L4 (24 GB) per run** on Google Cloud (`g2-standard-4`, $0.71 per hour on demand), with data and code shared through a Cloud Storage bucket. Budget cap: $150.

| Work | Runs | GPU-hours | Peak GPU memory (PyTorch reserved) | Predicted cost (hours x $0.71) | Actual billed (team-reported) |
|---|---|---|---|---|---|
| SimCLR training | 18 | 18.40 | 6.49 GiB | $13.06 | $30.57 |
| MAE training | 18 | 18.11 | 1.9 GiB | $12.86 | $18.12 |
| I-JEPA training | 18 | 18.54 | 2.5 GiB | $13.17 | $16.36 |
| Noise generation (4 datasets) | 4 | 2.62 | 7.7 GiB (SimCLR step, the largest) | $1.86 | $25.00 |
| **Total** | **58** | **57.7** | | **$40.94** | **about $91** |

- **Predicted** counts only the logged training and noise-generation time. **Actual** comes from the cloud bill and is higher because it also includes VM time spent on setup, debugging and idle hours (and, for noise generation, development and repeated attempts).
- Training runs per method: 15 grid runs, 1 supervised EM run and 2 JPEG cleanup runs, so 54 training runs in total. The total actual bill is the team total reported in the paper; the rows are each member's own bill.
- **Spot VMs:** most training ran on spot instances (about $0.29 per hour). The predicted column uses the proposal's on-demand rate, so the logged training itself cost well under the predicted figure.
- **Peak memory** is PyTorch's peak reserved memory, measured with short runs at the exact training settings on one L4 (the report also lists `nvidia-smi` readings, which add CUDA's own overhead). The supervised EM noise step was not measured.
- **Cost to protect one million images:** generating the noise costs about **$6 to $21** depending on the method (see section 5).
- Practical notes: L4 stockouts in several regions and a one-GPU quota per project were the biggest schedule risk; multi-zone retries, snapshots and 10-minute checkpointing helped.

---

## 12. What went wrong, what surprised us, limitations

**What failed or slowed us**
- Our first SimCLR noise barely moved accuracy; it needed momentum and patch-sized (block) noise.
- The 30-epoch quick checks missed effects that only appear at full training length.
- L4 stockouts delayed both noise generation and model runs.

**What surprised us**
- I-JEPA, predicted to be hardest to block, is the most affected by its own noise.
- Supervised EM noise hurts MAE and I-JEPA but not SimCLR.
- Random noise alone costs SimCLR 2.6 points, so the baseline matters.
- JPEG q10 removes the protection, but at a heavy price in accuracy.

**Limitations**
- Small scope: CIFAR-10 at 32 x 32, ViT-Tiny, every training image poisoned (real scrapers mix poisoned and clean data).
- No real deepfake pipeline was tested.
- The supervised baseline and the cleanup test use a single seed; off-diagonal effects are small and need more seeds.
- Epoch counts differ across methods by design (equal time), which confounds the I-JEPA comparison.
- Cleanup tested only JPEG q10 on the diagonal.

**With 10x the budget:** more seeds so every off-diagonal cell gets real error bars; the full cleanup grid (JPEG at several qualities, blur, resize); partial poisoning; larger models and real photos or faces; and a single noise optimized against all three methods at once.

---

## 13. Repository layout and how to reproduce

```
JEPAShield/
├── README.md
├── docs/
│   ├── JEPA-Shield_Team_10_Report.pdf   final report
│   ├── FME_Presentation_Team_10.pdf     presentation slides (PDF; .pptx alongside)
│   └── figures/                         figures used in this README
└── code/
    ├── eval/                      shared evaluation: linear probe, kNN, RankMe, image quality, results tables
    ├── ijepa/                     I-JEPA encoder: model, masking, training
    ├── mae/                       MAE encoder: training and evaluation (see its README)
    ├── poison/                    noise generation and cleanup-test datasets
    │   ├── poison_common.py           shared helpers: data I/O, quality check, probe, kNN, noise init
    │   ├── poison_simclr.py           SimCLR-targeted poison
    │   ├── poison_mae.py              MAE-targeted poison
    │   ├── poison_ijepa.py            I-JEPA-targeted poison (imports ijepa.py)
    │   ├── poison_em.py               supervised error-minimizing baseline
    │   ├── poison_baselines.py        inspect an npz, random-noise baseline
    │   ├── poison_validate.py         quick victim training and probe on a dataset
    │   ├── poison_sweep.py            dev tool: sweep block size and momentum
    │   ├── cleanup_datasets.py        JPEG / blur / resize copies for the cleanup test
    │   ├── prep_data.py               numpy-only data helpers
    │   ├── ijepa.py                   I-JEPA model and training script used by the poison builder
    │   └── legacy/poison_tools.py     first single-file version of the noise builder
    └── simclr/                    SimCLR encoder: training, evaluation, GCP launch scripts
        ├── jshield/                   shared package: models.py, data.py, augment.py, evaluate.py
        ├── scripts/                   train_simclr.py, simclr_poison.py, prepare_data.py,
        │                              collect_results.py, smoke_test.sh
        └── gcp/                       create_vm.sh, setup_vm.sh, run_grid.sh, run_clean.sh, timed_run.sh, ...
```

**Reproduce the datasets** (one GPU, from `code/poison/`; add `--max-images 5000 --epochs 2` to any generator for a quick smoke test that saves nothing):

```bash
python poison_baselines.py random --clean cifar10_clean.npz --out cifar10_random.npz
python poison_simclr.py --clean cifar10_clean.npz --out cifar10_poison_simclr.npz --epochs 60 --block 4 --init sign --alpha-frac 0.5 --noise-steps 3 --momentum 0.9
python poison_mae.py    --clean cifar10_clean.npz --out cifar10_poison_mae.npz    --epochs 60
python poison_ijepa.py  --clean cifar10_clean.npz --out cifar10_poison_ijepa.npz  --epochs 60
python poison_em.py     --clean cifar10_clean.npz --test cifar10_test.npz --out cifar10_poison_em.npz
```

**Make the cleanup-test datasets** (CPU only):

```bash
python cleanup_datasets.py --data cifar10_clean.npz        --tag clean
python cleanup_datasets.py --data cifar10_poison_mae.npz   --tag mae       # also: ijepa, simclr
```

**Train and evaluate.** Train each encoder with the same command as its main run (61-minute budget, seed 0 to 2), pointing at the dataset file, then run the shared evaluation to get linear-probe, kNN and RankMe numbers on `cifar10_test.npz`.

---

## 14. Team

| Member | Contribution |
|---|---|
| **Aniket Gupta** | Noise-building loop and all poisoned datasets (SimCLR, MAE, I-JEPA, supervised EM, random), cleanup-dataset generator, I-JEPA training support |
| **Aditya Kumar Singh** | Shared ViT-Tiny configuration; MAE encoder (model, masking, training script) and all MAE runs |
| **Rakshita Gopal Danee** | I-JEPA encoder (model, masking, training script) and collapse checks |
| **Tamizhini Venkatesan Kamala** | SimCLR encoder training and evaluation runs; support on the noise loop |
| **Purvi Dalal** | Evaluation pipeline (probe, kNN, RankMe), image-quality metrics, cleanup test, cost tracking, repository |

COMS 4995, Foundation Model Engineering, Columbia University, Fall 2026.

---

## 15. References

1. Huang, H., Ma, X., Erfani, S. M., Bailey, J., Wang, Y. **Unlearnable Examples: Making Personal Data Unexploitable.** ICLR 2021. [arXiv:2101.04898](https://arxiv.org/abs/2101.04898)
2. He, H., Zha, K., Katabi, D. **Indiscriminate Poisoning Attacks on Unsupervised Contrastive Learning.** ICLR 2023. [arXiv:2202.11202](https://arxiv.org/abs/2202.11202)
3. Ren, J., Xu, H., Wan, Y., Ma, X., Sun, L., Tang, J. **Transferable Unlearnable Examples.** ICLR 2023. [arXiv:2210.10114](https://arxiv.org/abs/2210.10114)
4. Salman, H., Khaddaj, A., Leclerc, G., Ilyas, A., Madry, A. **Raising the Cost of Malicious AI-Powered Image Editing.** ICML 2023. [arXiv:2302.06588](https://arxiv.org/abs/2302.06588)
5. Chen, T., Kornblith, S., Norouzi, M., Hinton, G. **A Simple Framework for Contrastive Learning of Visual Representations (SimCLR).** ICML 2020. [arXiv:2002.05709](https://arxiv.org/abs/2002.05709)
6. He, K., Chen, X., Xie, S., Li, Y., Dollar, P., Girshick, R. **Masked Autoencoders Are Scalable Vision Learners (MAE).** CVPR 2022. [arXiv:2111.06377](https://arxiv.org/abs/2111.06377)
7. Assran, M., et al. **Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA).** CVPR 2023. [arXiv:2301.08243](https://arxiv.org/abs/2301.08243)
8. Dosovitskiy, A., et al. **An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT).** ICLR 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
9. Garrido, Q., Balestriero, R., Najman, L., LeCun, Y. **RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank.** ICML 2023. [arXiv:2210.02885](https://arxiv.org/abs/2210.02885)
10. Zhang, R., Isola, P., Efros, A. A., Shechtman, E., Wang, O. **The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS).** CVPR 2018. [arXiv:1801.03924](https://arxiv.org/abs/1801.03924)
11. Krizhevsky, A. **Learning Multiple Layers of Features from Tiny Images (CIFAR-10).** Technical report, 2009.
