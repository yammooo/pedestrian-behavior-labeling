# E005 — Head adaptation and coverage

Head-budget probes for the two [E005 single-source checkpoints](README.md#source-training-and-validation).

## Head fitting and coverage

Only the original 516-parameter classification head is fitted. Each direction uses five nested draws at 25, 50, 100, 250, 500 and 1,000 complete target tracks, plus the original head at zero. The [E004a early-check recipe](../E004a-head-label-budget/README.md#early-check-rerun-2026-11-13) selects the checkpoint on development data. Confidence cutoffs are chosen there and applied unchanged to assessment. The main target is 5% calibration error. Reported coverage and error are observed on assessment.

| Transfer direction | Development / calibration tracks | Assessment tracks | Draws |
|---|---:|---:|---|
| ROAD → LOKI | 930 across 46 groups | 931 across 47 groups | Exact E004a early-check subsets |
| LOKI → ROAD | 418 across 39 clips | 692 across 39 clips | Recording-diverse ROAD subsets, split seed 0 |

Development labels are additional label access. The five draws share the same assessment population. A claim of label savings would require a matched target-only control.

### Matched LOKI head budgets

The 30 CUDA fits used the same track IDs and labels as E004a. Extraction covered the 3,099-track fitting union and all 1,861 validation tracks. Validation embeddings reproduced the direct logits exactly. Extraction and fitting took 13 min at revision `13a88f4`. [Command](../../README.md#e005-matched-loki-head-budgets) · [Run status](../../outputs/experiments/E005/head-budgets/runs/road-to-loki-20261120/status.json) · [Saved plans](../../outputs/experiments/E005/head-budgets/runs/road-to-loki-20261120/subset-plans.json).

#### Matched head-budget results (2026-11-20)

Means across five matched draws at each positive budget, with one fixed result per model at zero.

| Fitting tracks | Macro-F1, E004a → E005 | Coverage, E004a → E005 | Observed error, E004a → E005 |
|---:|---:|---:|---:|
| 0 | 41.67% → 53.93% | 0.84% → 7.16% | 7.83% → 5.90% |
| 25 | 50.52% → 55.11% | 25.66% → 28.29% | 7.98% → 6.24% |
| 50 | 50.09% → 55.09% | 25.05% → 36.69% | 9.83% → 5.98% |
| **100** | **52.31% → 55.97%** | **34.06% → 44.42%** | **8.99% → 5.53%** |
| 250 | 55.56% → 60.40% | 46.63% → 54.20% | 11.39% → 6.30% |
| 500 | 55.81% → 63.06% | 50.23% → 60.36% | 10.49% → 6.80% |
| 1,000 | 56.84% → 63.59% | 57.51% → 63.34% | 10.69% → 6.96% |

At 100 tracks, E005 lowers observed error in all five pairs and increases coverage in four. One draw reaches 47.74% coverage at 4.92% error. Across all budgets, three E005 fits and zero E004a fits meet the 5% assessment error target. The best coverage among those three is 52.50% at 4.39% error with 500 tracks.

![Matched ROAD to LOKI head adaptation results](../../outputs/experiments/E005/head-budgets/runs/road-to-loki-20261120/paired-comparison/matched-head-budgets.png)

[Plot SVG](../../outputs/experiments/E005/head-budgets/runs/road-to-loki-20261120/paired-comparison/matched-head-budgets.svg) · [Paired draws CSV](../../outputs/experiments/E005/head-budgets/runs/road-to-loki-20261120/paired-comparison/paired-draws.csv) · [Summary JSON](../../outputs/experiments/E005/head-budgets/runs/road-to-loki-20261120/paired-comparison/summary.json).

### ROAD-Waymo head budgets

The 199 MiB embedding cache covers all 4,380 ROAD training and 1,110 validation tracks. CUDA extraction took 4 h 15 min and reproduced all direct validation logits exactly. All 30 CPU fits and the zero-track anchor completed in 5 min 33 s at `c64eab4`. Three fits hit the 10,000-update ceiling. The development and assessment sets contain 17,487 and 27,901 GT timesteps, respectively. [Command](../../README.md#e005-road-waymo-head-budgets) · [Cache record](../../outputs/experiments/E005/head-budgets/road-embeddings/cache.json) · [Run status](../../outputs/experiments/E005/head-budgets/runs/20261119-124611-260432Z/status.json) · [Subset plans](../../outputs/experiments/E005/head-budgets/runs/20261119-124611-260432Z/subset-plans.json).

#### Head-budget results (2026-11-19)

F1 and coverage show mean ± sample SD across five draws. Class F1 and observed error show means.

| Fit tracks | Macro-F1 (%) | Waiting F1 (%) | Crossing F1 (%) | Coverage at 5% calibration target (%) | Observed error (%) |
|---:|---:|---:|---:|---:|---:|
| 0 | 53.69 | 21.45 | 51.53 | 22.75 | 6.04 |
| 25 | 57.21 ± 1.17 | 20.99 | 60.88 | 17.28 ± 10.01 | 5.33 |
| 50 | 56.03 ± 1.23 | 20.47 | 56.96 | 21.69 ± 2.16 | 6.60 |
| 100 | 57.21 ± 0.51 | 23.17 | 59.34 | 19.01 ± 10.71 | 5.40 |
| 250 | 57.58 ± 2.13 | 23.48 | 58.94 | 12.21 ± 12.09 | 7.55 |
| 500 | 60.64 ± 3.79 | 30.13 | 62.00 | 17.11 ± 8.57 | 6.48 |
| 1,000 | **63.42 ± 1.45** | **38.65** | **63.16** | **26.75 ± 3.80** | 7.13 |

Crossing F1 rises by 9.35 pp at 25 tracks. Waiting improves mainly at 500 and 1,000 tracks. At 1,000, Waiting precision is 54.88% and recall is 30.07%, up from 31.18% and 16.35% at zero.

Four of five draws exceed 5% assessment error at 100 tracks. All five exceed it at 1,000 tracks, with 6.37–7.88% observed error. The highest coverage at at most 5% assessment error across the 31 checkpoints is 12.37%.

![LOKI to ROAD head adaptation coverage by fitting budget and calibration error target](../../outputs/experiments/E005/head-budgets/runs/20261119-124611-260432Z/report/budget-coverage.png)

[Budget F1 PNG](../../outputs/experiments/E005/head-budgets/runs/20261119-124611-260432Z/report/budget-f1.png) · [F1 SVG](../../outputs/experiments/E005/head-budgets/runs/20261119-124611-260432Z/report/budget-f1.svg) · [Coverage SVG](../../outputs/experiments/E005/head-budgets/runs/20261119-124611-260432Z/report/budget-coverage.svg) · [Per-class and per-draw metrics](../../outputs/experiments/E005/head-budgets/runs/20261119-124611-260432Z/report/budget-report.json) · [Budget CSV](../../outputs/experiments/E005/head-budgets/runs/20261119-124611-260432Z/report/budget-summary.csv) · [Draw CSV](../../outputs/experiments/E005/head-budgets/runs/20261119-124611-260432Z/report/budget-runs.csv).
