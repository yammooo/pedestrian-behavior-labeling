# E005 — Spatial representation upgrades

E005 compares spatial DINO patches and Tiny-Utonia LiDAR features with earlier RGB CLS and decoded D-DITR features. Both source runs, both direct validation transfers and both head-budget probes completed by 2026-11-20.

- **Direct transfer:** 53.63% F1 from ROAD to LOKI and 54.81% from LOKI to ROAD on full target validation.
- **Matched LOKI head fitting:** At 100 tracks, E005 reached 44.42% assessment coverage at 5.53% observed error, versus 34.06% at 8.99% for E004a.
- **Coverage goal:** No fitted head reached both 60% coverage and at most 5% observed error at the 5% calibration target.

[Source training](#source-training-and-validation) · [Direct transfer](#direct-transfer) · [Head fitting](#head-fitting-and-coverage) · [Model and protocol](#model-and-training-protocol) · [Implementation and benchmarks](implementation.md)

## Source training and validation

Both all-modality BiLSTMs were trained with seed 0 and selected on their own validation set. F1 is track-weighted macro-F1 throughout. CE is equal-track cross-entropy.

| Source | Training / validation tracks | Selected / completed epochs | Validation F1 | CE |
|---|---:|---:|---:|---:|
| LOKI | 8,574 / 1,861 | 14 / 29 | 79.36% | 0.361 |
| ROAD-Waymo | 4,380 / 1,110 | 15 / 30 | 70.36% | 0.683 |

- **LOKI pilot.** Run `outputs/experiments/E005/runs/loki-g-rgb-utonia-s0-20261118-074440` uses the [full LOKI cache](implementation.md#full-preparation-launch). The old two-layer fusion Transformer reached 74.68% F1 on LOKI validation. [E005 validation metrics](../../outputs/experiments/E005/runs/loki-g-rgb-utonia-s0-20261118-074440/loki-validation/metrics.json).
- **ROAD pilot.** Run `outputs/experiments/E005/runs/road-waymo-g-rgb-utonia-s0-20261120-030721` uses the full cache at `/run/media/user20/F47C60057C5FC152/projects/e005-road-cache-full-20261119-224937` on Aalto. [Training provenance](../../outputs/experiments/E005/runs/road-waymo-g-rgb-utonia-s0-20261120-030721/provenance.json).

## Direct transfer

Both directions use the original source head and frozen source normalization. The main comparison uses the full target validation set. The LOKI assessment row below uses the E004a subset for a matched comparison with head fitting.

| Direction | Previous all-modality reference | E005 | Gain |
|---|---:|---:|---:|
| ROAD → LOKI | E002f BiLSTM, 45.01% | 53.63% | +8.63 pp |
| LOKI → ROAD | E002d Transformer, 45.02% | 54.81% | +9.79 pp |

### Direct ROAD-Waymo to LOKI validation

Cached inference took 103 s. Track IDs and GT labels and masks matched the saved E004a zero-fitting-label predictions within each partition. [Command](../../README.md#e005-direct-road-waymo-to-loki-evaluation) · [Matched comparison](../../outputs/experiments/E005/transfer/road-to-loki-direct-20261120/comparison.json).

#### Direct transfer results (2026-11-20)

| LOKI evaluation set | Tracks | E002f BiLSTM macro-F1 / CE | E005 BiLSTM macro-F1 / CE | Macro-F1 gain |
|---|---:|---:|---:|---:|
| Full validation | 1,861 | 45.01% / 1.171 | 53.63% / 0.790 | +8.63 pp |
| E004a development/calibration | 930 | 48.56% / 1.106 | 54.07% / 0.786 | +5.51 pp |
| **E004a assessment** | **931** | **41.67% / 1.236** | **53.93% / 0.793** | **+12.26 pp** |

| Track-weighted class F1 | Full validation, E002f → E005 | E004a assessment, E002f → E005 |
|---|---:|---:|
| Moving | 72.99% → 85.92% | 72.81% → 85.17% |
| Stopped | 32.63% → 47.07% | 31.03% → 48.32% |
| Waiting | 31.41% → 25.20% | 25.38% → 31.34% |
| Crossing | 43.00% → 56.34% | 37.47% → 50.89% |

Moving, Stopped and Crossing improved on full LOKI validation. Waiting fell on full validation and improved on the assessment subset. At the 5% calibration target, direct E005 gives 7.16% assessment coverage at 5.90% observed error, versus 0.84% at 7.83% for E002f. At the 10% target, E005 gives 19.20% coverage at 9.61% error. [Assessment metrics](../../outputs/experiments/E005/transfer/road-to-loki-direct-20261120/assessment/metrics.json) · [Coverage analysis](../../outputs/experiments/E005/transfer/road-to-loki-direct-20261120/coverage/e005/analysis.json) · [Full validation files](../../outputs/experiments/E005/transfer/road-to-loki-direct-20261120/loki-validation/).

### LOKI to ROAD-Waymo validation

Online inference took 49 min 15 s across 1,110 tracks, 78 clips and 45,388 GT timesteps, encoding 9,348 sweeps and 45,953 RGB crops. The comparison uses identical track identities, labels and masks across the LOKI-trained runs. [Command](../../README.md#e005-road-waymo-transfer) · [Online benchmark](implementation.md#online-road-evaluation-benchmark-2026-11-19) · [E002 exports](../E002-multimodal-reference/transfer-results.md) · [E003a reference](../E003a-structured-observation-masking/README.md#natural-validation-comparison).

#### Full ROAD validation results (2026-11-19)

| Model | LOKI F1 (%) | ROAD F1 (%) | ROAD CE | Moving F1 | Stopped F1 | Waiting F1 | Crossing F1 | Error at 60% coverage (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E002b Transformer, geometry | 64.77 | 42.12 | 1.219 | 72.84 | 41.78 | 18.00 | 35.87 | 36.10 |
| E002c Transformer, geometry + DINO CLS | 68.20 | 46.33 | 1.242 | 77.83 | 46.38 | 25.28 | 35.85 | 26.40 |
| E002b Transformer, geometry + D-DITR | 76.41 | 43.41 | 1.416 | 76.58 | 63.16 | 25.62 | 8.29 | 29.31 |
| E002d Transformer, geometry + DINO CLS + D-DITR | 74.68 | 45.02 | 1.349 | 76.97 | 62.62 | 30.14 | 10.36 | 26.47 |
| E003a matched fusion with observation masking | 76.08 | 45.28 | 1.271 | 76.42 | 56.66 | 30.71 | 17.33 | 26.51 |
| **E005 BiLSTM-96, geometry + DINO patches + Tiny-Utonia** | **79.36** | **54.81** | **1.131** | **79.07** | **64.42** | **15.31** | **60.45** | **18.62** |

E005 gains 8.48 pp over the strongest previous direct result. Against the old all-modality fusion model, Crossing recall rises from 5.60% to 49.85%, with 76.78% precision. Waiting recall falls from 37.72% to 10.65%. E005 predicts Moving on 54.23% of weighted Waiting GT and Stopped on 29.83%. The historical ROAD-trained E002d fusion model reaches 66.07% on ROAD validation, 11.26 pp above direct E005.

The fixed-coverage diagnostic ranks maximum softmax confidence on the scored validation set and includes all ties at the first cutoff reaching 60% track-weighted coverage. E005 reduces observed error from the previous best 26.40% to 18.62%, retaining about 79% of Moving, 42% of Stopped, 35% of Waiting and 38% of Crossing GT weight. The head-fitting results below use a separate calibration split. [Matched metrics and confidence](../../outputs/experiments/E005/transfer/loki-to-road-20261119-112734/comparison.json) · [Full metrics](../../outputs/experiments/E005/transfer/loki-to-road-20261119-112734/road-waymo-validation/metrics.json) · [Run status](../../outputs/experiments/E005/transfer/loki-to-road-20261119-112734/status.json).

**Waiting logit diagnostic.** Waiting ranks second on 17.45% of its misses and last on 34.53% of its GT. Adding 2 to the Waiting logit on the scored set raises its recall from 10.65% to 24.55% and F1 from 15.31% to 26.03%. Precision changes from 27.17% to 27.71%. This is a retrospective score-margin check.

**Confusion matrices.** Rows are GT classes and the diagonal is recall under equal-track weighting. On LOKI source validation, Waiting recall rises from 72.96% to 80.64%, with fewer Waiting timesteps predicted Stopped. [LOKI PNG](../../outputs/experiments/E005/transfer/loki-to-road-20261119-112734/figures/loki-confusions.png) · [LOKI SVG](../../outputs/experiments/E005/transfer/loki-to-road-20261119-112734/figures/loki-confusions.svg) · [ROAD PNG](../../outputs/experiments/E005/transfer/loki-to-road-20261119-112734/figures/road-waymo-confusions.png) · [ROAD SVG](../../outputs/experiments/E005/transfer/loki-to-road-20261119-112734/figures/road-waymo-confusions.svg) · [Weighted counts](../../outputs/experiments/E005/transfer/loki-to-road-20261119-112734/figures/confusions.json).

### Minimum-CE source-to-source validation

The paper uses the minimum source-validation CE checkpoints of the full E005 BiLSTM at seed 0. Both direct transfers use the original head and source normalization. The joint model is selected by the mean of the two source losses. Binary scoring combines the three non-crossing class probabilities.

| Training source (epoch) | ROAD-Waymo validation four-state / binary F1 (%) | LOKI validation four-state / binary F1 (%) |
|---|---:|---:|
| ROAD-Waymo (11) | 70.25 / 84.14 | 49.76 / 70.95 |
| LOKI (8) | 55.44 / 78.17 | 77.69 / 84.88 |
| Joint (6) | 70.68 / 83.71 | 76.07 / 83.02 |

Scores are track-weighted macro-F1 on 1,110 ROAD-Waymo validation tracks (45,388 labeled timesteps) and 1,861 LOKI validation tracks (60,231 labeled timesteps). The opposite-source scores come from inference using the existing caches. Joint scores come from the saved epoch-6 validation logits. [Replay metrics and checkpoint hashes](../../outputs/experiments/E005/min-ce-opposite-validation-20261209/attempt-03/summary.json).

## Head adaptation and coverage

See [head fitting and coverage](head-adaptation.md) for the protocol, both directions, and the matched E004a comparison.

## Model and training protocol

Use the frozen E001/E001b populations, 5 Hz complete tracks, existing geometry and labels, and the source's normalization and missing-observation rules. The all-modality `g-rgb-utonia` model combines geometry, DINO patch features and Tiny-Utonia stage-3 and stage-5 features with learned spatial readouts and packed BiLSTM-96. The `g-rgb` arm supports a separate spatial RGB pilot. [Tensor flow](implementation.md#tensor-flow) · [Cache format](implementation.md#cache-and-execution-contract).

### LOKI training pilot

The two source runs use the E002a training recipe with freshly initialized trainable layers. Fit with equal-track CE, AdamW at 3e-4, three epochs of linear warmup, weight decay 1e-4, gradient clipping at 1.0, and up to 100 epochs with patience 15. Accumulate up to 64 complete tracks per optimizer update. Select by source validation macro-F1, then lower CE and earlier epoch. [Training command](../../README.md#e005-loki-training) · [Setup and smoke](implementation.md#loki-training-setup-and-smoke).

**Scope.** These are single-seed comparisons on previously studied validation data. They evaluate the combined spatial change. Isolating the two encoder changes requires matched ablations. A LOKI-trained old-feature BiLSTM control remains pending. Historical E001 test exposure remains disclosed. Held-out tests stayed closed for E005, and Tiny-Utonia’s exact Waymo pretraining exposure is unknown.

The joint ROAD–LOKI run using this architecture is recorded in [E006a](../E006a-joint-road-loki/README.md).

## Final BiLSTM modality ablation

Compare track features, track features + spatial DINOv3, track features + Tiny-Utonia, and all three inputs. Train the first three configurations on each source at seed 0. Reuse the original single-source full models for the fourth configuration and the joint model for transfer context. All arms use the same track features, source normalization, frozen splits, caches, BiLSTM and training recipe. Each arm receives the availability flags for its enabled inputs. LiDAR retains the cached inside-box flag on the sources and uses zero when evaluating on Euro-PVI.

Use `best.pt` (best source-validation macro-F1) for the primary comparison and `best-ce.pt` (minimum source-validation CE) for sensitivity. Keep the original F1-based patience and 64-track logical batches. Non-LiDAR LOKI arms use the existing four-track physical microbatches. Reuse the ROAD epoch-11 replay and replay the original LOKI execution profile through epoch 8 for its minimum-CE checkpoint. Compare the replay's per-epoch validation history with the original before evaluating it.

On Euro-PVI, evaluate the original head and five head-only fits using the saved [E006c 100-track draws and disjoint splits](../E006c-euro-pvi-head-adaptation/README.md#split-and-budgets). Select every fitted target head by development macro-F1. Apply its max-softmax cutoff for 5% development error unchanged on assessment. Report source and Euro-PVI macro-F1, assessment coverage and achieved error, and retrospective error at matched 30% and 60% coverage. Reuse saved evaluations from the same checkpoint and protocol. These comparisons use one source-training seed and the previously inspected Euro-PVI assessment set.

All six training combinations passed a real-cache CUDA update. The Euro-PVI smoke passed on three calibration recordings with temporary weights, and the evaluator checked five saved single-source and joint reference checkpoints and their draw-level results for reuse.

[Aalto commands](../../README.md#e005-final-bilstm-modality-ablation).

### Source-validation results

All six new runs completed under F1 patience at revision `681a187`. The table gives the epoch, track-weighted macro-F1 and track-averaged CE for each checkpoint rule.

| Source | Input | Best F1 epoch | F1 | CE | Minimum CE epoch | F1 | CE |
|---|---|---:|---:|---:|---:|---:|---:|
| ROAD-Waymo | Track only | 26 | 56.81% | 0.818 | 12 | 49.02% | 0.784 |
| ROAD-Waymo | Track + RGB | 10 | 71.23% | 0.611 | 10 | 71.23% | 0.611 |
| ROAD-Waymo | Track + LiDAR | 19 | **71.80%** | 0.643 | 11 | 71.07% | 0.611 |
| ROAD-Waymo | All modalities | 15 | 70.36% | 0.683 | 11 | 70.25% | 0.617 |
| LOKI | Track only | 16 | 64.48% | 0.491 | 11 | 63.04% | 0.490 |
| LOKI | Track + RGB | 25 | 72.43% | 0.524 | 5 | 70.66% | 0.437 |
| LOKI | Track + LiDAR | 14 | 78.86% | 0.343 | 14 | 78.86% | 0.343 |
| LOKI | All modalities | 14 | **79.36%** | 0.361 | 8 | 77.69% | 0.346 |

Both sensor arms improve F1 over track features alone on both sources. With best-F1 selection, the full ROAD model trails both single-sensor arms, and the full LOKI model leads LiDAR by 0.50 pp. At minimum-CE selection, the LiDAR arm leads the full LOKI model on F1 and has slightly lower CE. These are seed-0 source-validation comparisons.

Aalto training artifacts are under `outputs/experiments/E005/runs/modality-ablation-20261130-170414/`. All 12 ablation checkpoints match their recorded validation histories. The full-model minimum-CE weights come from the verified ROAD epoch-11 and LOKI epoch-8 replays. The five-fold paper refresh is below.

### Minimum-CE paper modality comparison

Completed on Aalto on 9 December 2026. Select the earliest checkpoint at minimum track-weighted four-state source-validation CE. The full LOKI replay used revision `6c92da0`, seed 0, and the original one-track physical microbatch. Validation F1 and CE reproduced exactly across the first eight epochs. The recovered checkpoint is `outputs/experiments/E005/runs/loki-ce-e8-s0-paper-min-ce-20261208/last.pt`.

Each source column shows selected epoch, four-state macro-F1, binary macro-F1, and four-state CE. F1 values are percentages. Binary predictions sum the three non-crossing probabilities.

| Inputs | ROAD epoch / four-state / binary / CE | LOKI epoch / four-state / binary / CE |
|---|---:|---:|
| Track only | 12 / 49.02 / 63.81 / 0.784 | 11 / 63.04 / 70.38 / 0.490 |
| Track + RGB | 10 / **71.23** / 84.29 / 0.611 | 5 / 70.66 / 75.82 / 0.437 |
| Track + LiDAR | 11 / 71.07 / **85.28** / 0.611 | 14 / **78.86** / **85.10** / 0.343 |
| Full multimodal | 11 / 70.25 / 84.14 / 0.617 | 8 / 77.69 / 84.88 / 0.346 |

Either sensor improves source F1 over track features alone. The ordering among sensor models depends on checkpoint selection. On ROAD, RGB narrowly leads four-state F1 and LiDAR leads binary F1 at the CE minima. On LOKI, LiDAR leads both label sets, with a 1.17-point four-state advantage over the full model.

#### Euro-PVI sensor comparison

The [paper replay](../E006c-euro-pvi-head-adaptation/README.md#minimum-ce-paper-replay) used the same five folds and draws, with minimum-CE head selection and update zero eligible. It reused RGB epoch-10 and full epoch-11 embeddings and extracted LiDAR epoch-11 embeddings in the shared pass. The RGB and LiDAR heads were fitted separately before probability averaging. The learned fusion used the concatenated embeddings and RGB initialization. Track-only was scored separately on the same tracks using the geometry adapter and source normalization.

Scores below are track-weighted percentages. The cutoff columns report assessment coverage and observed error at the validation cutoff targeting 5%.

| Model | Fitting tracks | Four-state F1 | Error at 60% | Cutoff coverage / error | Binary F1 | Error at 60% | Cutoff coverage / error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Track only | 0 | 54.25 | 19.27 | 2.62 / 14.00 | 75.12 | 5.42 | 52.02 / 5.62 |
| Full multimodal | 0 | 63.86 | **6.47** | 54.04 / 5.66 | 87.97 | **0.45** | 93.57 / 5.45 |
| Track + RGB | 0 | 64.02 | 7.14 | 49.07 / 5.30 | 88.26 | 0.51 | 93.11 / 5.77 |
| Track + LiDAR | 0 | 47.95 | 23.55 | 1.42 / 14.01 | 63.61 | 5.98 | 58.44 / 5.40 |
| Equal sensor averaging | 0 | 60.54 | 10.91 | 36.91 / 5.38 | 79.84 | 0.72 | 81.94 / 5.28 |
| Full multimodal | 100 | 65.03 | **6.95** | 51.64 / 5.26 | 88.46 | **0.52** | 93.35 / 4.92 |
| Track + RGB | 100 | 66.16 | 8.25 | 45.26 / 6.32 | 87.73 | 0.54 | 92.24 / 5.50 |
| Track + LiDAR | 100 | 54.28 | 21.85 | 7.14 / 9.79 | 71.05 | 4.93 | 56.95 / 5.13 |
| Equal sensor averaging | 100 | 64.27 | 10.22 | 28.97 / 5.67 | 85.67 | 1.16 | 81.48 / 4.44 |
| Learned sensor fusion | 100 | 66.45 | 8.28 | 43.21 / 5.66 | 87.65 | 0.58 | 90.48 / 5.17 |

Minimum-CE selection reverses the zero-fit four-state ordering at 60% coverage. Full improves from **9.58% to 6.47%** and RGB stays at **7.14%** because its selected weights are identical. Full has lower error than RGB in three of five folds at both zero and 100 fitting tracks. With zero fitting tracks, track + LiDAR has higher pooled error than track features alone in both label sets. RGB has higher four-state F1 than full at both budgets. The 100-track learned fusion and RGB head give nearly the same four-state error at 60% coverage, and equal sensor averaging has higher error at both budgets. These are seed-0 comparisons.

[Source modality CSV](../../outputs/experiments/E006c/paper-min-ce-20261208/extraction/source-modality-table.csv) · [Euro-PVI sensor and fold metrics](../../outputs/experiments/E006c/paper-min-ce-20261208/euro-pvi/summary.json) · [Track-only fold metrics](../../outputs/experiments/E005/modality-ablation/road-track-only-min-ce-five-fold/summary.json) · [Track-only predictions](../../outputs/experiments/E005/modality-ablation/road-track-only-min-ce-five-fold/predictions.npz).

### ROAD validation late-fusion check

On 1,110 ROAD validation tracks and 45,388 labeled timesteps, average the softmax probabilities of the F1-selected track + RGB and track + LiDAR models equally. Macro-F1 / track CE is **72.47% / 0.546** for late fusion, **71.23% / 0.611** for RGB, **71.80% / 0.643** for LiDAR, and **70.36% / 0.683** for the trained full model. At retrospective 60% coverage, error is **8.52%** for late fusion and **10.69%** for the full model. At timesteps with both sensors available, exactly one of the two single-sensor arms is correct on **14.51%** of the track-weighted label mass. This is a post-hoc check on the source validation split used to select the checkpoints. [Saved diagnostic](../../outputs/experiments/E005/modality-ablation/road-late-fusion-20261201/summary.json).

### E005c — Euro-PVI modality ablation and late fusion

Test whether either sensor alone matches the full model on Euro-PVI and whether the ROAD validation late-fusion gain carries over. Compare the ROAD-trained track + RGB (epoch 10), track + LiDAR (epoch 19), full (epoch 15), and the equal mean of the two single-sensor models' four-state probabilities. Use the source-validation F1-selected checkpoints. Each single-sensor model also receives track features. Collapse the averaged probabilities to binary crossing after fusion.

Reuse the [E006c five-fold protocol](../E006c-euro-pvi-head-adaptation/README.md#euro-pvi-split-sensitivity), including the exact 100 fitting tracks and 200 separate validation tracks per evaluation fold. Evaluate the original heads at zero fitting tracks and fit only each single-sensor classifier at 100 tracks. Reuse the saved full-model predictions. For both label sets, report track-weighted macro-F1, error at 60% coverage, and coverage and observed error under the fold's validation cutoff targeting 5%.

**Completed on Aalto, 2026-12-07**, at revision `564968c`. Shared extraction took 12 min 29 s across 265 sequences. The ten CPU head fits and evaluation took 40 s. All comparisons use 1,000 tracks and 15,606 labeled timesteps, and the full-model replay reproduces the E006c coverage and error results. Percentages use track weights. Coverage and error in the last column use the validation-selected 5% cutoff.

| Label set | Fitting tracks | Model | Macro-F1 (%) | Error at 60% coverage (%) | Coverage / error at validation cutoff (%) |
|---|---:|---|---:|---:|---:|
| Four-state | 0 | Full | 63.37 | 9.58 | 38.36 / 5.50 |
| Four-state | 0 | Track + RGB | 64.02 | **7.14** | **49.07 / 5.30** |
| Four-state | 0 | Track + LiDAR | 50.51 | 21.77 | 2.89 / 14.81 |
| Four-state | 0 | Late fusion | 59.75 | 10.54 | 39.74 / 5.58 |
| Four-state | 100 | Full | 65.13 | 8.77 | 35.68 / 5.14 |
| Four-state | 100 | Track + RGB | 67.74 | **8.39** | 42.62 / 5.46 |
| Four-state | 100 | Track + LiDAR | 56.98 | 21.24 | 2.16 / 16.35 |
| Four-state | 100 | Late fusion | 64.97 | 10.45 | 30.78 / 6.13 |
| Binary | 0 | Full | 87.60 | 0.54 | 90.63 / 5.53 |
| Binary | 0 | Track + RGB | 88.26 | 0.51 | 93.11 / 5.77 |
| Binary | 0 | Track + LiDAR | 68.02 | 7.47 | 47.22 / 5.13 |
| Binary | 0 | Late fusion | 81.47 | 0.76 | 83.56 / 5.08 |
| Binary | 100 | Full | 87.29 | 0.66 | 90.28 / 5.23 |
| Binary | 100 | Track + RGB | 87.88 | 0.62 | 90.36 / 5.09 |
| Binary | 100 | Track + LiDAR | 71.79 | 7.07 | 44.14 / 4.82 |
| Binary | 100 | Late fusion | 84.16 | 1.44 | 82.71 / 5.24 |

With the original heads, track + RGB lowers four-state error at 60% coverage in all five folds, from **9.58% to 7.14%** overall. The validation cutoff accepts **49.07% at 5.30% error** and meets the 5% target in two folds, compared with three for the full model. At 100 tracks, track + RGB has higher macro-F1 and slightly lower error at 60% than the full model, with mixed gains across individual folds. Equal averaging of the sensor models loses to track + RGB at both fitting budgets and both label sets at 60% coverage. The ROAD validation gain from late fusion did not carry over to Euro-PVI.

[Fold metrics](../../outputs/experiments/E005/modality-ablation/e005c-euro-pvi-late-fusion-20261207-182528/evaluation/summary.json) · [Run log](../../outputs/experiments/E005/modality-ablation/e005c-euro-pvi-late-fusion-20261207-182528/run.log) · [Runner](../../scripts/run-e005c-euro-pvi-late-fusion.py).

#### Learned late-fusion head

Test whether a fitted classifier can use the LiDAR information that equal averaging missed. Concatenate the frozen 128-dimensional track + RGB and track + LiDAR embeddings after their respective BiLSTMs. Initialize the 256-to-4 head with the original RGB head's weights and bias, and set all LiDAR weights to zero. Fit its 1,028 parameters on the same 100 tracks in each fold, using the same optimizer, checkpoint selection, and 200 validation tracks as the RGB head. The comparison reuses the saved embeddings and evaluates the same held-out tracks.

All five fits completed on CPU on 2026-12-07. Initialization reproduced the original RGB predictions at all 15,606 timesteps, with a maximum logit difference of 2.38e-6. Selected checkpoints ranged from 50 to 1,500 optimizer updates. All values below are track-weighted.

| Label set | Model | Macro-F1 (%) | Error at 60% coverage (%) | Coverage / error at validation cutoff (%) |
|---|---|---:|---:|---:|
| Four-state | Track + RGB | **67.74** | **8.39** | **42.62 / 5.46** |
| Four-state | Equal averaging | 64.97 | 10.45 | 30.78 / 6.13 |
| Four-state | Learned head | 66.58 | 8.40 | 40.68 / 5.60 |
| Binary | Track + RGB | **87.88** | **0.62** | **90.36 / 5.09** |
| Binary | Equal averaging | 84.16 | 1.44 | 82.71 / 5.24 |
| Binary | Learned head | 87.00 | 0.85 | 89.68 / 5.24 |

Learning the combination recovers most of the four-state loss from equal averaging. At 60% coverage, it improves on RGB in two of five folds and finishes essentially tied overall. Under the validation cutoff, both models meet the four-state 5% target in three of five folds. RGB retains higher overall coverage and lower observed error. This comparison covers a single ROAD training seed, frozen embeddings, and 100 fitting tracks per fold.

[Fold results and checkpoint selection](../../outputs/experiments/E005/modality-ablation/e005c-learned-late-fusion-20261207-01/summary.json) · [Runner](../../scripts/run-e005c-learned-fusion.py).

#### ROAD-Waymo-trained late fusion

Equal averaging improved ROAD validation and hurt Euro-PVI transfer. The [100-track Euro-PVI fit](#learned-late-fusion-head) recovered most of the four-state gap and matched RGB at 60% coverage. This follow-up tests whether fitting the combination on ROAD can recover that performance with zero Euro-PVI fitting tracks.

Freeze the F1-selected ROAD track + RGB (epoch 10) and track + LiDAR (epoch 19) models and use each checkpoint's normalization. Reuse the ROAD sensor cache to save each model's 128-D post-BiLSTM, post-normalization features and original probabilities once for the 4,380 training and 1,110 validation tracks. Fit both heads on the same concatenated 256-D features.

| Head | Trainable parameters | Initialization and output |
|---|---:|---|
| Linear fusion | 1,028 | Copy the RGB classifier into the first 128 columns and bias of `Linear(256, 4)`. Zero the LiDAR columns. Train all columns and the bias. |
| Gated probability fusion | 257 | Zero `Linear(256, 1)` weights and bias. Its sigmoid gives one RGB mixture weight per timestep, shared across all four classes. |

Both CPU fits use seed 0, track-averaged CE, 64-track batches, AdamW (learning rate `3e-4`, weight decay `1e-4`), gradient clipping at 1.0, and a 30-epoch cap with five epochs of F1 patience. For the gate, CE is the negative log probability of the true class after mixing. Select on four-state track-weighted ROAD validation macro-F1 with CE as the tie-breaker. Update zero is eligible and must reproduce the RGB classifier or 50/50 probability averaging, respectively.

Replay both selected heads on the saved Euro-PVI embeddings and five E005c folds. Each fold's 200 validation tracks calibrate the cutoff targeting 5% error. Report held-out coverage and observed error, macro-F1, and error at 60% coverage using fold-local ranking and pooled label weight. For binary evaluation, sum the three non-crossing probabilities after fusion. Compare the saved zero-fitting RGB, LiDAR, equal-average, and full-model results. The run writes predictions, fold metrics, and `evaluation/comparison.md`.

[ROAD extraction](../../scripts/extract-e005c-road-fusion.py) · [CPU fits](../../scripts/fit-e005c-road-fusion.py) · [Euro-PVI replay](../../scripts/evaluate-e005c-road-fusion.py).

**Completed on Aalto, 2026-12-08.** Both initializations reproduced their reference classes at all 87,824 ROAD validation timesteps. The linear head improved source-validation F1 by 1.70 percentage points over its RGB initialization. The gate's best trained epoch reached 72.41% F1, so source selection kept the initial 50/50 mixture.

| ROAD fit | Initial F1 / CE | Selected epoch | Selected F1 / CE |
|---|---:|---:|---:|
| Linear fusion | 71.23% / 0.611 | 5 | 72.93% / 0.575 |
| Gated fusion | 72.47% / 0.546 | 0 | 72.47% / 0.546 |

Euro-PVI results pool the five assessment folds over 1,000 tracks and 15,606 labeled timesteps, with zero Euro-PVI fitting tracks. All values are track-weighted percentages. The cutoff columns give held-out coverage and observed error after calibrating on 200 labeled validation tracks per fold at the 5% error target.

| Model | Four-state F1 | Four-state error at 60% | Four-state cutoff coverage / error | Binary F1 | Binary error at 60% | Binary cutoff coverage / error |
|---|---:|---:|---:|---:|---:|---:|
| Track + RGB | **64.02** | **7.14** | 49.07 / 5.30 | **88.26** | **0.51** | 93.11 / 5.77 |
| Track + LiDAR | 50.51 | 21.77 | 2.89 / 14.81 | 68.02 | 7.47 | 47.22 / 5.13 |
| Equal averaging | 59.75 | 10.54 | 39.74 / 5.58 | 81.47 | 0.76 | 83.56 / 5.08 |
| Full multimodal | 63.37 | 9.58 | 38.36 / 5.50 | 87.60 | 0.54 | 90.63 / 5.53 |
| ROAD linear fusion | 61.32 | 9.06 | 44.39 / 6.28 | 85.32 | 0.55 | 88.46 / 5.82 |
| ROAD gated fusion (epoch 0) | 59.75 | 10.54 | 39.74 / 5.58 | 81.47 | 0.76 | 83.56 / 5.08 |

ROAD linear fusion recovered part of the transfer loss from equal averaging. At 60% four-state coverage, it lowered error from **10.54% to 9.06%** and beat the full multimodal model in four of five folds. Track + RGB had higher pooled F1 and lower error at 60% coverage in four of five folds. Its validation cutoff accepted more labels at lower observed error than the linear fit (**49.07% at 5.30%** versus **44.39% at 6.28%**). Both met the 5% error target in two folds. Binary matched-coverage errors were close for track + RGB, the full model, and the linear fit.

The [100-track Euro-PVI linear fit](#learned-late-fusion-head) reached 66.58% four-state F1 and 8.40% error at 60% coverage. With these frozen checkpoints and seed 0, learning the combination on ROAD improved source validation, while track + RGB remained stronger on Euro-PVI with zero target fitting.

[Euro-PVI fold metrics](../../outputs/experiments/E005/modality-ablation/e005c-road-trained-late-fusion-20261208-103038/evaluation/summary.json) · [ROAD fitting and checkpoint selection](../../outputs/experiments/E005/modality-ablation/e005c-road-trained-late-fusion-20261208-103038/fits/summary.json). The artifacts are on Aalto at revision `5fdb143`.

### E005d — Multimodal temporal context

Does learned cross-timestep processing improve the final multimodal labeler when a framewise model receives the same inputs? Compare the full E005 BiLSTM with a framewise MLP that replaces the 128-D post-fusion block. The comparison measures learned temporal processing beyond the information already present in the fixed track features.

| Post-fusion block | Block parameters | Full model trainable parameters |
|---|---:|---:|
| Bidirectional LSTM, 96 units per direction, with projection to 128 | 198,272 | 782,660 |
| Framewise MLP, 128 → 771 → 128, with GELU and dropout 0.1 | 198,275 | 782,663 |

Both use the same track features, frozen DINOv3 and Tiny-Utonia tokens, trainable spatial pooling, fusion, final normalization, and four-state classifier. Train the framewise model from scratch at seed 0 on each original source split. The unchanged layers use the same seeded initialization. Use the original optimizer, warmup, 64-track logical batches, 100-epoch cap, and 15-epoch F1 patience. Keep the ROAD Aalto-fast execution profile and LOKI's original one-track physical microbatches. Select the earliest checkpoint at minimum track-weighted four-state source-validation CE and reload `best-ce.pt` for the final source score.

Reuse ROAD epoch 11 and LOKI epoch 8 as the full-model controls. Their original recipes, source normalization, validation histories, cache hashes, and split populations match the inputs for E005d. Use the saved CE-selected source predictions from the [minimum-CE paper pass](#minimum-ce-paper-modality-comparison). Report track-weighted source-validation macro-F1 for four-state and binary crossing labels, with binary probabilities pooled from the four-state outputs.

For the ROAD pair, use original heads on the same 1,000 Euro-PVI tracks and five timestamp-grouped folds. Rank predictions separately in each evaluation fold, keep confidence ties together, and pool accepted and incorrect label weight at 60% coverage. Reuse the saved ROAD BiLSTM logits and run the frozen encoder pipeline once for the framewise model. Euro-PVI is excluded from fitting and checkpoint selection. [Five-fold reference](../E006c-euro-pvi-head-adaptation/README.md#minimum-ce-paper-replay).

Queued on Aalto on 9 December 2026 at revision `0c532b8` in session `e005d-temporal-20261209`. ROAD started at 10:39 EET. LOKI and the evaluation follow in order. Both real-cache CUDA smokes completed one update and reproduced the validation scores after reloading the saved CE checkpoint. The three-sequence Euro-PVI adapter smoke also passed.

Aalto outputs are under `outputs/experiments/E005/runs/e005d-temporal-20261209/`. See `queue.log` for the serial job and `road-waymo/` and `loki/` for the training artifacts and `best-ce-validation/` predictions. Smoke logs are at `outputs/experiments/E005/runs/e005d-smoke-20261209/{road-waymo,loki}.log`. [Launch command](../../README.md#e005d-multimodal-temporal-context).

Both MLP runs completed. ROAD ran 30 epochs and selected epoch 9. LOKI ran 24 epochs and selected epoch 10. The matched source-validation scores use the same tracks for both models.

| Source | Model | CE-selected epoch | Four-state macro-F1 | Binary macro-F1 | Four-state CE |
|---|---|---:|---:|---:|---:|
| ROAD-Waymo | Framewise MLP | 9 | 66.06% | 81.89% | 0.659 |
| ROAD-Waymo | BiLSTM | 11 | **70.25%** | **84.14%** | **0.617** |
| LOKI | Framewise MLP | 10 | 72.27% | 81.67% | 0.426 |
| LOKI | BiLSTM | 8 | **77.69%** | **84.88%** | **0.346** |

The original Euro-PVI pass encoded all 265 sequences and failed in scoring because the scorer and extractor used different logits keys. Evaluation-only retry `evaluation-retry-20261210/` at revision `b7ae701` completed on all 1,000 tracks and 15,606 labeled timesteps. It reused both training runs and saved predictions before scoring. Find the matched results in `evaluation-retry-20261210/summary.json`, with the per-fold scores in `road-euro-pvi-zero-fit.csv` in the same directory and the retry log in `evaluation-retry-20261210.log`.

| ROAD → Euro-PVI label set | Framewise MLP error at 60% coverage | BiLSTM error at 60% coverage |
|---|---:|---:|
| Four-state | 12.07% | **6.47%** |
| Binary crossing | 1.75% | **0.45%** |

The BiLSTM improves source validation on both datasets and lowers Euro-PVI error in all five folds for both label sets. The result supports learned temporal context with the same multimodal inputs and nearly identical parameter counts in this seed-0 comparison.

### Auxiliary branch supervision pilot

Test whether auxiliary behavior prediction from each sensor alone improves the ROAD full model. Add one linear four-state classifier to each normalized 128-D RGB and LiDAR descriptor. The RGB auxiliary classifier receives the descriptor before branch dropout. Both reuse the main model's spatial readouts. At inference, evaluate the main BiLSTM classifier only.

Optimize main track CE plus `0.1 × RGB CE + 0.1 × LiDAR CE`. Each auxiliary CE averages labeled, unpadded timesteps on which its sensor is available. Tracks without such timesteps contribute zero to that term. Keep the 64-track logical batch average, the original seed-0 recipe, and main-head F1 and CE for source-validation selection. Report the existing training F1 and CE on the main head. Compare against the original full model and the fixed 50/50 late-fusion diagnostic. [Aalto command](../../README.md#e005-auxiliary-branch-supervision).

Revision `c61bcc4` is ready to fetch on Aalto. CPU checks covered loss masks, gradient isolation, a complete optimizer update with both losses, and strict checkpoint reload for main-head inference. The active Aalto checkout was left in place during training.

The Aalto run `outputs/experiments/E005/runs/road-waymo-branch-supervision-s0-20261201-221505/` completed 43 epochs under F1 patience. All scores below are on ROAD validation for the main behavior head.

| Source checkpoint rule | Original full model epoch / macro-F1 / CE | Auxiliary supervision epoch / macro-F1 / CE |
|---|---:|---:|
| Best macro-F1 | 15 / 70.36% / 0.683 | 28 / 72.04% / 0.790 |
| Minimum CE | 11 / 70.25% / 0.617 | 9 / 69.24% / 0.624 |

Auxiliary supervision raises best-F1 source performance by 1.68 points with higher validation CE. At minimum-CE selection, the original model has higher F1 and slightly lower CE. The fixed 50/50 late-fusion diagnostic reaches 72.47% F1 and 0.546 CE on the same validation split. Euro-PVI transfer has yet to be evaluated for the auxiliary model.
