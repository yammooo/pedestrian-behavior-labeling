# E007 — Cross-dataset representation learning

Can a single offline labeler learn from ROAD-Waymo and LOKI while transferring more reliably to Euro-PVI? The [E006a joint model](../E006a-joint-road-loki/README.md) matches the specialists on source validation, while [ROAD-only leads on Euro-PVI](../E006b-euro-pvi-direct-transfer/README.md#results). Dataset identity is readable from the joint features even within a behavior class when both sensors are present at the scored frame. Whether the classifier relies on that signal remains open.

- [E007a cross-source contrastive training](../E007a-cross-source-contrastive/README.md#epoch-6-plain-ce-control) adds 1.08 pp Euro-PVI F1 at 100 tracks over the plain joint model at epoch 6. Error rises at 30% coverage and is nearly tied at 60%. ROAD retains lower error at both operating points.
- The matched epoch-6 control closed the contrastive comparison. The planned E007b masking follow-up was dropped before implementation.

## Class-conditional domain-adversarial pilot

Test whether reducing dataset decodability within each behavior class improves transfer. Train the same joint E005 model from seed 0 for six epochs against the saved [plain joint epoch-6 control](../E007a-cross-source-contrastive/README.md#epoch-6-plain-ce-control). Use the same frozen caches, source splits, normalization, joint sampling and behavior CE.

A training-only classifier predicts ROAD-Waymo versus LOKI from the final 128-D features and the true behavior class. Its CE averages within each track and behavior, then weights the two sources and supported classes equally per logical update. Gradient reversal applies `−0.3` to this loss's gradient into the features. The classifier uses AdamW at `3e-4` from the first update. The E005 model keeps the original warmup. Measure the two feature gradient norms over the first eight updates.

The [source-only CPU smoke](../../outputs/experiments/E007/runs/domain-smoke-cpu-20261207-92b21e7/summary.json) passed the gradient sign and isolation check. At `λ=0.1`, the scaled gradient was **3.31%** of the behavior gradient norm at the median update, with a **1.96–5.25%** range over eight smaller updates of 16 tracks. This motivated the single `λ=0.3` pilot.

Use the epoch-6 `last.pt` for the matched comparison. Validate on ROAD and LOKI during training, then compare dataset probe accuracy, source behavior F1 and Euro-PVI error at matched coverage. The latter is a separate evaluation, with Euro-PVI excluded from training and checkpoint selection. [Aalto command](../../README.md#e007-domain-adversarial-pilot).

### Source validation

The `λ=0.3` run completed six epochs on Aalto at revision `99cfdca`. The table compares epoch 6 for all three seed-0 runs. Values are track-weighted.

| Model | ROAD macro-F1 | LOKI macro-F1 | Mean macro-F1 | Mean CE |
|---|---:|---:|---:|---:|
| Plain joint CE | 70.68% | 76.07% | 73.37% | 0.475 |
| Cross-source contrastive | 71.54% | 76.29% | 73.92% | 0.472 |
| Domain-adversarial | 68.87% | 76.38% | 72.62% | 0.503 |

Relative to plain joint training, the adversarial model loses 1.81 points of ROAD macro-F1 and gains 0.31 on LOKI. Across the first eight updates, its scaled domain gradient was 9.64% of the behavior gradient norm at the median (range 7.18–15.03%). The training adversary reaches 52.77% balanced accuracy at epoch 6. A separate probe on frozen features is needed to measure held-out dataset decodability.

The Aalto run is under `outputs/experiments/E007/runs/domain-adversarial-lambda03-e6-20261207-160922/`. The terminal `last.pt` contains the inference model at epoch 6.

### Euro-PVI without target fitting

Evaluate the original heads on the same five timestamp-grouped folds as [E006c](../E006c-euro-pvi-head-adaptation/README.md). Each fold uses 200 labeled tracks to choose a cutoff targeting 5% error and 200 separate tracks to measure its coverage and error. The comparison covers 1,000 tracks and 15,606 labeled frames. All metrics are track-weighted. Error at 60% coverage ranks predictions within each assessment fold and combines the accepted weights across folds.

| Label set | Source model | Macro-F1 | Error at 60% coverage | Coverage at calibrated cutoff | Observed error at cutoff |
|---|---|---:|---:|---:|---:|
| Four-state | Plain joint CE, epoch 6 | 66.07% | 9.37% | 43.48% | 5.91% |
| Four-state | Domain-adversarial, epoch 6 | 64.53% | **8.32%** | 43.16% | 5.38% |
| Four-state | ROAD-Waymo only, epoch 15 | 63.37% | 9.58% | 38.36% | 5.50% |
| Binary | Plain joint CE, epoch 6 | 83.24% | 0.80% | 84.02% | 5.03% |
| Binary | Domain-adversarial, epoch 6 | 86.67% | 0.62% | 87.97% | 5.35% |
| Binary | ROAD-Waymo only, epoch 15 | 87.60% | **0.54%** | 90.63% | 5.53% |

For four-state annotation, domain-adversarial training reduces error at 60% coverage by 1.05 percentage points versus plain joint CE and improves four of five folds at that operating point. Overall macro-F1 falls 1.54 points. The calibrated cutoff accepts almost the same amount, with slightly lower error across folds. Three of five folds still exceed the 5% target. For binary crossing, the adversarial model improves over the plain joint control at 60% coverage, and ROAD-Waymo alone retains the lowest error at that coverage. These are exploratory results from one source-training seed.

[Run summary and per-fold results](../../outputs/experiments/E007/runs/euro-pvi-zero-fit-20261208-103343/evaluation/summary.json) · [Prediction extraction](../../scripts/extract-e007-domain-zero-fit.py) · [Scoring](../../scripts/evaluate-e007-domain-zero-fit.py)

### Full training follow-up

Train from seed 0 with the same adversarial objective and the [E006a recipe](../E006a-joint-road-loki/README.md#protocol), including a 100-epoch cap and 15-epoch F1 patience. Save the best mean source macro-F1 and lowest mean source behavior CE checkpoints. For the plain joint control, reuse the E006a best-F1 checkpoint at epoch 30 and the verified epoch-6 replay at its historical minimum CE of 0.475019.

Aalto checkout `~/projects/pedestrian-behavior-labeling-e007-full` at `f0aff43`. Use the pilot launcher with `--full-training` and a fresh output directory. `best.pt` and `best-ce.pt` store the two selections.

The original follow-up plan specified an F1-selected primary comparison and a CE-selected sensitivity check on the five Euro-PVI folds above. The pilot informed this follow-up on the same Euro-PVI benchmark.

### Minimum-CE paper comparison

The paper replay uses the full adversarial run's `best-ce.pt` and the verified plain-joint epoch-6 checkpoint. Joint checkpoint CE is the equal mean of ROAD and LOKI track-weighted four-state validation CE. Earlier epochs win exact ties. The original-head comparison uses the [same five Euro-PVI folds and calibrated cutoffs](../E006c-euro-pvi-head-adaptation/README.md#minimum-ce-paper-replay) for both label sets. The six-epoch pilot above remains a separate comparison.

The full run finished after 24 epochs under F1 patience. Minimum CE selected epoch 6 and best F1 selected epoch 9. The selected epoch-6 tensors and normalization match the pilot exactly, so the five-fold comparison reused the pilot logits. The full run and its two checkpoints are under `outputs/experiments/E007/runs/domain-adversarial-lambda03-full-20261208-110542/` on Aalto.

| Joint checkpoint | Selection | ROAD validation F1 | LOKI validation F1 | Mean F1 | Mean CE |
|---|---|---:|---:|---:|---:|
| Plain, epoch 6 | Minimum CE | 70.68% | 76.07% | 73.37% | **0.475** |
| Adversarial, epoch 6 | Minimum CE | 68.87% | 76.38% | 72.62% | 0.503 |
| Adversarial, epoch 9 | Best F1 | 70.97% | 79.13% | **75.05%** | 0.508 |

Euro-PVI uses the minimum-CE source checkpoints with zero fitting tracks. Values are pooled track-weighted percentages over the five folds. The cutoff is chosen on 200 labeled validation tracks per fold at the 5% error target.

| Source checkpoint | Four-state F1 | Error at 60% | Cutoff coverage / error | Binary F1 | Error at 60% | Cutoff coverage / error |
|---|---:|---:|---:|---:|---:|---:|
| Plain joint, epoch 6 | **66.07** | 9.37 | 43.48 / 5.91 | 83.24 | 0.80 | 84.02 / 5.03 |
| Adversarial joint, epoch 6 | 64.53 | 8.32 | 43.16 / 5.38 | 86.67 | 0.62 | 87.97 / 5.35 |
| ROAD only, epoch 11 | 63.86 | **6.47** | 54.04 / 5.66 | **87.97** | **0.45** | 93.57 / 5.45 |

The adversarial model retains the pilot's 1.05-point gain over plain joint at 60% four-state coverage, with lower pooled F1. The minimum-CE ROAD baseline has lower error than either joint model at 60% coverage in both label sets. The four-state adversarial cutoff gives slightly lower observed error than ROAD and accepts 10.88 percentage points less coverage. This is a seed-0 comparison on the previously inspected Euro-PVI folds. [Zero-fitting fold metrics](../../outputs/experiments/E006c/paper-min-ce-20261208/euro-pvi/zero-anchors.json) · [Checkpoint and reuse provenance](../../outputs/experiments/E006c/paper-min-ce-20261208/extraction/manifest.json).
