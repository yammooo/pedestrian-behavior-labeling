# E006b — Direct transfer to Euro-PVI

Compare the frozen ROAD-only and LOKI-only [E005 checkpoints](../E005-spatial-representations/README.md#source-training-and-validation) and the [E006a joint checkpoint](../E006a-joint-road-loki/README.md#results) on identical [Euro-PVI](../../docs/datasets/euro-pvi.md) tracks. Each model uses its original head and training normalization. No Euro-PVI data is used for task-model selection.

## Dataset readiness

The T9 package passed the referenced-file and label-association audit. Some adjacent sequences start roughly one camera frame after the previous sequence ends. Group sequences transitively when their image-timestamp intervals are five seconds apart or less. Split the resulting 239 groups by shuffling the sorted group membership lists with NumPy's default generator, seed 0. This keeps nearby clips together given the available timestamps. Independence across groups from the same original drive remains unverified. The audit records the exact split and release hashes. No model outputs informed it.

| Split | Timestamp groups | Sequences | Tracks | Native labeled frames | Nominal 5 Hz labels | Waiting at 5 Hz |
|---|---:|---:|---:|---:|---:|---:|
| Calibration | 119 | 132 | 531 | 16,543 | 8,416 | 433 |
| Assessment | 120 | 133 | 469 | 14,138 | 7,190 | 388 |

Every class is supported in both partitions. The 5 Hz figures use every other native frame from each track's first labeled frame. They precede the input adapter. [Audit and exact partition](../../outputs/experiments/E006b/dataset-readiness-20261123/audit.json) · [Audit script](../../outputs/experiments/E006b/dataset-readiness-20261123/audit.py).

## Evaluation preparation

The [Euro-PVI adapter](../../src/pedestrian_behavior/experiments/e006b_euro_pvi.py) reads one sequence at a time and encodes shared sweeps and crops once. All three model checkpoints and both frozen encoders are available on Aalto.

- Recompute geometry from raw positions on the track-relative nominal 5 Hz grid in the first estimated ego-heading frame. Keep the estimate's provenance and use the existing derivative and validity rules.
- Use the same DINO crop for usable tracked boxes, including in-image estimates. Retain box provenance for analysis. Box velocities use adjacent valid boxes from the same mask, segmentation or estimate source. A missing box or image makes RGB unavailable.
- Read LiDAR XYZ as `(forward, left, up) = (z, -x, -y)`. The frozen encoder uses XYZ and ignores the strength placeholder. Encode the available camera view, then apply the existing 20 m crop centered on the 3D pedestrian position. Euro-PVI lacks pedestrian cuboids. **Decision for E006b:** set the inside-box cue to zero at both Utonia stages for all three models, based on the [ROAD cue check](#inside-box-cue-check-on-road).

Reuse the resulting DINO and Tiny-Utonia features across the three checkpoints. The primary metric is track-weighted macro-F1 across all four classes. Each track contributes one unit to the confusion matrix, divided evenly across its labeled frames.

## Adapter smoke

Passed on Aalto at `13c764e` using calibration sequences `0067`, `0158` and `0339`. The five tracks retained all **100 labeled 5 Hz slots** across four classes. Geometry was usable on all 100 slots, RGB on **78**, and LiDAR on **96**. The smoke included **18 LiDAR-only** and **four geometry-only** slots. Tiny-Utonia encoded **84 distinct sweeps** once, and the same spatial features were passed to all three checkpoints.

All checkpoints produced finite logits for the same track IDs, frame indices, targets and modality masks. Both Utonia stages had zero inside-box cues. [Smoke summary](../../outputs/experiments/E006b/smoke-20261123/summary.json) · [Run command](../../README.md#e006b-euro-pvi-smoke).

## Results

Completed 2026-11-23. The three frozen seed-0 checkpoints scored the same **469 tracks and 7,190 labeled 5 Hz frames** from 133 sequences (120 timestamp groups). RGB was usable on 7,096 frames and LiDAR on 7,105. The full run took 6 min 5 s on Aalto and encoded 4,407 distinct sweeps. Saved predictions match across models in track IDs, frames, labels and sensor masks, and reproduce the reported metrics.

| Training source | Epoch | Track-weighted macro-F1 | Track-weighted accuracy | Pooled-frame macro-F1 | Track CE ↓ |
|---|---:|---:|---:|---:|---:|
| ROAD-Waymo | 15 | **62.10%** | **75.00%** | 61.87% | **0.728** |
| LOKI | 14 | 59.62% | 71.54% | 59.57% | 0.923 |
| ROAD-Waymo + LOKI | 30 | 60.58% | 69.28% | **62.06%** | 1.330 |

Joint training scores **1.51 pp below ROAD-only** and **0.96 pp above LOKI-only** on the primary metric. It leads ROAD-only by 0.19 pp when every frame gets equal weight, and has the highest track CE. These results describe one checkpoint per training setup on this screened Euro-PVI population. The 531-track calibration split remains available for a separate coverage and error analysis.

| Ground-truth class | Frames | Tracks with class | ROAD F1 | LOKI F1 | Joint F1 |
|---|---:|---:|---:|---:|---:|
| Moving | 3,864 | 314 | **82.53%** | 79.35% | 76.30% |
| Stopped | 1,114 | 100 | 61.00% | 58.40% | **64.77%** |
| Waiting to cross | 388 | 35 | 25.90% | **38.44%** | 38.19% |
| Crossing | 1,824 | 118 | **78.95%** | 62.30% | 63.07% |

![Track-weighted F1 by class for ROAD-only, LOKI-only and joint on Euro-PVI](../../outputs/experiments/E006b/runs/euro-pvi-assessment-20261123-113400/per-class-f1.png)

ROAD-only has the strongest Crossing result. The LOKI and joint checkpoints predict Moving for **44.88%** and **25.57%** of Crossing ground truth, compared with **10.02%** for ROAD-only. Waiting is the weakest class for all three. Joint improves Waiting recall over ROAD-only (**35.98% vs 24.46%**), and LOKI reaches nearly the same Waiting F1 as joint with higher precision (**62.96% vs 40.69%**).

![Row-normalized track-weighted confusion matrices for all three models](../../outputs/experiments/E006b/runs/euro-pvi-assessment-20261123-113400/track-weighted-confusion.png)

Rows are ground truth, columns are predictions, and diagonal entries are track-weighted recall. The metrics files retain the raw and track-weighted counts and per-class precision, recall and F1. [F1 SVG](../../outputs/experiments/E006b/runs/euro-pvi-assessment-20261123-113400/per-class-f1.svg) · [Confusion SVG](../../outputs/experiments/E006b/runs/euro-pvi-assessment-20261123-113400/track-weighted-confusion.svg) · [Run summary and all metrics](../../outputs/experiments/E006b/runs/euro-pvi-assessment-20261123-113400/summary.json) · [Aalto command](../../README.md#e006b-euro-pvi-assessment).

The assessment used revision `bad5928`. The calibration-only runner smoke at the same revision verified its metrics and figure exports and is preserved on Aalto under `outputs/experiments/E006b/evaluation-smoke-20261123/`.

### ROAD and LOKI probability ensemble

Average the two source models' softmax vectors equally on the same 469 tracks and 7,190 labeled frames. Use the largest mean probability to rank labels, retain score ties and take the first threshold reaching each target coverage. Track weights are the same as in the single-model comparison. This is a replay of the saved direct-transfer predictions with no weight fitting.

| Model | Macro-F1 | Error at 30% coverage | Error at 60% coverage |
|---|---:|---:|---:|
| ROAD | 62.10% | 4.34% | 10.83% |
| Joint | 60.58% | 8.14% | 18.82% |
| ROAD and LOKI probability mean | 64.62% | 1.33% | 9.51% |

The two source models' predictions complement each other on this assessment set. The fixed-coverage scores describe error ranking with retrospective assessment cutoffs. They do not estimate deployment coverage under a transported error threshold. [Frozen prediction archives](../../outputs/experiments/E006b/runs/euro-pvi-assessment-20261123-113400/).

**Ranking replay.** Keep ROAD's class decisions and rank frames by the maximum of the averaged probabilities. Error is **1.33% at 30% coverage** and **9.51% at 60% coverage**, identical to the ensemble's errors. All 2,198 and 4,239 accepted frames respectively have the same label from ROAD and the ensemble. On these accepted sets, the ensemble improves selection while preserving ROAD's labels. In 2,000 paired bootstrap samples of the 120 timestamp groups, seed 0, recompute both coverage cutoffs within each sample. The 95% percentile intervals for the error difference relative to ROAD's ranking are **−5.31 to −0.85 pp** at 30% and **−4.62 to +1.48 pp** at 60%. This is a descriptive replay of the inspected Euro-PVI assessment.

At 30% coverage, Crossing → Moving accounts for **3.31 pp** of accepted error for joint and **0.70 pp** for ROAD. Moving → Crossing accounts for **2.23 pp** and **1.35 pp**, respectively. A LiDAR diagnostic should measure both confusions.

## Inside-box cue check on ROAD

Replayed the ROAD-trained E005 checkpoint at epoch 15 on all 1,110 ROAD validation tracks. Both passes used the same cached batches. The second pass zeroed only the final inside-box column at both Utonia stages and retained LiDAR validity. The original pass reproduced every saved logit exactly. At least one inside-box token was present on 37,443 of 45,388 scored frames across 1,089 tracks.

| Track-weighted F1 | Original flag | Flag zeroed | Change |
|---|---:|---:|---:|
| Macro | 70.36% | 69.94% | −0.42 pp |
| Moving | 83.54% | 83.42% | −0.11 pp |
| Stopped | 72.76% | 72.54% | −0.22 pp |
| Waiting to cross | 51.97% | 50.64% | −1.33 pp |
| Crossing | 73.16% | 73.14% | −0.02 pp |

Track CE changed from 0.6832 to 0.6813. The small overall change supports using zero for the first Euro-PVI comparison. Waiting was the most sensitive class. This check isolates the cue on ROAD, and the effect on other checkpoints or with Euro-PVI's camera-only LiDAR remains unknown. [Summary](../../outputs/experiments/E006b/diagnostics/road-e005-inside-box-cue-20261123/summary.json) · [Replay script, run at `308e29f`](../../scripts/check-e006b-inside-box.py).
