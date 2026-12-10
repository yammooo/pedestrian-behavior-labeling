# E006a — Joint ROAD–LOKI training

Can one model trained jointly on ROAD-Waymo and LOKI match the two [single-source E005 models](../E005-spatial-representations/README.md#source-training-and-validation) on their own validation sets? This is the first [E006 multi-source comparison](../E006-multi-source-training/README.md).

## Protocol

Train one shared E005 geometry + spatial DINO + Tiny-Utonia BiLSTM-96 and classification head from fresh weights with seed 0. Reuse both feature caches, the frozen splits and the [E005 optimizer recipe](../E005-spatial-representations/README.md#loki-training-pilot). Fit one geometry normalization on both training sets. The two shuffled source queues carry over across epochs. Each epoch uses 6,477 visits per source over 203 updates, 32 tracks per source per update and 13 per source in the final update. ROAD tracks repeat after its queue is exhausted.

Validate each full split separately. Checkpoint selection maximizes the simple mean of the two track-weighted macro-F1 scores, with mean track CE and then earlier epoch breaking ties. Patience is 15 epochs. [Launch and calibration](../../README.md#e006a-joint-training).

## Results

Completed 2026-11-23 on Aalto. The joint run selected **epoch 30** and stopped at epoch 45 on patience after **29 h 48 min**. Each single-source reference is its own F1-selected checkpoint. Validation tracks, labels and GT masks match exactly.

| Validation | Tracks | E005 single-source F1 | E006a joint F1 | Δ F1 | Track CE, single → joint |
|---|---:|---:|---:|---:|---:|
| ROAD-Waymo | 1,110 | 70.36% | **70.68%** | +0.32 pp | 0.683 → 1.075 |
| LOKI | 1,861 | **79.36%** | 79.10% | −0.26 pp | 0.361 → 0.442 |
| Equal-dataset mean | | 74.86% | **74.89%** | +0.03 pp | 0.522 → 0.759 |

Joint training roughly matches the two separate models on validation, with higher CE on both datasets. The largest class changes are ROAD Crossing F1 (**73.16% → 76.86%**) and ROAD Stopped F1 (**72.76% → 70.77%**). From epoch 30 to 45, online training CE falls from 0.104 to 0.070 and mean validation CE rises from 0.759 to 0.854.

This is one seed and both validation sets informed selection. ROAD and LOKI held-out tests remain closed for E006. The [Euro-PVI results](../E006b-euro-pvi-direct-transfer/README.md#results) compare this checkpoint with both single-source models on the same third-dataset tracks.

### Selective labeling on source validation

Replay max-softmax confidence on the same source validation frames for the specialist and joint checkpoint. Report track-weighted error at fixed coverage on full validation. Separately, choose a threshold for 5% empirical error on the existing recording-grouped calibration half and apply it unchanged to assessment. For ROAD use the E005 split (418/692 tracks) and for LOKI the E004a split (930/931 tracks).

| Source validation | Model | Error at 30% coverage | Error at 60% coverage | Assessment coverage / error at the 5% calibration target |
|---|---|---:|---:|---:|
| ROAD | ROAD-only | 5.21% | 10.69% | 40.93% / 8.07% |
| ROAD | Joint | 6.38% | 11.38% | 22.48% / 4.10% |
| LOKI | LOKI-only | 1.15% | 2.70% | 84.56% / 7.88% |
| LOKI | Joint | 0.36% | 2.75% | 77.07% / 6.79% |

On ROAD, the two models have almost identical all-frame errors (22.93% and 22.95%), and joint's fixed-coverage error is higher. Its calibration cutoff is also more conservative, so the low assessment error at that cutoff comes with substantially less coverage. On LOKI, both models rank their most reliable 60% of frames well, and both calibrated cutoffs overrun 5% on assessment. The recordings in both halves previously informed checkpoint selection. [Saved-prediction replay](../../outputs/experiments/E006a/source-validation-coverage-20261126/summary.json).

## Dataset structure before the head

Replay the selected checkpoint on both validation splits and take the 128-D features after the final LayerNorm. PCA and UMAP each pool equal numbers per dataset and behavior class, capped at five accepted-GT frames per track and 40 per recording. Fit separate projections for the pooled sample and for the subset with both RGB and LiDAR at the scored frame. A linear dataset probe uses five recording-grouped folds on the original features, with separate probes within each behavior class and an availability-only reference.

The replay on Aalto reproduced every saved logit exactly and exported **105,619 labeled frames**. Both projections mainly organize the points by behavior. ROAD and LOKI overlap broadly in PCA, while UMAP shows some dataset-dominated neighborhoods inside the behavior groups.

| Class-balanced cohort | Sampled frames | Dataset probe, 128-D | Dataset probe, availability flags only |
|---|---:|---:|---:|
| Natural availability | 792 | 86.24% | 77.90% |
| RGB and LiDAR present at the scored frame | 672 | 89.43% | 50.00% |

Scores are balanced accuracy on recordings held out from the probe. In the both-sensor cohort, within-class accuracy is **87.50% Moving, 89.29% Stopped, 91.07% Waiting, and 80.95% Crossing**. Dataset identity remains recoverable with behavior and current-frame availability controlled. The two cohorts use different samples. The full-track model can still see missingness elsewhere in the track, and the diagnostic leaves open whether the behavior head uses the dataset signal or suffers from it on a new dataset.

[PCA PNG](../../outputs/experiments/E006a/embedding-diagnostic-20261123/analysis/pca.png) · [PCA SVG](../../outputs/experiments/E006a/embedding-diagnostic-20261123/analysis/pca.svg) · [UMAP PNG](../../outputs/experiments/E006a/embedding-diagnostic-20261123/analysis/umap.png) · [UMAP SVG](../../outputs/experiments/E006a/embedding-diagnostic-20261123/analysis/umap.svg) · [Numerical results](../../outputs/experiments/E006a/embedding-diagnostic-20261123/analysis/summary.json) · [Extraction](../../scripts/extract-e006a-embeddings.py) · [Analysis](../../scripts/analyze-e006a-embeddings.py).

## Run evidence

The completed attempt used revision `d0a7079` and retains the original E005 artifact paths on Aalto. [W&B run](https://wandb.ai/yammo-unipd/pedestrian-behaviour-labeling/runs/0ypb6d29) · [Provenance](../../outputs/experiments/E005/runs/joint-g-rgb-utonia-s0-20261122-001910/provenance.json) · [Epoch history](../../outputs/experiments/E005/runs/joint-g-rgb-utonia-s0-20261122-001910/history.json) · [Loss curve](../../outputs/experiments/E005/runs/joint-g-rgb-utonia-s0-20261122-001910/plots/loss.svg) · [ROAD metrics](../../outputs/experiments/E005/runs/joint-g-rgb-utonia-s0-20261122-001910/road-waymo-validation/metrics.json) · [LOKI metrics](../../outputs/experiments/E005/runs/joint-g-rgb-utonia-s0-20261122-001910/loki-validation/metrics.json).

[Calibration](../../outputs/experiments/E005/benchmarks/joint-20261121-174411/benchmark.json) selected two-track microbatches, eight-frame chunks and four readers at 6.59 s median per matched update. The [first attempt](../../outputs/experiments/E005/runs/joint-g-rgb-utonia-s0-20261121-174411/status.json) completed 203 updates but stopped before the first checkpoint when validation metrics received predictions without recording IDs. The completed retry carries those IDs and reused the calibration.
