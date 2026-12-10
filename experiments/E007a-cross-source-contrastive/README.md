# E007a — Cross-source contrastive training

Does pairing ROAD-Waymo and LOKI frames by behavior during joint training improve reliability on Euro-PVI? Compare with [E006a joint CE](../E006a-joint-road-loki/README.md) and the [E005 ROAD specialist](../E006b-euro-pvi-direct-transfer/README.md#results).

## Training

Start from fresh weights with seed 0. Reuse E006a's multimodal BiLSTM, feature caches, splits, pooled training normalization, optimizer and warmup. Each logical update uses 32 track visits per source, with 13 per source in the final update. Training uses the calibrated physical microbatch and full-track context.

Add **0.1 × contrastive loss** to the unchanged equal-track CE. The contrastive loss uses L2-normalized 128-D features after the final LayerNorm at temperature **0.1**. Each track can contribute up to two anchors, at most one per class. A slot is eligible if its GT and the two slots on each side are accepted and have the same label. Sample eligible classes uniformly without replacement, then one eligible slot uniformly per chosen class. Sensor availability and speed play no role in selection.

For each anchor, sample one same-class positive and up to one negative per other class from the opposite source in the previous logical update. Use that update's detached anchor embeddings, held fixed across the current update's microbatches. An anchor contributes only when it has a positive and at least one negative. Average contributing anchors within each track and average across all tracks in the update, using zero for tracks without a usable pair. The first update uses CE alone. Ordinary CE still scores every accepted GT slot, including transitions.

## Selection and evaluation

Validate both full source splits after each epoch. Stop at 40 epochs or after 10 consecutive epochs without a strict improvement in equal-source validation macro-F1. Save separate checkpoints.

| Checkpoint | Selection |
|---|---|
| `best-f1.pt` | Highest equal-source mean track-weighted macro-F1, then lowest equal-source mean CE, then earliest epoch |
| `best-ce.pt` | Lowest equal-source mean track CE, then earliest epoch |

In E006a, minimum validation CE was 0.475 at epoch 6. The F1-selected epoch 30 reached 74.89% mean F1 at 0.759 CE. E006a retained epoch 30 but not epoch 6, so its checkpoint serves as the historical F1-selected control. Both E007a criteria are source-only.

Compare both E007a checkpoints with the saved controls on the same [Euro-PVI assessment tracks](../E006b-euro-pvi-direct-transfer/README.md), using the frozen head and training normalization. Report track-weighted macro-F1 and max-softmax error at 30% and 60% track-weighted frame coverage. Euro-PVI errors motivated this experiment, so the replay is exploratory. ROAD and LOKI held-out tests stay closed.

## Launch

[Aalto command](../../README.md#e007a-cross-source-contrastive-training). The two-update CUDA smoke at revision `758b23f` finished in 24 seconds using the original caches. It recorded 54 anchors with usable cross-source pairs, reloaded both selection checkpoints, and wrote loss plots and offline W&B logs. The first smoke stopped before updates because its wrapper lacked microbatch loading. Both attempts are under `outputs/experiments/E007a/runs/`.

## Source validation results

The [seed-0 run](../../outputs/experiments/E007a/runs/joint-s0-20261126-170812/) completed on Aalto on 2026-11-27. It stopped at epoch 19 on patience after 12 h 35 min.

| Checkpoint | Epoch | ROAD F1 | LOKI F1 | Mean F1 | Mean CE |
|---|---:|---:|---:|---:|---:|
| E006a best F1 | 30 | 70.68% | 79.10% | 74.89% | 0.759 |
| E007a best F1 | 9 | 70.77% | 77.67% | 74.22% | 0.493 |
| E007a best CE | 6 | 71.54% | 76.29% | 73.91% | 0.472 |

Both E007a checkpoints have lower source CE than the historical F1-selected E006a checkpoint. E006a reached comparable CE at epoch 6, so comparing selected checkpoints alone cannot attribute the CE difference to contrastive training. The mean source F1 is lower for both E007a checkpoints.

## PCA and UMAP

Replay both checkpoints on ROAD and LOKI validation and extract features before the classifier. Use the same dataset/class-balanced frames, five-frame track cap, and 40-frame recording cap as the [E006a projection](../E006a-joint-road-loki/README.md#dataset-structure-before-the-head), including its separate cohort with both RGB and LiDAR at the scored frame. The projections are fitted separately for each checkpoint. Compare behavior and dataset structure within each panel. The recording-grouped linear probe measures how well dataset identity can be read from the original 128-D features.

Both replays cover the same 105,619 labeled frames, and the best-F1 replay reproduces the archived logits exactly. The plots and probes use identical frame identities across all models. Dataset identity is easier to decode from either E007a checkpoint, including among examples that have both sensors. This single-seed diagnostic leaves open how much the behavior head uses that information on Euro-PVI.

| Cohort | Frames | E006a | E007a best F1 | E007a best CE | Availability flags only |
|---|---:|---:|---:|---:|---:|
| Class-balanced validation | 792 | 86.24% | 99.37% | 99.49% | 77.90% |
| Both sensors at the scored frame | 672 | 89.43% | 98.36% | 98.21% | 50.00% |

Values are recording-grouped balanced accuracy for dataset prediction. PCA retains visible behavior structure. UMAP shows dataset-dominated neighborhoods within parts of that structure.

| Checkpoint | PCA | UMAP | Probe results |
|---|---|---|---|
| Best F1 | [PNG](../../outputs/experiments/E007a/source-embeddings-20261127/best-f1/analysis/pca.png) · [SVG](../../outputs/experiments/E007a/source-embeddings-20261127/best-f1/analysis/pca.svg) | [PNG](../../outputs/experiments/E007a/source-embeddings-20261127/best-f1/analysis/umap.png) · [SVG](../../outputs/experiments/E007a/source-embeddings-20261127/best-f1/analysis/umap.svg) | [JSON](../../outputs/experiments/E007a/source-embeddings-20261127/best-f1/analysis/summary.json) |
| Best CE | [PNG](../../outputs/experiments/E007a/source-embeddings-20261127/best-ce/analysis/pca.png) · [SVG](../../outputs/experiments/E007a/source-embeddings-20261127/best-ce/analysis/pca.svg) | [PNG](../../outputs/experiments/E007a/source-embeddings-20261127/best-ce/analysis/umap.png) · [SVG](../../outputs/experiments/E007a/source-embeddings-20261127/best-ce/analysis/umap.svg) | [JSON](../../outputs/experiments/E007a/source-embeddings-20261127/best-ce/analysis/summary.json) |

## Euro-PVI head adaptation

Replay each checkpoint's original head, then fit only its linear classifier on the same five saved 100-track draws from [E006c](../E006c-euro-pvi-head-adaptation/README.md#split-and-budgets). Start every fit from the original classifier and include update 0 in selection. Freeze the source normalization and the body. Share native feature extraction across the two checkpoints. Keep the 194 development/calibration and 469 assessment tracks fixed. Use development macro-F1 for checkpoint selection and its labels to set the 5% max-softmax cutoff, then report macro-F1, observed coverage and error, and error at matched 30% and 60% coverage on assessment. Use the F1-selected model for the main comparison with E006a. Both checkpoints remain visible.

[Aalto head fitting command](../../README.md#e007a-euro-pvi-head-adaptation).

The three-sequence CUDA extraction smoke at revision `55cb666` ran original-head evaluation and a one-track CPU fit for each checkpoint. Both wrote prediction archives and fixed-coverage metrics. The full comparison is user-launched.

### Euro-PVI results

Both original heads and all **10 fits** completed on Aalto on 2026-11-27 in **12 min 46 s** at revision `55cb666`. The run used the byte-identical E006c subset plan. Development/calibration has 194 tracks and assessment has 469 tracks with 7,190 labeled frames. The 100-track results average five matched draws. A budget of zero means zero fitting tracks. The original heads still use the 194 development tracks to set their confidence cutoffs.

| Source checkpoint | Original head F1 | F1 after 100 fitting tracks, mean ± SD | Assessment CE, original → fitted |
|---|---:|---:|---:|
| E006c ROAD | 62.10% | 63.04 ± 0.28% | 0.728 → 0.586 |
| E006c joint | 60.61% | 61.26 ± 0.27% | 1.330 → 1.176 |
| E006c LOKI | 59.67% | 64.25 ± 2.67% | 0.923 → 0.629 |
| E007a best F1, epoch 9 | 61.88% | 61.50 ± 1.54% | 0.765 → 0.703 |
| E007a best CE, epoch 6 | **67.55%** | **68.26 ± 0.16%** | 0.617 → 0.606 |

The best-CE checkpoint already leads the head-only comparison before fitting. Its advantage over E006c joint is **+6.94 pp** with the original head and **+7.00 ± 0.37 pp** across the five matched fits. Fitting adds **0.70 pp** to its own F1. All five fits select update 25. The best-F1 checkpoint gains **0.24 ± 1.30 pp** over E006c joint after fitting and scores **0.38 pp below its own original head**. Compared with the fitted best-F1 checkpoint, most of the best-CE F1 gain comes from Stopped (**57.47% → 69.88%**), Waiting to cross (**42.30% → 49.51%**) and Crossing (**64.81% → 70.96%**).

![Euro-PVI macro-F1 for original heads and the same five 100-track draws](../../outputs/experiments/E007a/runs/euro-pvi-head-20261127-080029/report/macro-f1.png)

The 100-track points show the five draws and their mean ± sample SD. [F1 figure SVG](../../outputs/experiments/E007a/runs/euro-pvi-head-20261127-080029/report/macro-f1.svg).

| Source checkpoint | Error at 30% / 60% coverage, original | Error at 30% / 60% coverage, fitted | Coverage / error at development cutoff, original | Coverage / error at development cutoff, fitted | Fitted draws at ≤5% error |
|---|---:|---:|---:|---:|---:|
| E006c ROAD | 4.34% / 10.81% | **3.35% / 9.41%** | 50.09% / 8.21% | 60.58% / 9.65% | 0/5 |
| E006c joint | 8.09% / 18.80% | 7.84% / 19.48% | 33.27% / 9.48% | 30.37% / 7.98% | 0/5 |
| E006c LOKI | 6.73% / 16.39% | 6.52% / 12.59% | 31.70% / 7.05% | 20.87% / 5.54% | 1/5 |
| E007a best F1 | 6.65% / 14.56% | 6.72% / 14.68% | 50.81% / 12.58% | 4.61% / 3.44% | 4/5 |
| E007a best CE | 6.90% / 12.71% | 6.09% / 11.97% | 53.33% / 11.80% | 49.62% / 10.51% | 0/5 |

Coverage and error use track-weighted frame mass. Fixed-coverage errors use the max-softmax ranking on assessment. The development cutoff targets 5% error on development and is then applied unchanged on assessment. ROAD has lower error than either E007a checkpoint at both fixed coverage levels in every fitted draw. Both E007a checkpoints improve on the fitted historical joint model at 60% coverage in all five draws. The best-CE cutoff exceeds 5% assessment error in every draw and retains only **1.93% of true Waiting** and **9.86% of true Stopped** weight on average. The fitted best-F1 cutoff achieves lower error by accepting very little, with coverage ranging from **0.42% to 13.89%**.

![Euro-PVI error at matched coverage and at the development-selected cutoff after head fitting](../../outputs/experiments/E007a/runs/euro-pvi-head-20261127-080029/report/coverage-error.png)

At left, error bars show sample SD across draws at the two scored coverage levels. At right, faint points are draws and solid points are their mean coverage and mean error. The dashed line marks 5% assessment error. [Coverage figure SVG](../../outputs/experiments/E007a/runs/euro-pvi-head-20261127-080029/report/coverage-error.svg).

The CE-selected checkpoint gives the strongest F1 in this comparison. ROAD leads at both matched coverage levels. These figures use the historical E006a epoch-30 checkpoint. The epoch-6 replay below separates the comparison at the same training duration from the comparison with the late checkpoint.

[Run summary](../../outputs/experiments/E007a/runs/euro-pvi-head-20261127-080029/summary.json) · [Provenance](../../outputs/experiments/E007a/runs/euro-pvi-head-20261127-080029/provenance.json) · [Matched E006c results](../E006c-euro-pvi-head-adaptation/README.md#results).

### Epoch-6 plain CE control

Replay the first six epochs of E006a with seed 0, the original source recipe and the original calibration. Use epoch 6 from `last.pt`, where the historical run reached its lowest mean source-validation CE (0.475). Check the source recipe and the ROAD and LOKI validation F1 and CE against the archived history before Euro-PVI evaluation. Compare with E007a's epoch-6 checkpoint at budgets 0 and 100, with the same five draws, development and assessment splits, and coverage metrics. This matches training duration and selection epoch for one seed. [Aalto command](../../README.md#e006a-epoch-6-comparison).

The replay reproduced the original ROAD and LOKI validation metrics exactly. It completed six epochs in 4 hours and evaluated the original head and five matched Euro-PVI fits in 12 min 29 s. The Euro-PVI split and subset-plan hash match the contrastive comparison.

| Epoch-6 checkpoint | Fitting tracks | Euro-PVI macro-F1 | Error at 30% / 60% coverage | Coverage / error at development cutoff |
|---|---:|---:|---:|---:|
| Plain joint CE | 0 | 66.40% | 4.29% / 11.42% | 55.96% / 10.18% |
| Contrastive | 0 | 67.55% | 6.90% / 12.71% | 53.33% / 11.80% |
| Plain joint CE | 100 | 67.18 ± 0.21% | 4.36% / 11.93% | 49.69% / 9.00% |
| Contrastive | 100 | 68.26 ± 0.16% | 6.09% / 11.97% | 49.62% / 10.51% |

At 100 tracks, switching the plain CE control from epoch 30 to epoch 6 raises F1 from **61.26% to 67.18%**. With both models at epoch 6, contrastive adds **1.08 ± 0.27 pp F1** and raises error at 30% coverage by **1.73 ± 0.39 pp**, both across all five draws. At 60% coverage the error difference is **+0.04 ± 0.26 pp**. Both development cutoffs overrun 5% assessment error in all five draws.

**Decision.** Close this contrastive recipe and drop the planned E007b masking follow-up. The matched control captures most of the F1 gain seen against the late baseline. The remaining F1 gain comes with worse low-coverage error, and the [source embedding probe](#pca-and-umap) shows dataset identity remains easy to read. Treat this as a negative result for selective labeling under this recipe. The evidence comes from one training seed and an already-inspected assessment split. ROAD remains the selective-labeling reference.

[Control summary](../../outputs/experiments/E007a/runs/euro-pvi-plain-ce-e6-20261127-093120/summary.json) · [Provenance](../../outputs/experiments/E007a/runs/euro-pvi-plain-ce-e6-20261127-093120/provenance.json).
