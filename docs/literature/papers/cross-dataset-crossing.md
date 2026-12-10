# Assessing Cross-dataset Generalization of Pedestrian Crossing Predictors

Gesnouin, Pechberti, Stanciulescu and Moutarde, IEEE Intelligent Vehicles Symposium, 2022. The full [author manuscript](https://arxiv.org/pdf/2201.12626) was reviewed on 2026-11-09. The venue and author order were checked on 2026-11-27. [Moutarde's institutional publication list](https://cv.hal.science/fabien-moutarde) · [Proceedings DOI](https://doi.org/10.1109/IV51971.2022.9827083).

## What was compared

Eleven crossing predictors are evaluated within and across PIE, JAAD-behavior and JAAD-all. Inputs include appearance, pose and 2D boxes; ego speed is excluded because JAAD lacks it. Sixteen-frame observations and 0.8 overlapping windows predict **future binary crossing**, not dense current states. All models use class-weighted training. Metrics include AUC/F1 and adaptively binned calibration errors. [Paper, §§II–III](https://arxiv.org/pdf/2201.12626).

Results show poor transfer and changing method rankings. Generic pretraining and probabilistic baselines receive additional calibration analysis. JAAD-all contains JAAD-behavior: their relationship is not an independent-dataset transfer pair. The paper points to the public PedestrianActionBenchmark implementation; adaptation code/weights and raw repeated-run provenance were not verified. [Paper, §§III–IV](https://arxiv.org/pdf/2201.12626).

## Relevance and boundary

This is close prior art for an **empirical pedestrian generalization paper without a new architecture**. “Strong within-dataset scores hide transfer failures” and “confidence must be evaluated under shift” are already established claims.

The inspected study does not provide matched target-label-budget curves or head-versus-temporal adaptation for our four-state RGB/LiDAR given-track task. That is a substantive comparison boundary, not proof of novelty. Its calibration metrics do not directly establish safe automatic-label coverage. Preserve raw per-class/observation results alongside F1, and disclose the prior inspection of both project datasets. [Focused comparison](../label-efficient-transfer.md).
