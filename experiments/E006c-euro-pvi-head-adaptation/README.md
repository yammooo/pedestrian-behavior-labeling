# E006c — Euro-PVI head adaptation

Does joint ROAD–LOKI source training give a better starting point for adapting to Euro-PVI than single-source training? The original comparison used ROAD-only and joint. The LOKI-only extension uses the same saved labeled-track draws to compare all three [E006b checkpoints](../E006b-euro-pvi-direct-transfer/README.md#results). Treat E006c as a follow-up on the same assessment population.

## Split and budgets

Retain the 469 assessment tracks from E006b. From its 531-track calibration pool, take the 119 audit timestamp groups in their stored order and permute them with NumPy's default generator, seed 1. Use the first 79 groups for fitting and the remaining 40 for development/calibration. Keep each timestamp group intact. Group definitions and release hashes come from the [E006b audit](../E006b-euro-pvi-direct-transfer/README.md#dataset-readiness).

| Split | Timestamp groups | Sequences | Tracks | 5 Hz GT frames | Tracks with Waiting to cross |
|---|---:|---:|---:|---:|---:|
| Fitting pool | 79 | 89 | 337 | 5,306 | 20 |
| Development/calibration | 40 | 43 | 194 | 3,110 | 17 |
| Assessment | 120 | 133 | 469 | 7,190 | 35 |

Fit on **25, 50, 100 or 250 complete tracks**, with five nested, recording-diverse draws per budget. Round-robin sampling uses timestamp groups and draw seeds 0–4, independent of the split seed and fit seed. Each paired fit uses the exact same tracks. Budget **0** is the original head. Report fitting labels and fixed development/calibration access separately. For example, the 100-track budget uses 294 target tracks for fitting, selection and calibration. The 469 assessment tracks are separate audit effort.

## Training and reporting

Reuse the Euro-PVI adapter, missing-input flags and zero inside-box cues. Extract each model's frozen 128-D representation using its own source normalization and the same DINO/Tiny-Utonia encoders. Start each independent fit from its source checkpoint's original 516-parameter classifier. Only the classifier learns. Reuse the [E005 head-fitting and coverage protocol](../E005-spatial-representations/head-adaptation.md#head-fitting-and-coverage), including update 0 as a selection candidate. The 194-track split selects by track-weighted macro-F1 and supplies the confidence cutoffs. At budget 0 its labels are used for the cutoff only.

Report assessment macro-F1 and empirical track-weighted frame coverage against budget, with mean and sample SD across the paired draws. The main coverage target is **5% calibration error**. Report achieved assessment error and class retention alongside coverage. The primary contrast is joint minus ROAD-only at **100 tracks**, with other budgets showing how it changes. This compares starting checkpoints with equal target access. Estimating annotation savings against target-only training would require a separate baseline.

[Aalto command](../../README.md#e006c-euro-pvi-head-adaptation).

The calibration-only smoke passed on Aalto at `e70943d` with an original-head evaluation and a one-track fit for each source. Smoke artifacts are under `outputs/experiments/E006c/smoke-20261123-131911/` on Aalto.

The first full attempt stopped before fitting when re-extracted ROAD-only logits differed slightly from the saved E006b logits. All 469 tracks and 7,190 labels aligned. One predicted class changed and macro-F1 shifted by 0.00029 percentage points. The final comparison measures replay differences and uses the same E006c embeddings for each source's original and fitted heads. The interrupted attempt remains on Aalto under `outputs/experiments/E006c/runs/euro-pvi-head-adaptation-20261123-131943/`.

## Results

Completed **60 fits and three original-head anchors** on Aalto. The original ROAD/joint comparison took 14 min 41 s at `23db818`. The LOKI-only extension took 13 min 41 s at `896d08a` and used the exact original plan, verified by SHA-256 and split/track identities. All anchors match the E006b track, frame, label and sensor-mask identities. Re-extraction changed one prediction out of 7,190 for each model. The corresponding track-weighted macro-F1 shifts were +0.00029 pp (ROAD-only), +0.031 pp (joint) and +0.046 pp (LOKI-only).

| Fitting tracks | ROAD F1 | Joint F1 | LOKI F1 | ROAD coverage / error | Joint coverage / error | LOKI coverage / error |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 62.10% | 60.61% | 59.67% | 50.09% / 8.21% | 33.27% / 9.48% | 31.70% / 7.05% |
| 25 | 62.51% ± 0.54 | 61.38% ± 1.01 | 64.90% ± 1.39 | 51.29% / 8.70% | 23.60% / 7.79% | 18.77% / 5.26% |
| 50 | 62.44% ± 0.21 | 61.45% ± 0.50 | 65.44% ± 0.73 | 58.01% / 9.78% | 13.25% / 8.39% | 14.53% / 7.47% |
| **100** | **63.04% ± 0.28** | **61.26% ± 0.27** | **64.25% ± 2.67** | **60.58% / 9.65%** | **30.37% / 7.98%** | **20.87% / 5.54%** |
| 250 | 63.67% ± 0.13 | 61.63% ± 0.10 | 67.44% ± 1.15 | 59.86% / 8.06% | 29.28% / 6.97% | 11.40% / 3.60% |

F1 and coverage use track weighting. Positive budgets show means across five matched draws. F1 uncertainty is sample SD in percentage points. Coverage and error are measured on assessment after choosing a cutoff with at most 5% development/calibration error.

![Euro-PVI assessment F1 versus labeled fitting tracks for all three sources](../../outputs/experiments/E006c/runs/euro-pvi-loki-head-adaptation-20261123-143333/report/three-source/budget-f1.png)

LOKI-only starts lowest and has the highest mean F1 at every positive budget. At 100 tracks, it leads ROAD-only by **1.21 ± 2.53 pp** and wins three of five paired draws. Joint trails ROAD-only by **1.78 ± 0.34 pp**. At 250 tracks, LOKI gains **7.77 pp** over its original head and beats ROAD by **3.77 ± 1.10 pp** in all five draws. At that budget LOKI leads on Stopped (**67.07%**) and Waiting (**42.82%**), while ROAD leads on Moving (**85.04%**) and Crossing (**80.02%**).

![Euro-PVI assessment coverage versus budget at the 5% development error target for all three sources](../../outputs/experiments/E006c/runs/euro-pvi-loki-head-adaptation-20261123-143333/report/three-source/budget-coverage-5pct.png)

All ROAD and joint draws exceed 5% assessment error at **100 and 250 tracks**. LOKI meets it in one of five draws at 100 tracks and in all five at 250, averaging **11.40% coverage and 3.60% error** at 250. Its cutoff accepts **28.65% of Crossing** and **0% of Waiting** ground truth on average at 250, despite its lead in full-coverage Waiting F1. At matched 30% coverage and 250 tracks, retrospective assessment error is **2.87% ROAD / 4.88% LOKI / 7.13% joint**. The same calibration target produces different operating points, and the matched-coverage numbers use the assessment labels for diagnosis.

[F1 SVG](../../outputs/experiments/E006c/runs/euro-pvi-loki-head-adaptation-20261123-143333/report/three-source/budget-f1.svg) · [Coverage SVG](../../outputs/experiments/E006c/runs/euro-pvi-loki-head-adaptation-20261123-143333/report/three-source/budget-coverage-5pct.svg) · [ROAD/joint results](../../outputs/experiments/E006c/runs/euro-pvi-head-adaptation-20261123-133549/summary.json) · [LOKI results](../../outputs/experiments/E006c/runs/euro-pvi-loki-head-adaptation-20261123-143333/summary.json) · [Split and draws](../../outputs/experiments/E006c/runs/euro-pvi-head-adaptation-20261123-133549/subset-plans.json) · [ROAD/joint provenance](../../outputs/experiments/E006c/runs/euro-pvi-head-adaptation-20261123-133549/provenance.json) · [LOKI provenance](../../outputs/experiments/E006c/runs/euro-pvi-loki-head-adaptation-20261123-143333/provenance.json).

### ROAD-only coverage by class and track at 100 fitting tracks

Replay the five ROAD-only head fits on **469 Euro-PVI assessment tracks and 7,190 labeled 5 Hz frames**. Each max-softmax cutoff targets 5% error on the 194 development/calibration tracks. On assessment, it accepts **60.58%** of track-weighted frame mass at **9.65%** error on average. That is **4,339–4,503 raw frames per draw**. Assessment error ranges from 9.25% to 10.61% across draws.

| Behavior | True frames on assessment | Share of accepted predictions | Share of true class accepted | Precision of accepted predictions |
|---|---:|---:|---:|---:|
| Moving | 3,864 | 68.98% | 72.34% | 93.53% |
| Stopped | 1,114 | 4.19% | 26.65% | 86.54% |
| Waiting to cross | 388 | 3.76% | 23.74% | 42.70% |
| Crossing | 1,824 | 23.07% | 67.11% | 89.86% |

Percentages are track-weighted means across draws. The first percentage describes what the model labels the accepted frames as. The second starts from the ground-truth class and counts any accepted prediction. Precision starts from the accepted predictions of that class. Moving and Crossing account for **92.05%** of accepted weight. Waiting has low retention and fewer than half of accepted Waiting predictions are correct.

**Whole tracks.** The cutoff accepts every scored timestep on **194.0 of 469 tracks on average (41.36%, range 180–203)**. Of those, **174.4 tracks on average (37.19% of all tracks, range 163–181)** have every label correct. Another **159.2** tracks are partially accepted and **115.8** have no accepted labels. Counts with decimals are means of integer counts across the five draws.

**Consecutive accepted runs.** Each run contains consecutive scored 5 Hz frames in one track. Rejection, a missing label, or a grid gap ends a run. Predicted class changes can occur within a run. The median run is **9 frames** in every draw, and **94.50% of accepted weight** lies in runs of at least five frames.

| Consecutive frames per run | Mean runs per draw | Share of accepted weight | Error within these runs |
|---|---:|---:|---:|
| 1 | 52.6 | 1.51% | 27.88% |
| 2–4 | 50.8 | 3.99% | 33.71% |
| 5–9 | 115.4 | 33.11% | 8.68% |
| ≥10 | 198.8 | 61.38% | 8.28% |

Long runs account for most of the accepted weight, though errors persist in them. This is descriptive replay on the existing assessment split. Frame adjacency comes from the E006b archives, matched by track identity, labels, and masks. The replay reproduces the saved E006c cutoff, coverage, and error in every draw. [Per-draw statistics](../../outputs/experiments/E006c/runs/euro-pvi-head-adaptation-20261123-133549/report/road-100-coverage-structure.json) · [Replay script](../../outputs/experiments/E006c/runs/euro-pvi-head-adaptation-20261123-133549/report/road-100-coverage-structure.py).

## Top-two logit gap

Replayed all 63 evaluations with their saved logits. Compare max softmax with the difference between the winning and runner-up logits. For each score, choose a cutoff on the same 194 development/calibration tracks at a 5% empirical error target. Score on the same 469 assessment tracks. The ranking uses the original track weights and retains score ties. For the retrospective fixed-coverage checks, use the first cutoff to reach each requested coverage.

| Model at 100 fitting tracks | Coverage / error from calibrated cutoff | Error at 30% coverage | Error at 60% coverage |
|---|---:|---:|---:|
| ROAD-only, max softmax | 60.58% / 9.65% | 3.35% | 9.41% |
| ROAD-only, logit gap | 61.92% / 10.48% | 3.46% | 9.79% |
| Joint, max softmax | 30.37% / 7.98% | 7.84% | 19.48% |
| Joint, logit gap | 28.04% / 7.93% | 8.69% | 19.39% |
| LOKI-only, max softmax | 20.87% / 5.54% | 6.52% | 12.59% |
| LOKI-only, logit gap | 19.57% / 4.81% | 6.40% | 12.65% |

The logit gap gives no consistent improvement across models and operating points. At 100 tracks it worsens joint's error at 30% coverage in all five paired draws. At 250 tracks it lowers joint's error at 60% coverage in all five draws, from 19.28% to 19.03% on average. LOKI-only has nine cases at or below 5% assessment error with max softmax and eleven with the gap. At 250 tracks, all five LOKI draws meet 5% with either score. The gap raises average coverage from **11.40%** to **14.17%**, with error rising from **3.60%** to **3.72%**. The two scores use identical class decisions and yield identical F1. [Script](../../scripts/analyze-e006c-logit-gap.py) · [Results by model, budget and draw](../../outputs/experiments/E006c/runs/euro-pvi-loki-head-adaptation-20261123-143333/report/three-source-logit-gap.json).

## ROAD versus LOKI accepted errors (2026-11-25)

Replay the five matched 100-track fits for each single-source model on the same 469 assessment tracks and 7,190 labeled timesteps. Each draw selects 100 tracks for fitting. Use max softmax and the first cutoff to reach 30% track-weighted frame coverage, keeping ties together. Each labeled frame has weight 1 divided by the total labeled frames in its track before applying the cutoff. Divide the accepted weight of each error pair by the weight of all accepted frames to get its contribution to the accepted error rate.

The raw columns list counts for draws 0–4 in order. The weighted error contributions and LOKI track and group support are means across the five draws.

| True → predicted | ROAD raw counts by draw | ROAD error (pp) | LOKI raw counts by draw | LOKI error (pp) | LOKI − ROAD (pp) | LOKI mean tracks / groups |
|---|---:|---:|---:|---:|---:|---:|
| Moving → Crossing | 17, 77, 10, 15, 23 | 0.83 | 68, 154, 72, 67, 86 | 2.78 | +1.95 | 18.0 / 14.4 |
| Crossing → Moving | 37, 31, 43, 32, 38 | 1.15 | 51, 44, 80, 71, 69 | 2.67 | +1.52 | 12.6 / 10.6 |
| Waiting to cross → Moving | 0, 0, 0, 0, 0 | 0.00 | 25, 6, 0, 4, 16 | 0.37 | +0.37 | 2.0 / 2.0 |
| Stopped → Moving | 17, 14, 20, 20, 14 | 1.24 | 3, 11, 6, 8, 4 | 0.46 | −0.78 | 2.6 / 2.4 |

**Moving and Crossing explain most of the difference.** Overall weighted error is **6.52% LOKI / 3.35% ROAD**, a gap of 3.17 pp. Across the draws, LOKI makes 149–221 raw errors and ROAD makes 67–122. The two Moving/Crossing pairs add 3.47 pp to the gap, partly offset by fewer Stopped → Moving errors. Each Moving/Crossing pair appears in every draw and spans 9–21 LOKI timestamp groups per draw.

**Scores and paired frames.** Among predictions of Crossing, the mean of the per-draw frame medians for correct and wrong predictions is **95.9% / 79.2% for LOKI** and **94.9% / 73.6% for ROAD**. At matched coverage, LOKI accepts **17.9%** of its Moving → Crossing error weight, compared with **5.1%** for ROAD. The corresponding shares for Crossing → Moving are closer at **13.4% / 12.3%**. On the same frames where LOKI accepts a Moving → Crossing error, ROAD is correct on **50.1%** of the weight, wrong and rejects **48.9%**, and wrong and accepts **0.9%**. For Crossing → Moving, the corresponding shares are **60.6% / 36.3% / 3.1%**. ROAD's advantage on these frames involves both classification and rejection.

| Training source | Calibration coverage / error | Assessment coverage / error |
|---|---:|---:|
| ROAD-Waymo | 68.88% / 4.97% | 60.58% / 9.65% |
| LOKI | 21.25% / 4.93% | 20.87% / 5.54% |

The chart uses the cutoff chosen on calibration. On the left, start with all frames whose true state is a given class and ask what share receives any accepted prediction. On the right, start with the accepted predictions of a given class and ask what share has the wrong ground-truth label. Both shares use track weights.

LOKI's cutoff already accepts little labeled weight on calibration. On assessment it accepts **23.68% of true Moving, 0.82% of true Stopped, 5.16% of true Waiting to cross, and 34.60% of true Crossing**. ROAD accepts more of every true class and has higher overall error at its own cutoff. Of the labels ROAD accepts as Waiting to cross, **57.30% by weight are wrong**. LOKI accepts a Stopped prediction in only one of five draws, so the chart shows that draw's error for Stopped.

![Share accepted by true class and share wrong by accepted predicted class](../../outputs/experiments/E006c/coverage-diagnostic-20261125/class-acceptance.svg)

These are error patterns on the existing assessment split. The comparison leaves the causes of the source differences open. [Replay script](../../scripts/analyze-e006c-coverage-failures.py) · [All class pairs and paired results by draw](../../outputs/experiments/E006c/coverage-diagnostic-20261125/paired-draws.json).

### When the LOKI errors appear

Replay the original LOKI checkpoint on its own validation split (1,861 tracks, 60,231 labeled frames) and on the same Euro-PVI assessment tracks before and after fitting the head. Use the first max-softmax cutoff to reach 30% track-weighted coverage in each case. The fitted-head row averages the five 100-track draws.

| Evaluation of LOKI model | Accepted error | Crossing → Moving contribution | Moving → Crossing contribution |
|---|---:|---:|---:|
| LOKI validation, original head | 1.15% | 1.10 pp | 0.00 pp |
| Euro-PVI, original head | 6.73% | 5.53 pp | 0.06 pp |
| Euro-PVI, fitted head | 6.52% | 2.67 pp | 2.78 pp |

**Crossing → Moving** is the main high-confidence confusion on LOKI validation. Across all predictions, it affects 29.88% of true Crossing weight on LOKI, rising to 44.88% on direct Euro-PVI transfer. Fitting the head brings that down to 29.39% on Euro-PVI and roughly halves its contribution to accepted error.

**Moving → Crossing** is more prominent among accepted predictions after fitting. On LOKI validation, none of the 971 raw errors of this type enters the top 30%. Before fitting on Euro-PVI, only one of 328 does. After fitting, 67–154 such errors enter per draw. The accepted share of this error pair's weight rises from 0.53% to 17.91%, while its rate among all true Moving labels rises from 6.45% to 8.01%.

On the same Euro-PVI assessment tracks, fitting improves macro-F1 from 59.67% to 64.25% while accepted error at 30% coverage changes from 6.73% to 6.52%. Much of the gain from reducing missed crossings is offset by more high-confidence false crossing labels. LOKI validation was used for source checkpoint selection, so the source-to-target comparison is descriptive. [Saved-prediction replay](../../outputs/experiments/E006c/coverage-diagnostic-20261125/loki-source-vs-transfer.json).

On full LOKI validation the same model has **2.70% error at 60% matched coverage**. Using the existing E004a recording split, the 930-track calibration half selects a max-softmax cutoff of 0.82456, yielding **84.97% coverage at 5.00% error**. That cutoff gives **84.56% coverage at 7.88% error** on the 931-track assessment half. The split separates cutoff selection and assessment, while both halves previously contributed to source checkpoint selection. [Within-LOKI cutoff replay](../../outputs/experiments/E006c/coverage-diagnostic-20261125/loki-source-calibrated-coverage.json).

**Same frames before and after fitting.** Of the false Crossing predictions accepted by the fitted head at 30% coverage, **89.33% by track weight** were already predicted Crossing by the original head and **10.67%** were originally predicted Moving. The original head accepts only one of those false crossings in each draw's set. On the frames both heads misclassify, the mean of the per-draw median confidence scores rises from **94.26% to 96.90%**. The 30% cutoff is **99.42%** for the original head and **92.35–96.09%** for the fitted heads. Head fitting moves pre-existing false Crossing predictions into the most confident 30% of labels. [Paired frame evidence](../../outputs/experiments/E006c/coverage-diagnostic-20261125/loki-false-crossing-before-after.json).

**Crossing context.** At the same 30% coverage after fitting on 100 tracks, **56.63%** of LOKI's accepted Moving → Crossing error weight comes from tracks with no labeled Crossing anywhere in the record, versus **23.86%** for ROAD. These tracks contribute **1.31 pp** of the **1.95 pp** LOKI–ROAD gap for this error pair. LOKI makes the error on 3–9 such tracks per draw. Near a labeled Crossing (within 1 s in the same continuous labeled run), LOKI makes **38.39%** of its accepted errors of this type. Only **4.38%** of all true Moving weight is near a labeled Crossing. So the boundary region is overrepresented among errors, and most of the excess over ROAD comes from tracks with no recorded Crossing label. [Per-draw context and counts](../../outputs/experiments/E006c/coverage-diagnostic-20261125/false-crossing-context.json).

Nine distinct tracks labeled Moving throughout contribute accepted false crossings across the five LOKI fits. Two recur in every draw, Euro-PVI sequence 0201 pedestrian 1245 and sequence 0059 pedestrian 365. They account for **52.6%** of the error weight pooled across draws for this group of tracks. The draws reuse the same assessment data.

The joint model makes the same error on pedestrian 1245. After the matched 100-track head fits, both joint and LOKI predict Crossing on all 31 scored frames in every draw. ROAD predicts Crossing on none. At matched 30% coverage, Moving → Crossing contributes **2.59 pp** of accepted error for joint, versus **2.78 pp** for LOKI and **0.83 pp** for ROAD. Crossing → Moving contributes **3.67 / 2.67 / 1.15 pp**, respectively. This comparison replays saved predictions. It leaves open whether the joint model relies on the same LiDAR cues as LOKI. [Joint prediction archives](../../outputs/experiments/E006c/runs/euro-pvi-head-adaptation-20261123-133549/confidence-inputs/joint).

[Blinded RGB comparison](../../outputs/experiments/E006c/crossing-visual-review-20261125/index.html) · [Synchronized RGB and LiDAR review](../../outputs/experiments/E006c/crossing-visual-review-20261125/bev/index.html) · [Labels and model results for the four clips](../../outputs/experiments/E006c/crossing-visual-review-20261125/review-key.md).

### LiDAR ablation on A and D (2026-11-26)

Replay the epoch-14 [E005 LOKI checkpoint](../E005-spatial-representations/README.md#source-training-and-validation) with its original head and source normalization on both full tracks from sequence 0201. This is the DINO patch, Tiny-Utonia and BiLSTM model trained without structured observation masking. The second pass removes both LiDAR token levels and zeros the availability flag throughout each track. Compare the 15 shared 5 Hz frames (native indices 86–114).

| Track | Mean Crossing − Moving logit, full → LiDAR masked | Crossing predictions, full → LiDAR masked |
|---|---:|---:|
| A · 1248 | −4.08 → −4.75 | 0/15 → 0/15 |
| D · 1245 | +2.85 → −1.32 | 15/15 → 1/15 |

D's median Crossing softmax score falls from **94.8% to 19.5%**. The natural pass reproduces the archived class decisions on these frames, with maximum absolute logit difference below 0.010 across both full tracks. The LiDAR branch contributes to this false Crossing decision. The intervention changes both the point features and the availability flag, so the role of each remains open. Both pedestrians share the same sweeps on the scored frames and receive different pedestrian-centered crops. [Per-frame logit gaps](../../outputs/experiments/E006c/crossing-visual-review-20261125/lidar-ablation.csv) · [Replay script](../../outputs/experiments/E006c/crossing-visual-review-20261125/lidar-ablation.py).

LiDAR is present on all 15 shared frames. On the frozen LOKI training population, the earlier D-DITR input audit found usable LiDAR on **99.998%** of labeled slots, and **85.8%** of tracks had it throughout. That makes full LiDAR removal an unusual input for a model trained with natural availability. Euro-PVI's camera-limited sweeps can still make the flag true with little coverage around the pedestrian. [LOKI availability audit](../../docs/datasets/loki.md#e002-rgb-and-lidar-availability-2026-11-02) · [Euro-PVI sensor inputs](../../docs/datasets/euro-pvi.md).

On D the median shared sweep contains 11,482 released returns, of which 34 lie within 2 m of its saved center in the horizontal plane. These are raw counts before Tiny-Utonia and include all heights. They illustrate the local sampling density. The ablation cannot establish that point density caused the error.

**LiDAR features versus the flag.** Repeat the same replay and intervene at fusion, keeping the two inputs separately fixed or zeroed. On D, zeroing the LiDAR feature vector while leaving the flag on changes the mean gap from **+2.85 to −1.46** and again flips 14 of 15 frames to Moving. Zeroing only the flag changes the gap to **+2.98**, with Crossing still predicted on all 15. A stays Moving in all four conditions. The full and fully masked inputs exactly reproduce the preceding replay. The two mixed inputs are artificial and show that D's error depends mainly on the LiDAR feature vector as used by the downstream model. The specific cue in the vector remains unknown. [Per-frame gaps](../../outputs/experiments/E006c/crossing-visual-review-20261125/lidar-factorial.csv) · [Replay script](../../outputs/experiments/E006c/crossing-visual-review-20261125/lidar-factorial.py).

The earlier [E003a masking checkpoint](../E003a-structured-observation-masking/README.md#fixed-branch-view-diagnostics) uses D-DITR with measured intensity and a cuboid-based sampling rule. Both inputs are absent in Euro-PVI. Its existing missing-branch results apply to its source validation data.

## LiDAR spatial readout adaptation

Does updating the LiDAR spatial readout improve Euro-PVI transfer over updating the classifier alone? Start from the same epoch-14 LOKI E005 checkpoint. Fit its LiDAR projections, spatial attention and branch normalization together with the classifier. Keep Tiny-Utonia, DINO, the other branches, fusion and the BiLSTM frozen. The gradient still passes through fusion and the BiLSTM to reach the LiDAR readout.

Use the exact E006c fitting tracks and five draws at **25, 50, 100 and 250 tracks**. Retain the source normalization, 194 development/calibration tracks and 469 assessment tracks. Select on development macro-F1 with update 0 eligible. Compare paired assessment F1, coverage and achieved error at the original 5% calibration target, and Moving → Crossing errors at matched 30% coverage. The A/D replay motivated this follow-up, so treat the assessment comparison as exploratory.

The runner trains 238,148 parameters with AdamW at 0.0003, weight decay 0.0001 and gradient clipping at 1.0. Dropout is disabled during fitting. Each update averages up to 64 complete tracks using two-track microbatches and retains the final partial batch. Checks use the original early-check schedule. [Launch command](../../README.md#e006c-euro-pvi-lidar-readout-adaptation).

### LiDAR adaptation results

All **20 fits completed** on Aalto at revision `1005919` in **5 h 14 min**, including 13 min of feature extraction. Each fit ran 300 updates. Development selection chose updates 10–200, with a median of 25 and 17 of 20 checkpoints selected by update 25. The head-only controls had longer update budgets. Fitting tracks and assessment labels match, so the comparison measures these adaptation recipes with equal label access.

| Fitting tracks | ROAD head F1 | LOKI head F1 | LOKI LiDAR + head F1 | Paired gain over LOKI head (pp) |
|---:|---:|---:|---:|---:|
| 25 | 62.51 ± 0.54% | 64.90 ± 1.39% | **65.88 ± 1.16%** | +0.98 ± 1.86 |
| 50 | 62.44 ± 0.21% | 65.44 ± 0.73% | **67.12 ± 2.61%** | +1.69 ± 2.49 |
| 100 | 63.04 ± 0.28% | 64.25 ± 2.67% | **68.52 ± 1.59%** | +4.27 ± 1.52 |
| 250 | 63.67 ± 0.13% | 67.44 ± 1.15% | **72.17 ± 0.88%** | +4.73 ± 1.55 |

F1 is track-weighted macro-F1 on 469 Euro-PVI tracks and 7,190 labeled frames. Values are means ± sample SD across the five matched draws. At 100 and 250 tracks, LiDAR + head beats both head-only controls on F1 in all five draws. At 100, most of the gain over LOKI head-only comes from **Stopped (62.49% → 71.91%)** and **Waiting to cross (40.61% → 47.79%)**. At 250, Waiting rises **42.82% → 55.72%**. Assessment CE for LOKI head-only → LiDAR + head is **0.700 → 0.725**, **0.658 → 0.689**, **0.629 → 0.618** and **0.560 → 0.580** in ascending budget order.

| Fitting tracks | ROAD head coverage / error | LOKI head coverage / error | LOKI LiDAR + head coverage / error | LiDAR + head draws within 5% |
|---:|---:|---:|---:|---:|
| 25 | 51.29% / 8.70% | 18.77% / 5.26% | 29.87% / 5.53% | 1/5 |
| 50 | 58.01% / 9.78% | 14.53% / 7.47% | 31.35% / 5.50% | 1/5 |
| 100 | 60.58% / 9.65% | 20.87% / 5.54% | **27.11% / 3.70%** | **5/5** |
| 250 | 59.86% / 8.06% | 11.40% / 3.60% | **22.35% / 2.85%** | **5/5** |

Each cutoff uses max softmax and the 5% error target on the same 194 development/calibration tracks. Coverage is the share of track-weighted labeled frame mass accepted on assessment. Error is the share of that accepted mass labeled incorrectly. The 100-track LiDAR + head cutoff accepts **36.38% of true Moving**, **1.57% of Stopped**, **2.57% of Waiting**, and **30.00% of Crossing** by weight, so the low error comes with limited class coverage.

| Fitting tracks | ROAD head error at 30% / 60% coverage | LOKI head error at 30% / 60% | LOKI LiDAR + head error at 30% / 60% |
|---:|---:|---:|---:|
| 25 | 5.13% / 11.37% | 10.02% / 15.71% | 5.42% / 13.92% |
| 50 | 4.09% / 10.36% | 9.63% / 15.28% | 5.46% / 12.65% |
| 100 | **3.35% / 9.41%** | 6.52% / 12.59% | 3.64% / 11.06% |
| 250 | **2.87% / 8.10%** | 4.88% / 9.61% | 3.79% / 10.33% |

These fixed-coverage checks rank by max softmax and retain score ties. They are retrospective comparisons on assessment. ROAD has the lowest mean error at both coverage levels at all four budgets. At 100 tracks and 30% coverage, LiDAR adaptation lowers the two main LOKI errors: **Moving → Crossing contributes 2.78 → 1.67 pp** and **Crossing → Moving contributes 2.67 → 1.19 pp** to the accepted error rate. At 250 tracks, Crossing → Moving falls **2.16 → 1.12 pp**, while Moving → Crossing rises slightly **1.79 → 1.92 pp**.

Updating the LiDAR readout helps this LOKI checkpoint adapt to Euro-PVI. ROAD still ranks predictions better at both checked coverage levels. The gains could reflect compensation for sensing, scene or labeling differences. Which source-training change would transfer better remains open.

The [Aalto sweep summary](../../outputs/experiments/E006c/runs/euro-pvi-lidar-readout-u300-20261126-110449/summary.json) contains all draw-level metrics and run settings. Each fit directory has the selected checkpoint, development history, development and assessment predictions, and risk–coverage curves. The [saved fitting draws](../../outputs/experiments/E006c/runs/euro-pvi-head-adaptation-20261123-133549/subset-plans.json) match the sweep's recorded SHA-256.

## ROAD checkpoint selection

Compare the saved ROAD F1-selected checkpoint at epoch 15 (70.36% validation F1, 0.683 CE) with a replay stopped at its historical minimum CE at epoch 11 (70.25% F1, 0.617 CE). Reuse the original seed, training data, normalization and execution profile. Check the first 11 source-validation rows against the historical run. Evaluate the replay at 0 and 100 fitting tracks on Euro-PVI, with the same five draws and development cutoffs. Compare errors at matched 30% and 60% coverage, achieved coverage and error at the 5% development cutoff, and four-state F1. [Aalto command](../../README.md#road-epoch-11-comparison).

The Aalto replay reproduced all 11 source-validation F1 and CE rows exactly. Training took 3 h 47 min and Euro-PVI evaluation took 13 min at revision `10cfb75`. The split and saved draw plan match E006c.

| ROAD checkpoint | Fitting tracks | Euro-PVI macro-F1 | Error at 30% / 60% coverage | Coverage / error at development cutoff |
|---|---:|---:|---:|---:|
| Epoch 15, best F1 | 0 | 62.10% | 4.34% / 10.81% | 50.09% / 8.21% |
| Epoch 11, best CE | 0 | 61.73% | **2.92% / 7.41%** | **52.68% / 5.71%** |
| Epoch 15, best F1 | 100 | 63.04 ± 0.28% | **3.35%** / 9.41% | 60.58% / 9.65% |
| Epoch 11, best CE | 100 | 63.42 ± 1.16% | 3.69% / **7.69%** | **57.53% / 7.01%** |

All scores are on assessment and use track weighting. The 100-track rows show means across the five matched draws, with sample SD for F1. With the original head, epoch 11 lowers error at both checked coverage levels while macro-F1 changes by −0.37 pp. After fitting, it lowers error at 60% coverage by **1.73 ± 0.60 pp** in all five draws. At 30% coverage, its error rises by **0.34 ± 0.42 pp**. Fitting the epoch-11 head raises F1 by 1.69 pp relative to its original head, while both fixed-coverage errors rise slightly.

At the development cutoff, epoch 11 with the original head comes closest to the 5% goal in this comparison, at 52.68% coverage and 5.71% error. This uses zero fitting tracks and 194 development/calibration tracks. After fitting, epoch 11 gives up 3.05 pp of coverage versus epoch 15 and cuts observed error by 2.64 pp. All five draws still exceed 5% assessment error. For ROAD, epoch 11 is the stronger candidate at 60% coverage. The result is exploratory with one source-training seed and prior inspection of Euro-PVI.

[Run summary](../../outputs/experiments/E006c/runs/euro-pvi-road-ce-e11-20261127-144813/summary.json) · [Provenance](../../outputs/experiments/E006c/runs/euro-pvi-road-ce-e11-20261127-144813/provenance.json).

### ROAD minimum-CE checkpoint on the paper folds

Replay the original epoch-11 head's saved logits on the five timestamp-grouped folds used in the paper. All 1,000 tracks and 15,606 labeled timesteps match the epoch-15 ROAD reference by track and label. Use zero fitting tracks and 200 separate validation tracks per fold to select each 5% cutoff. Values are track-weighted.

| Label set | Macro-F1 | Error at 60% coverage | Coverage / observed error at validation cutoff | Folds meeting 5% |
|---|---:|---:|---:|---:|
| Four-state | 63.86% | 6.47% | 54.04% / 5.66% | 2/5 |
| Binary | 87.97% | 0.45% | 93.57% / 5.45% | 1/5 |

The minimum-CE ROAD checkpoint reduces four-state error at 60% coverage from 9.58% at the F1-selected epoch to 6.47%. It also has lower error at 60% coverage than the [E007 adversarial epoch-6 pilot](../E007-cross-dataset-representation-learning/README.md#euro-pvi-without-target-fitting) for both label sets. [Five-fold replay](../../outputs/experiments/E006c/runs/euro-pvi-road-ce-e11-20261127-144813/five-fold-zero-fit/summary.json).

### Cluster-level Learn then Test cutoff diagnostic

Reuse the ROAD epoch-11 original-head logits and paper folds. For each label set and fold, sum accepted track weight $A_g$ and incorrectly accepted weight $E_g$ within each of the 47–48 validation timestamp groups. Test whether the mean of $E_g - 0.05 A_g$ is below zero with a one-sided group $t$-test at 0.05 significance. Test the fixed max-softmax grid from 0.99 down to 0.50 in steps of 0.01 and keep the last cutoff before the first failure to reject. A first-test failure or degenerate variance gives no evidence for that cutoff. Apply the selected cutoff unchanged to the evaluation fold.

| Label set | Empirical cutoff coverage / error | LTT coverage / error | Folds meeting 5%, empirical → LTT |
|---|---:|---:|---:|
| Four-state | 54.04% / 5.66% | 29.11% / 3.64% | 2/5 → 5/5 |
| Binary | 93.57% / 5.45% | 84.92% / 2.76% | 1/5 → 5/5 |

LTT issued labels in every fold. Coverage ranged from 8.06% to 51.52% for four-state and from 78.69% to 91.93% for binary. The model and confidence ranking were identical across cutoff rules. This is a retrospective, zero-fitting diagnostic on the existing benchmark. The $t$-test uses a group-independence assumption and gives approximate inference per label set and fold. [Cutoffs, tests, and held-out results](../../outputs/experiments/E006c/runs/euro-pvi-road-ce-e11-20261127-144813/cluster-ltt-zero-fit.json) · [Learn then Test](https://arxiv.org/abs/2110.01052).

At 0.10 significance, with the same grid and 5% risk target, coverage and error reach **31.01% / 4.09%** for four-state and **87.00% / 3.27%** for binary. All five folds still issue labels and meet the observed 5% target for each label set. Coverage gains about two percentage points over 0.05 significance in this replay. [90% sensitivity results](../../outputs/experiments/E006c/runs/euro-pvi-road-ce-e11-20261127-144813/cluster-ltt-zero-fit-delta10.json).

### Timed binary annotation pilot

Can one annotator finish binary crossing timelines in less human time with similar agreement against the existing Euro-PVI reference? The frozen pilot samples 60 tracks from distinct timestamp groups, 12 per evaluation fold. It excludes known previously reviewed groups. Within each fold, pair tracks by Crossing presence and duration, randomize one per pair to each condition, and shuffle presentation order. The draw uses seed `20261209` before joining model predictions. Four practice tracks use separate groups.

The assisted condition uses the original head of the ROAD minimum-CE checkpoint (epoch 11), with the binary probabilities pooled from its four-state outputs. It uses the binary Learn then Test thresholds above at 0.05 significance, in fold order `0.92, 0.94, 0.91, 0.87, 0.93`. No target fitting takes place. Manual tracks start blank. Assisted tracks start with accepted slots filled and flagged slots blank. The annotator can correct any range. Fully accepted assisted tracks are completed with zero review time and stay out of the viewer.

One annotator labeled the 1,000 Euro-PVI tracks. A different annotator completed both pilot conditions with those reference labels hidden. Both conditions show the same full RGB scene, 3× pedestrian crop, and pedestrian-centered LiDAR view. Playback uses the native 10 Hz frames and labels use the 5 Hz evaluation grid. Timing starts when the viewer is ready and ends at submit. Explicit pauses hide the track. Save active and elapsed time, drafts, and final labels. Use the crossing definition in the native labeling guide. The annotator may replay the full track.

Report mean human seconds per finished track and relative time saved, including automatically accepted tracks as zero seconds. Also report their count and separate error. Report track-weighted binary error, Crossing precision and Crossing recall for each condition against the hidden reference. Each track contributes unit weight over its valid reference timesteps. Results describe one annotator’s time and agreement. Calibration labeling effort for a new dataset is separate.

Run the viewer locally from the repository root.

```bash
study="outputs/experiments/E006c/annotation-pilot-20261209"
uv run --locked --extra cpu python -m pedestrian_behavior.inspection.annotation_pilot serve --study "$study"
```

Open [the viewer](http://127.0.0.1:8766) in one tab. Use the same study directory to resume. Pause before stepping away during a track. The timer continues across an unpaused reload. Keep `manifest.json` private and preserve `annotations.sqlite3` with it. After the last track, run the same command with `report` in place of `serve` to write `results.json` and `practice.json`. Record any recognition of a prior clip or other study deviation separately before interpreting the results.

The [preparation command](../../src/pedestrian_behavior/inspection/annotation_pilot_prepare.py) takes the local Euro-PVI release with `--dataset` and a fresh bundle directory with `--output`. It reuses the saved epoch-11 original-head fold predictions and records their provenance in the private manifest.

#### Timing and reference agreement

Completed 2026-12-09. Joined the 60 study tasks to the manifest by task ID and excluded all four practice runs. Each condition has 30 tracks, 474 scored timesteps and six tracks containing reference crossings. Seconds are active annotation time. One 182.28 s pause on `track-013` was excluded by the timer.

| Condition | Tracks | Active seconds per track | Binary error | Crossing precision | Crossing recall |
|---|---:|---:|---:|---:|---:|
| Manual | 30 | 11.77 | 0.43% | 97.26% | 100.00% |
| Assisted, all | 30 | 7.57 | 12.12% | 61.01% | 69.75% |
| Assisted, skipped | 19 | 0.00 | 0.88% | 83.33% | 100.00% |
| Assisted, opened | 11 | 20.65 | 31.55% | 56.11% | 63.48% |

Assisted annotation took **35.66% less active time** overall (227.16 s versus 353.05 s). It also had **11.69 percentage points more error against the reference**. Skipping 19 of 30 tracks drove the time saving. The opened subset is selected by the cutoff and contains five of the six assisted tracks with a reference crossing. The skipped subset contains one reference crossing track. This estimates time and reference agreement for one annotator on the sampled tracks.

#### Full-fold review workload and projected time

Replay the same fold-specific binary LTT cutoffs on all 1,000 evaluation tracks using the saved original-head ROAD epoch-11 predictions. Skip review only if every timeline slot is accepted, regardless of reference validity. Use the reference solely to score error and describe the selected tracks. The replay reproduces the pilot's initial labels and the full-fold timestep coverage and error.

| Review decision | Tracks | Tracks with a reference crossing |
|---|---:|---:|
| Skipped | 708 | 60 |
| Opened with some labels prefilled | 239 | — |
| Opened with all slots blank | 53 | — |
| Opened, total | 292 | 213 |

By fold, 128, 130, 159, 146 and 145 of 200 tracks skip review. Across the 708 skipped tracks, track-weighted error is **1.35%** (167 disagreements over 9,765 scored slots). Crossing precision and recall on these tracks are **96.39%** and **83.37%**, respectively. [Saved fold predictions](../../outputs/experiments/E006c/paper-min-ce-20261208/euro-pvi/road-full-e11/).

Use the full-fold workload and the pilot times to project human annotation effort. Manual means for tracks with and without a reference crossing are 24.71 s (6 tracks) and 8.53 s (24 tracks). On opened assisted tracks the means are 26.84 s (5 tracks) and 15.50 s (6 tracks). Weight the manual means by the full evaluation mix (273 crossings per 1,000 tracks) and the review means by the opened mix (213 per 292). The resulting rates are 12.95 s per manual track and 6.94 s per assisted track, including zero time for skipped tracks. Count 200 of each batch as manual calibration annotations. Apply the assisted rate to the remaining tracks.

| Tracks | Manual hours | Assisted hours incl. calibration | Hours saved | Time saved |
|---|---:|---:|---:|---:|
| 1,000 | 3.6 | 2.3 | 1.3 | 37.1% |
| 5,000 | 18.0 | 10.0 | 8.0 | 44.5% |
| 10,000 | 36.0 | 19.6 | 16.4 | 45.5% |

Using the unstratified pilot means instead gives 15.6 hours saved at 10,000 tracks. These are projections using the Euro-PVI workload and one annotator's times.

#### What happened on opened tracks

On the 11 opened tracks, the following are **raw counts** of scored timesteps. Correct means agreement with the existing reference.

| Starting label and final action | Slots | Correct after review | Wrong after review |
|---|---:|---:|---:|
| Blank, filled by annotator | 87 | 68 | 19 |
| Prefilled, changed by annotator | 15 | 6 | 9 |
| Prefilled, left in place | 73 | 67 | 6 |

Three whole-track disagreements account for 26 of 37 assisted mismatched timesteps and 82.5% of its track-weighted error mass. In `track-006`, the annotator changed nine prefilled Not crossing labels and filled three blanks as Crossing. In `track-024`, all eight slots began blank and were filled as Not crossing against a Crossing reference. In `track-062`, the annotator kept three prefilled Crossing labels and filled the other three slots as Crossing against a Not crossing reference. Sampled video frames show shared paved space near a tram or bus area in `track-006` and `track-062`, and a small distant target near the far side of the street in `track-024`. These scenes warrant checking the carriageway boundary and target identity before interpreting disagreement as annotation error.

Two other clips illustrate boundary handling. On `track-020`, changing six prefilled Crossing slots delayed the annotated onset from 1.8 s to 3.0 s and matched the reference. On `track-031`, three early prefilled Not crossing slots disagreed with the reference and were left unchanged. A nearer pedestrian is visible crossing outside the target bounding box in those frames. The disagreements include decisions on blank slots and decisions on prefilled labels. [Study results](../../outputs/experiments/E006c/annotation-pilot-20261209/results.json) · [Local clips](../../outputs/experiments/E006c/annotation-pilot-20261209/media/).

## LOKI head selection by development CE

Replay the five four-state LOKI head fits at 100 Euro-PVI tracks. Reuse the cached embeddings, original classifier initialization, and saved draws. The original update schedule and F1-based stopping rule give each pair the same training trajectory, including update 0. Select one checkpoint by development macro-F1 as before and another by minimum development track-averaged CE, keeping the earliest exact CE tie. Check the replay against the archived histories.

Evaluate both checkpoints on the same 469 assessment tracks. Select each max-softmax threshold on the same 194 development tracks at the 5% error target. Also compare error at 30% and 60% assessment coverage to distinguish the threshold's operating point from how well the score ranks mistakes. All results use track-weighted frame coverage.

| Head | Assessment macro-F1 | Assessment CE | Coverage / error at development cutoff | Error at 30% / 60% coverage |
|---|---:|---:|---:|---:|
| Original LOKI, 0 fitting tracks | 59.67% | 0.923 | 31.70% / 7.05% | 6.73% / 16.39% |
| 100 tracks, best development F1 | 64.25% ± 2.67 | 0.630 | 20.87% / 5.54% | 6.52% / 12.59% |
| 100 tracks, lowest development CE | **66.09% ± 1.84** | **0.608** | 24.10% / 5.88% | **5.94%** / 12.94% |

All five validation histories and F1 selections reproduced at `014617f`. CE picked an earlier update in four draws. Averaged across draws, assessment F1 rose **1.84 pp**, mostly from Waiting to cross (+6.19 pp) and Stopped (+2.05 pp). Error at 30% coverage fell in all five draws, by **0.58 pp** on average. At 60% coverage, mean error rose **0.35 pp**. Only one draw per selection rule achieved 5% assessment error at its development cutoff. This is a modest improvement at lower coverage and leaves the selective-labeling gap open.

This diagnostic reuses the inspected assessment split and one source-training seed. [Replay script](../../scripts/replay-e006c-loki-head-ce.py) · [Draw metrics](../../outputs/experiments/E006c/runs/euro-pvi-loki-head-ce-20261129-154002/summary.json) · [Provenance](../../outputs/experiments/E006c/runs/euro-pvi-loki-head-ce-20261129-154002/provenance.json).

## Binary crossing replay

For this secondary task, collapse ground truth to Crossing versus all other states. The **pooled four-class head** still outputs four classes. For binary evaluation, use its Crossing probability and sum its other three probabilities for Not crossing. Choose the larger probability as the label and confidence. The 0-track rows use each original four-class source head. The 100-track rows use heads adapted on **four-class** Euro-PVI labels in the five saved draws. Use the same 194 Euro-PVI development tracks to select the maximum-coverage cutoff with at most 5% development error, and assess it on the same 469 tracks.

| Pooled four-class head | Euro-PVI fitting tracks | Binary macro-F1 | Crossing F1 | Coverage / observed error | True Crossing correctly accepted |
|---|---:|---:|---:|---:|---:|
| ROAD epoch 15 | 0 | 86.73% | 79.16% | 96.16% / 7.39% | 78.64% |
| ROAD epoch 15 | 100 | 87.06% | 79.39% | 95.79% / 6.80% | 73.42% |
| ROAD epoch 11 | 0 | 86.83% | 78.66% | **91.05% / 4.52%** | 61.28% |
| ROAD epoch 11 | 100 | 87.62% | 80.10% | **92.60% / 5.12%** | 66.93% |
| E007a best CE | 0 | 81.23% | 70.32% | 89.05% / 8.22% | 58.38% |
| E007a best CE | 100 | 81.43% | 70.76% | 88.95% / 8.13% | 60.20% |

All metrics use track weighting. The last column divides the weight of correctly accepted Crossing labels by the total weight of true Crossing. Crossing accounts for 1,824 of 7,190 frames and 20.39% of the track-weighted frame mass. For ROAD epoch 11, accepted Crossing precision is **91.53%** with the original head and **88.74%** after fitting. Three of the five fitted draws meet 5% assessment error. The original head uses zero fitting tracks and still uses development labels to set the cutoff. This is an exploratory readout of the existing assessment split. [Per-draw results](../../outputs/experiments/E006c/binary-crossing-20261128/summary.json).

For ROAD epoch 15 with 100 fitting tracks, the binary cutoff accepts **97.15%** of true Not crossing and **90.47%** of true Crossing, with accepted precision of **95.53%** and **83.38%**, respectively. These are track-weighted means across five draws. [Class-level replay](../../outputs/experiments/E006c/runs/euro-pvi-head-adaptation-20261123-133549/report/road-100-per-class-paper.json).

### Two-output binary head

Train a fresh `Linear(128, 2)` on Crossing versus Not crossing with the ROAD epoch-11 representation frozen. Extract the 128-D vector after the final LayerNorm for every saved track on the 4,380-track training and 1,110-track validation splits. Evaluate the source-trained head on Euro-PVI and adapt copies on binary labels for the same five 100-track draws. Use the same development and assessment splits and track weights as in the pooled four-class comparison. Report how much true Crossing is correctly accepted and the error among accepted Crossing labels alongside overall coverage and error. [Aalto command](../../README.md#e006c-two-output-binary-head).

Both the ROAD fit and the five Euro-PVI fits completed on 2026-11-29 at revision `f7782e7`. The ROAD head used seed 0, track-averaged CE, AdamW with learning rate 0.0003 and weight decay 0.0001, a 30-epoch cap, and patience of five on validation macro-F1, with CE breaking ties. It selected epoch 6 at **85.00% binary macro-F1** on ROAD validation, versus **84.14%** for the pooled four-class head. The Euro-PVI fits reused the E006c update schedule and kept update 0 eligible. All five selected update 1. The six CPU fits and evaluations took 14 s after source embedding extraction. The saved predictions match the pooled comparison's assessment tracks and projected ground truth.

| Head | Euro-PVI fitting tracks | Binary macro-F1 | Coverage / observed error at development cutoff | True Crossing correctly accepted | Error in accepted Crossing labels |
|---|---:|---:|---:|---:|---:|
| Pooled four-class | 0 | 86.83% | 91.05% / **4.52%** | 61.28% | 8.47% |
| Two-output binary | 0 | 87.98% | 96.10% / 6.32% | **78.95%** | 17.60% |
| Pooled four-class | 100 | 87.62% | 92.60% / **5.12%** | 66.93% | 11.26% |
| Two-output binary | 100 | 87.95% | 96.11% / 6.32% | **78.61%** | 17.52% |

The development cutoff targets 5% overall error. Neither the source-trained binary head nor any of its five adapted copies reaches 5% on assessment. At a retrospective cutoff chosen on assessment to meet the 5% overall error limit, the two source-trained heads have similar coverage (**92.28% pooled / 92.86% binary**), but the two-output head correctly accepts **75.52%** of true Crossing weight versus **62.44%** for the pooled head. It also has higher overall error at matched 60% coverage (**1.30% versus 0.65%**). The two-output head trades Crossing precision for more correct Crossing labels. Retain the pooled four-class head as the reference at the development-selected cutoff. The retrospective results describe the trade-off on this split. [Run summary](../../outputs/experiments/E006c/runs/euro-pvi-binary-head-20261129-151013/summary.json) · [Provenance](../../outputs/experiments/E006c/runs/euro-pvi-binary-head-20261129-151013/provenance.json).

## Euro-PVI split sensitivity

Repeat the 0-versus-100 comparison across five fixed folds of all 1,000 tracks and 15,606 labeled 5 Hz timesteps. Keep the 239 timestamp groups from the [release audit](../E006b-euro-pvi-direct-transfer/README.md#dataset-readiness) intact. Assign larger groups first to the lightest fold by track count, using seed `20261205` to break equal group-size ties. Each fold has 200 tracks, 47–48 groups and 2,939–3,281 labeled timesteps, with all four classes represented. Evaluate each fold once, use the next fold in cyclic order for head selection and confidence calibration, and draw 100 complete tracks from the other three folds with the E006c group-round-robin sampler, using the evaluation fold index as draw seed. Share the draw across the three models within a rotation.

Use the full multimodal ROAD epoch-15, LOKI epoch-14 and joint epoch-30 source F1 checkpoints. Reuse their frozen features and source normalization. At 0 fitting tracks, keep the original head and use labeled validation tracks to set the cutoff. At 100, fit a four-state linear head initialized from the original, using the E006c update schedule and development macro-F1 selection with update 0 eligible. The binary readout sums the three Not crossing probabilities and uses the same fitted four-state head.

Report track-weighted macro-F1, retrospective error at 60% coverage, and coverage and observed error at the validation cutoff targeting 5% error. Choose separate max-probability cutoffs for the four-state and binary tasks. Pool out-of-fold predictions for macro-F1 and the 60% ranking, and pool the decisions made with the individual fold cutoffs for calibrated coverage. Fold summaries give the mean and sample SD. Replay the adapted Tsiakas rule and match its coverage on each evaluation fold by ranking the original ROAD head's binary predictions. Report Crossing precision among accepted Crossing predictions and correctly accepted Crossing as a fraction of all true Crossing weight. This comparison checks sensitivity within the inspected Euro-PVI release alongside the fixed-split budget study.

### Four-state and binary results

All 15 CPU head fits completed on the verified E006c feature caches. Each cell gives the pooled out-of-fold **%** followed by the fold mean ± sample SD in parentheses. The last two columns use a separate validation cutoff for every fold.

| Four-state source | Fitting tracks | Macro-F1 | Error at 60% coverage | Coverage at 5% target | Observed error |
|---|---:|---:|---:|---:|---:|
| ROAD | 0 | 63.37 (62.66 ± 4.19) | 9.54 (9.58 ± 1.66) | 38.36 (38.36 ± 12.09) | 5.50 (5.11 ± 2.87) |
| ROAD | 100 | 65.13 (64.90 ± 2.43) | 9.09 (8.77 ± 2.41) | 35.68 (35.68 ± 18.00) | 5.14 (4.59 ± 3.04) |
| LOKI | 0 | 55.80 (54.35 ± 4.10) | 16.20 (16.23 ± 4.33) | 22.96 (22.96 ± 12.78) | 6.83 (5.68 ± 3.14) |
| LOKI | 100 | 63.60 (62.79 ± 5.03) | 13.56 (13.46 ± 3.70) | 15.83 (15.83 ± 4.09) | 5.14 (5.17 ± 3.31) |
| Joint | 0 | 60.69 (59.92 ± 3.34) | 17.81 (17.91 ± 1.42) | 18.19 (18.19 ± 11.30) | 7.55 (6.68 ± 4.84) |
| Joint | 100 | 61.99 (61.42 ± 4.38) | 18.22 (16.75 ± 4.27) | 15.83 (15.83 ± 19.73) | 7.23 (8.82 ± 7.42) |

One Joint 100-track fold accepted zero four-state predictions. Its coverage is zero and its error is undefined, so the fold error summary uses the other four folds.

| Binary source | Fitting tracks | Macro-F1 | Error at 60% coverage | Coverage at 5% target | Observed error |
|---|---:|---:|---:|---:|---:|
| ROAD | 0 | 87.60 (87.53 ± 2.79) | 0.51 (0.54 ± 0.27) | 90.63 (90.63 ± 5.37) | 5.53 (5.48 ± 2.46) |
| ROAD | 100 | 87.29 (87.40 ± 2.76) | 1.13 (0.66 ± 0.43) | 90.28 (90.28 ± 5.15) | 5.23 (5.19 ± 2.63) |
| LOKI | 0 | 77.03 (75.84 ± 5.76) | 3.45 (3.20 ± 1.28) | 68.99 (68.99 ± 10.38) | 5.15 (5.00 ± 1.93) |
| LOKI | 100 | 83.42 (83.42 ± 4.93) | 2.12 (2.34 ± 1.94) | 75.67 (75.67 ± 11.87) | 4.49 (4.35 ± 2.40) |
| Joint | 0 | 78.16 (77.93 ± 2.61) | 3.97 (4.33 ± 2.66) | 69.11 (69.11 ± 9.62) | 7.07 (6.90 ± 3.44) |
| Joint | 100 | 79.35 (79.30 ± 4.10) | 7.83 (4.69 ± 3.41) | 65.01 (65.01 ± 13.91) | 5.59 (5.47 ± 3.08) |

ROAD has the highest pooled F1 and lowest pooled error at 60% coverage for both tasks at both budgets. LOKI gains the most F1 from fitting and improves in all five four-state folds. Its pooled four-state F1 at 100 tracks trails ROAD here and leads ROAD on the fixed split. For ROAD at 100 tracks, four-state coverage at the validation cutoff ranges from **13.18% to 59.42%** across folds and pools to **35.68% at 5.14% error**. The fixed split reached **60.58% at 9.65% error**, while error at matched 60% coverage stayed close (**9.09% pooled versus 9.41% fixed-split mean**).

![Four-state ROAD at 100 fitting tracks. The validation cutoff yields 13–59% coverage across folds. At fixed 60% coverage, pooled error is 9.09% versus 9.41% on the original split.](../../outputs/experiments/E006c/split-sensitivity-20261205/figures/four-state-coverage.png)

The original-split markers average five fitting draws on one assessment split. The pooled markers combine one paired draw per evaluation fold. [Four-state SVG](../../outputs/experiments/E006c/split-sensitivity-20261205/figures/four-state-coverage.svg).

The original ROAD head reaches **90.63% binary coverage at 5.53% error**, with little change from fitting. LOKI at 100 reaches **75.67% at 4.49%**, with three of five folds at or below 5% observed error. The variation reflects changes to evaluation groups, the cutoff calibration groups and the 100-track draw together. These results reuse one source checkpoint per training setup and the previously inspected Euro-PVI release.

[Fold assignments and fitting draws](../../outputs/experiments/E006c/split-sensitivity-20261205/fold-plan.json) · [Pooled and per-fold metrics](../../outputs/experiments/E006c/split-sensitivity-20261205/summary.json) · [Evaluation script](../../scripts/run-e006c-split-sensitivity.py).

### Crossing rule at matched coverage

The replay uses the same road classes from the Mask2Former masks, a positive displacement between consecutive native ground-plane positions, and more than five road points within 0.5 m of the supplied 3D pedestrian position. It reproduces the [fixed-split comparison](../../paper/notes/review-and-revisions.md) before applying the same rule to the five folds. The ROAD threshold is the first score cutoff reaching the rule's coverage on each evaluation fold, keeping score ties together.

Each cell gives pooled out-of-fold **%** followed by the five-fold mean ± sample SD in parentheses.

| Method | Coverage | Accepted error | Crossing precision | True Crossing correctly accepted |
|---|---:|---:|---:|---:|
| Adapted Tsiakas rule | 90.75 (90.75 ± 0.40) | 19.58 (19.57 ± 3.45) | 88.96 (89.47 ± 7.01) | 11.62 (11.59 ± 1.82) |
| ROAD epoch 15, original head | 90.76 (90.76 ± 0.40) | 5.40 (5.40 ± 2.54) | 84.21 (84.98 ± 6.43) | 74.61 (74.12 ± 3.53) |

ROAD has lower accepted error and correctly accepts more true crossings at matched coverage in all five folds. The rule has higher pooled Crossing precision and issues far fewer correct Crossing labels. This is a retrospective coverage match. [Replay script](../../scripts/replay-e006c-crossing-rule.py) · [Per-fold rule results](../../outputs/experiments/E006c/split-sensitivity-inputs-20261205/tsiakas-five-folds.json).

![Binary coverage and observed error before and after head fitting for ROAD, LOKI and Joint, plus ROAD versus the adapted Tsiakas rule at roughly 91% coverage.](../../outputs/experiments/E006c/split-sensitivity-20261205/figures/binary-coverage.png)

[Binary SVG](../../outputs/experiments/E006c/split-sensitivity-20261205/figures/binary-coverage.svg) · [Plot script](../../scripts/plot-e006c-split-sensitivity.py).

### Five-fold fitting-budget curves

Extend the five-fold comparison to **0, 25, 50, 100 and 250 fitting tracks**. Extend each saved 100-track draw with the original timestamp-group round-robin order and take nested prefixes. All models use the same fitting tracks within a fold and budget. Keep the 200-track validation folds, frozen features, original-head initialization and four-state validation macro-F1 selection. The original 0- and 100-track predictions are reused. The extension adds 45 CPU fits at 25, 50 and 250 tracks.

For Figure 2, rank predictions within each evaluation fold separately for four-state and pooled binary labeling. Accept the most confident predictions until track-weighted coverage reaches 60%, keeping tied scores together. Divide the sum of incorrect accepted weights by the sum of accepted weights across folds. The figure's bars show the minimum and maximum fold errors. The earlier 0-versus-100 table ranks the pooled predictions for its 60% column. Table 6 continues to use the original validation-selected cutoffs and only the 0- and 100-track budgets.

All 45 new fits completed. The table gives pooled error (%) at 60% coverage.

| Label set | Training source | 0 tracks | 25 tracks | 50 tracks | 100 tracks | 250 tracks |
|---|---|---:|---:|---:|---:|---:|
| Four-state | ROAD | 9.58 | 10.19 | 9.34 | 8.77 | 7.26 |
| Four-state | LOKI | 16.23 | 16.75 | 15.90 | 13.46 | 11.86 |
| Four-state | Joint | 17.91 | 19.68 | 17.09 | 16.75 | 14.44 |
| Binary | ROAD | 0.54 | 0.95 | 0.79 | 0.66 | 0.82 |
| Binary | LOKI | 3.20 | 3.50 | 3.08 | 2.34 | 1.33 |
| Binary | Joint | 4.33 | 5.90 | 4.64 | 4.69 | 3.94 |

ROAD has the lowest pooled error at every budget for both label sets. Fitting on 250 tracks reduces four-state error for all three models. LOKI's binary error falls from 3.20% to 1.33%. The original ROAD head has the lowest binary error of any arm, at 0.54%.

![Figure 2. Pooled error at 60% coverage for four-state and binary crossing labels, across 0, 25, 50, 100 and 250 fitting tracks. Bars show the range of fold errors.](../../outputs/experiments/E006c/split-budget-20261205/figure-2.png)

[Figure PDF](../../outputs/experiments/E006c/split-budget-20261205/figure-2.pdf) · [Figure SVG](../../outputs/experiments/E006c/split-budget-20261205/figure-2.svg) · [Fold metrics and accepted weights](../../outputs/experiments/E006c/split-budget-20261205/report.json) · [Fit runner](../../scripts/run-e006c-fold-budgets.py) · [Report replay](../../scripts/report-e006c-fold-budgets.py).

#### ROAD at 100 tracks with the Table 6 cutoffs

Pool the same accepted predictions across the five evaluation folds. Coverage divides accepted true-class weight by total true-class weight. Precision divides correct accepted class predictions by accepted predictions of that class. Correctly accepted uses all true-class weight as the denominator.

| Label set | Class | True frames | Coverage (%) | Accepted precision (%) | True class correctly accepted (%) |
|---|---|---:|---:|---:|---:|
| Four-state | Moving | 8,385 | 43.66 | 97.36 | 41.91 |
| Four-state | Stopped | 2,077 | 7.51 | 82.96 | 5.82 |
| Four-state | Waiting to cross | 821 | 6.01 | 74.95 | 2.59 |
| Four-state | Crossing | 4,323 | 41.73 | 90.10 | 39.93 |
| Binary | Not crossing | 11,283 | 93.74 | 96.84 | 90.67 |
| Binary | Crossing | 4,323 | 77.73 | 85.77 | 67.01 |

Moving accounts for 69.57% of accepted four-state weight. Waiting to cross accounts for 0.50%, and 2.59% of its true weight is correctly accepted. The pooled binary readout correctly accepts 67.01% of true Crossing weight.

### Five-fold ROAD–LOKI ensemble replay

Completed on the same five Euro-PVI folds. This extends the [direct-transfer ensemble diagnostic](../E006b-euro-pvi-direct-transfer/README.md#road-and-loki-probability-ensemble) to all five fitting budgets.

We average the ROAD-Waymo and LOKI four-state softmax vectors equally at each timestep, using the original heads at zero fitting tracks and the selected heads at each positive budget. Both heads use the same fitting tracks within each fold and budget. Binary prediction sums the three non-crossing probabilities. The replay aligns saved logits by track locator and timestep order, checks that the targets and masks match, and requires no additional head fitting or encoder inference.

At 60% track-weighted coverage, we rank predictions within each evaluation fold and keep tied scores together. For the 5% error target, we choose a separate cutoff for each model, fold, budget, and label set on the same 200 validation tracks and apply it unchanged on the corresponding evaluation fold. Both comparisons combine held-out weights over all 1,000 tracks. The replay reproduces the existing fixed-coverage results and the 0- and 100-track validation cutoff results.

| Label set | Fitting tracks | Error at 60% coverage, ROAD → ensemble (%) | Validation cutoff, ROAD coverage / error (%) | Validation cutoff, ensemble coverage / error (%) |
|---|---:|---:|---:|---:|
| Four-state | 0 | 9.58 → 9.57 | 38.36 / 5.50 | 44.80 / 6.07 |
| Four-state | 25 | 10.19 → 8.71 | 33.38 / 6.05 | 41.83 / 6.31 |
| Four-state | 50 | 9.34 → 8.55 | 33.98 / 5.77 | 48.55 / 7.60 |
| Four-state | 100 | 8.77 → 7.34 | 35.68 / 5.14 | 45.84 / 4.93 |
| Four-state | 250 | 7.26 → 7.05 | 45.96 / 5.02 | 56.34 / 7.03 |
| Binary | 0 | 0.54 → 0.55 | 90.63 / 5.53 | 88.96 / 5.05 |
| Binary | 25 | 0.95 → 0.60 | 91.23 / 5.70 | 90.33 / 5.28 |
| Binary | 50 | 0.79 → 0.53 | 90.26 / 5.48 | 92.20 / 5.70 |
| Binary | 100 | 0.66 → 0.48 | 90.28 / 5.23 | 91.03 / 5.29 |
| Binary | 250 | 0.82 → 0.52 | 92.17 / 5.18 | 92.21 / 4.86 |

The ensemble is essentially tied with ROAD at zero fitting tracks at matched coverage. It lowers error at all positive fitting budgets for both label sets. At 100 fitting tracks, the validation cutoff raises four-state coverage by **10.16 percentage points** to **45.84%** and lowers observed error to **4.93%**, with three of five folds at or below 5% for both models. At 250 tracks, the ensemble reaches **56.34%** four-state coverage at **7.03%** error. Binary coverage stays near 90% for both arms. LOKI and the jointly trained model have higher error at 60% coverage at every budget in both label sets.

![Error at 60% track-weighted coverage by fitting budget for the two single-source models, joint model, and probability ensemble. Bars show the range of fold errors.](../../outputs/experiments/E006c/five-fold-ensemble-20261207/figures/error-at-60.png)

[All arms and fold-level results](../../outputs/experiments/E006c/five-fold-ensemble-20261207/report.json) · [Figure SVG](../../outputs/experiments/E006c/five-fold-ensemble-20261207/figures/error-at-60.svg) · [Figure PDF](../../outputs/experiments/E006c/five-fold-ensemble-20261207/figures/error-at-60.pdf) · [Replay script](../../scripts/report-e006c-ensemble.py).

### Minimum-CE paper replay

Select source checkpoints by minimum track-weighted four-state validation CE. For joint training, average ROAD and LOKI validation CE equally. The selected epochs are ROAD 11, LOKI 8, plain joint 6, and adversarial joint 6. The [E005 modality refresh](../E005-spatial-representations/README.md#minimum-ce-paper-modality-comparison) and [E007 adversarial comparison](../E007-cross-dataset-representation-learning/README.md#minimum-ce-paper-comparison) share this pass.

Score all original heads and the equally weighted ROAD–LOKI ensemble at zero fitting tracks first. Refit ROAD, LOKI and plain joint linear heads at 25, 50, 100 and 250 tracks using the exact saved nested fold subsets. Select each fitted head by minimum track-weighted four-state CE on the fold's 200 validation tracks, including the original head at update zero. Earliest checkpoints break exact CE ties at both stages. Retain the 10,000-update cap, existing validation checks, and 1,500-update patience. For the fitted ensemble, average the two separately fitted heads' four-state probabilities. The binary readout pools the non-crossing probabilities after averaging.

Report track-weighted macro-F1, error at 60% coverage with fold-local ranking, and held-out coverage and observed error under the validation cutoff targeting 5%. Reuse the saved Tsiakas decisions' weighted counts and match the rule's coverage separately on each evaluation fold with the new ROAD original head. The existing best-F1 tables and figures remain as the comparison. E001d retains its original protocol.

Completed on Aalto on 9 December 2026 at revision `32ebab2`. All 45 zero-fitting cells and 75 CPU fits completed, including 15 modality supplement fits. ROAD, plain joint, and ROAD RGB reused their embeddings. The adversarial arm reused the epoch-6 pilot logits after exact checkpoint-state and normalization checks. The LOKI and ROAD LiDAR checkpoints shared one encoder pass. [Queue log](../../outputs/experiments/E006c/paper-min-ce-20261208/queue.log) · [Checkpoint paths and extraction manifest](../../outputs/experiments/E006c/paper-min-ce-20261208/extraction/manifest.json) · [Completion status](../../outputs/experiments/E006c/paper-min-ce-20261208/euro-pvi/status.json).

#### Fitting budgets and coverage

The table shows pooled error (%) at 60% track-weighted coverage. Each evaluation fold is ranked separately and tied scores stay together. The figure shows the range of fold errors.

| Labels | Source | 0 tracks | 25 tracks | 50 tracks | 100 tracks | 250 tracks |
|---|---|---:|---:|---:|---:|---:|
| Four-state | ROAD | **6.47** | **7.09** | **7.01** | **6.95** | 5.92 |
| Four-state | LOKI | 17.97 | 17.14 | 15.07 | 11.53 | 8.41 |
| Four-state | Plain joint | 9.37 | 9.01 | 8.77 | 8.18 | 7.52 |
| Four-state | ROAD–LOKI ensemble | 10.13 | 8.89 | 8.20 | 7.13 | **5.49** |
| Binary | ROAD | **0.45** | **0.54** | **0.65** | 0.52 | 0.57 |
| Binary | LOKI | 4.38 | 3.73 | 2.63 | 1.79 | 1.15 |
| Binary | Plain joint | 0.80 | 0.95 | 0.85 | 0.59 | 0.72 |
| Binary | ROAD–LOKI ensemble | 0.89 | 1.06 | 0.73 | **0.44** | **0.32** |

![Replacement Figure 2. Error at 60% track-weighted coverage by fitting budget for the minimum-CE checkpoints. Bars show the range of fold errors.](../../outputs/experiments/E006c/paper-min-ce-20261208/euro-pvi/figure-2.png)

The 0- and 100-track rows below show pooled macro-F1 and held-out coverage and observed error (%) using the five validation cutoffs targeting 5%. Each cutoff still uses 200 labeled validation tracks, including at zero fitting tracks.

| Model | Fitting tracks | Four-state F1 | Four-state coverage / error | Binary F1 | Binary coverage / error |
|---|---:|---:|---:|---:|---:|
| ROAD | 0 | 63.86 | 54.04 / 5.66 | 87.97 | 93.57 / 5.45 |
| LOKI | 0 | 51.39 | 21.52 / 11.41 | 80.61 | 67.12 / 5.70 |
| Plain joint | 0 | 66.07 | 43.48 / 5.91 | 83.24 | 84.02 / 5.03 |
| ROAD–LOKI ensemble | 0 | 59.69 | 45.89 / 6.03 | 85.97 | 90.81 / 5.35 |
| ROAD | 100 | 65.03 | 51.64 / 5.26 | 88.46 | 93.35 / 4.92 |
| LOKI | 100 | 62.95 | 29.03 / 6.17 | 86.48 | 87.46 / 5.41 |
| Plain joint | 100 | 67.83 | 46.09 / 4.76 | 85.28 | 85.21 / 4.45 |
| ROAD–LOKI ensemble | 100 | 66.84 | 56.27 / 6.21 | 89.80 | 95.61 / 5.02 |

ROAD has the lowest four-state error at 60% coverage through 100 tracks. The ensemble leads at 250 tracks for four-state and at 100 and 250 for binary. The earlier best-F1 ensemble improved matched-coverage error over ROAD at every positive budget. Under CE selection, the four-state ensemble first beats ROAD at 250 tracks, where its validation cutoff accepts **63.08% at 6.79% error**. ROAD's cutoff at that budget accepts **55.14% at 4.94% error**, with two of five folds at or below 5%. At 100 tracks, plain joint meets 5% pooled four-state error at **46.09% coverage**, and ROAD meets 5% pooled binary error at **93.35% coverage**. Both meet those targets in three of five folds.

At matched 60% four-state coverage, the ROAD head fitted on 250 tracks improves over its original head in four of five folds. The ensemble's pooled four-state gain over ROAD at 250 tracks comes from two folds. Its binary gain over ROAD appears in four of five folds at both 100 and 250 tracks.

Compared with best-F1 selection, four-state error at 60% coverage at 100 tracks falls from **8.77% to 6.95%** for ROAD, **13.46% to 11.53%** for LOKI, and **16.75% to 8.18%** for plain joint. LOKI's zero-fit error rises from **16.23% to 17.97%**. These comparisons change source and fitted-head selection together at positive budgets, using the same evaluation folds and fitting subsets.

[Replacement Figure 2 PDF](../../outputs/experiments/E006c/paper-min-ce-20261208/euro-pvi/figure-2.pdf) · [SVG](../../outputs/experiments/E006c/paper-min-ce-20261208/euro-pvi/figure-2.svg) · [All budgets and metrics CSV](../../outputs/experiments/E006c/paper-min-ce-20261208/euro-pvi/table-main.csv) · [Full fold metrics](../../outputs/experiments/E006c/paper-min-ce-20261208/euro-pvi/summary.json).

#### ROAD at 100 tracks with the minimum-CE cutoffs

Class coverage uses all true-class weight as the denominator. Precision uses accepted predictions of the class. Correctly accepted uses all true-class weight.

| Labels | Class | True frames | Coverage (%) | Accepted precision (%) | True class correctly accepted (%) |
|---|---|---:|---:|---:|---:|
| Four-state | Moving | 8,385 | 62.70 | 95.83 | 61.45 |
| Four-state | Stopped | 2,077 | 14.41 | 89.77 | 8.78 |
| Four-state | Waiting to cross | 821 | 6.50 | 22.95 | 1.78 |
| Four-state | Crossing | 4,323 | 59.70 | 94.43 | 55.66 |
| Binary | Not crossing | 11,283 | 95.91 | 95.78 | 94.20 |
| Binary | Crossing | 4,323 | 84.10 | 91.79 | 69.06 |

Waiting to cross remains scarce among correct accepted labels. It accounts for 0.77% of accepted four-state prediction weight, and only 1.78% of all true Waiting to cross weight is correctly accepted. [Per-class CSV](../../outputs/experiments/E006c/paper-min-ce-20261208/euro-pvi/road-e11-100-per-class.csv).

#### Crossing rule at matched coverage with ROAD epoch 11

Reuse the rule's saved decisions. Rank the original ROAD epoch-11 head separately on each evaluation fold to reach the rule's coverage, with score ties kept together. The table pools track weights across all five folds.

| Method | Coverage (%) | Accepted error (%) | Crossing precision (%) | True Crossing correctly accepted (%) |
|---|---:|---:|---:|---:|
| Adapted Tsiakas rule | 90.75 | 19.58 | 88.96 | 11.62 |
| Original ROAD epoch-11 head | 90.77 | 4.60 | 93.16 | 61.31 |

ROAD has lower accepted error and correctly accepts more true crossings in every fold. It now also leads pooled Crossing precision. Compared with the best-F1 ROAD epoch-15 head, accepted error falls from **5.40% to 4.60%** and Crossing precision rises from **84.21% to 93.16%**, while the fraction of true Crossing correctly accepted falls from **74.61% to 61.31%**. [Matched-coverage table](../../outputs/experiments/E006c/paper-min-ce-20261208/euro-pvi/table-tsiakas-matched-coverage.csv) · [Fold weights and thresholds](../../outputs/experiments/E006c/paper-min-ce-20261208/euro-pvi/tsiakas-matched-coverage.json).

### Calibration-size diagnostic

Keep the five evaluation folds fixed and use the saved four-state predictions from the original ROAD epoch-15 head. For each fold, generate 30 seeded permutations of the timestamp groups in the other four folds. For each budget, take the whole-group prefix closest to the requested track count, taking the shorter prefix on a tie. Use the same permutation for the three budgets within each draw. Fit the existing max-softmax cutoff for maximum track-weighted coverage at ≤5% calibration error and apply it unchanged to the evaluation fold.

Coverage and observed error show median [min–max] in percent across 30 draws. The last column counts draws with at least one accepted prediction and observed error ≤5%.

| Evaluation fold | Calibration target | Actual tracks | Coverage (%) | Observed error (%) | Draws ≤5% |
|---:|---:|---:|---:|---:|---:|
| 0 | 100 | 91–108 | 41.2 [13.3–68.8] | 8.1 [4.3–13.6] | 2/30 |
| 0 | 200 | 193–204 | 43.9 [26.4–58.4] | 8.7 [4.6–11.0] | 1/30 |
| 0 | 400 | 392–406 | 41.6 [32.4–48.1] | 8.2 [7.0–9.2] | 0/30 |
| 1 | 100 | 96–110 | 37.5 [2.8–71.8] | 1.9 [0.8–9.8] | 27/30 |
| 1 | 200 | 193–210 | 37.2 [15.3–51.7] | 1.8 [1.2–4.4] | 30/30 |
| 1 | 400 | 392–407 | 34.0 [26.0–47.3] | 1.3 [1.2–3.1] | 30/30 |
| 2 | 100 | 90–104 | 32.6 [1.7–64.4] | 1.7 [0.0–11.6] | 22/30 |
| 2 | 200 | 186–211 | 32.1 [2.0–50.0] | 1.6 [0.0–5.9] | 28/30 |
| 2 | 400 | 386–411 | 33.3 [29.9–45.4] | 2.1 [1.0–4.3] | 30/30 |
| 3 | 100 | 94–108 | 38.3 [3.4–63.7] | 5.8 [0.0–11.1] | 13/30 |
| 3 | 200 | 193–208 | 36.3 [12.7–54.6] | 5.2 [1.9–8.5] | 14/30 |
| 3 | 400 | 389–408 | 36.5 [27.9–50.4] | 5.2 [3.9–7.9] | 12/30 |
| 4 | 100 | 95–113 | 40.5 [2.4–60.5] | 7.6 [0.0–10.0] | 5/30 |
| 4 | 200 | 188–212 | 40.6 [26.4–60.5] | 7.6 [5.2–10.0] | 0/30 |
| 4 | 400 | 394–406 | 41.1 [29.5–51.6] | 7.6 [6.3–9.1] | 0/30 |

**Reject-all cases.** All 450 draws found a calibration cutoff and accepted at least one evaluation prediction.

Increasing the calibration sample from about 100 to 400 tracks shrank the within-fold coverage range from **56–69 pp** to **16–23 pp** across the five folds. The number of draws meeting 5% observed error changed little (**69/150 → 73/150 → 72/150**). At 400 tracks, folds 1 and 2 met the target on every draw and folds 0 and 4 exceeded it on every draw. Larger calibration samples made the operating point more stable while persistent differences across evaluation folds remained. These pass counts describe repeated calibration draws on the same five evaluation folds. [Draws and metrics](../../outputs/experiments/E006c/split-sensitivity-20261205/calibration-size.json) · [Replay script](../../scripts/analyze-e006c-calibration-size.py).
