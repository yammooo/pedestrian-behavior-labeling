# E003a — Structured observation masking

**Specification agreed and implemented 2026-11-03; CPU/CUDA and bounded GPU/W&B acceptance complete.** The first-comparison seed0 attempts have completed; results and their limitations are recorded under [Results](#results).

## First comparison

Does training with varied branch availability and temporal persistence improve **natural-availability cross-dataset validation F1**, while retaining useful source performance? Source changes are reported alongside transfer, without a numerical pass/fail cutoff. Missing-input diagnostics are secondary. These validation populations already informed development; this is **target-informed exploratory development**, not held-out or strict zero-shot evidence. Test sets remain closed.

Compare the E002d `g-rgb-dditr / temporal-small / rgbdrop50` reference with the same model trained using observation masking. Present each original training track **once per epoch** in both conditions. No doubled population, extra masked samples, reconstruction objective, teacher or auxiliary labels. Whole-modality removal has established [ModDrop/ActionMAE precedents](../../docs/literature/README.md#observation-masking-precedents); this experiment does not claim architectural novelty.

## Fixed reference

Retain frozen E002 populations/splits, accepted four-state GT, source-only normalization, E001b geometry, 3× DINOv3 CLS crops and indexed D-DITR features. Preserve missing-RGB/3D-only pedestrians. Initialize trainable layers freshly at seed0; encoders remain frozen. The source controls are:

| Training source | E002d attempt under `outputs/experiments/E002d/runs/` | Selected epoch | Source F1 | Source CE |
|---|---|---:|---:|---:|
| ROAD-Waymo | `fusion-20261030-140937-road-waymo-rgbdrop50` | 17 | 66.07% | 0.8027 |
| LOKI | `fusion-20261030-140937-loki-rgbdrop50` | 12 | 74.68% | 0.3853 |

Their checkpoint hashes and original transfer metrics are frozen in [the E002 transfer manifest](../E002-multimodal-reference/transfer-comparison.json). Keep the following settings unchanged:

| Component | Setting |
|---|---|
| Branch descriptors | Geometry64, RGB128, LiDAR128; affine LayerNorm per branch |
| LiDAR readout | One learned cross-attention query, 20m target-centered point features, width128, four heads, one spatial block |
| Fusion / temporal | 323→128; two bidirectional RoPE blocks, four heads, FFN512 |
| Dropout | Spatial/temporal0.1; normalized RGB descriptor0.5; LiDAR/geometry descriptor0 |
| Optimizer | AdamW, LR3e-4, weight decay1e-4, betas(0.9,0.999), epsilon1e-8 |
| Training | Float32, whole-track effective batch64, three-epoch warmup, clip1.0, maximum100 epochs, patience15, seed0 |
| Selection | Full natural source-validation four-class track-weighted macro-F1; exact ties use lower CE, then earlier epoch |

Architecture illustration: [vector SVG](../../docs/figures/multimodal-model.svg), [print PDF](../../outputs/experiments/E003a/model-figure/multimodal-model.pdf) and [TikZ source](../../docs/figures/multimodal-model.tex). It shows the combined smaller-temporal reference: frozen RGB/full-sweep LiDAR features, target-local spatial readout, availability-aware fusion and bidirectional temporal classification. The drawing abstracts per-branch normalization/gating, the spatial readout's residual/FFN sublayers, and E003a training masking; exact operations remain in the experiment specification. The PDF has embedded fonts and no raster images, suitable for scaling in papers/posters. Build the TikZ source with two LaTeX passes to resolve page-relative positioning.

Patience and aggregation retain the existing shared implementation. Different packing may change stochastic dropout draws, so this is not a promise of identical control training trajectories. E002e does not silently change this reference recipe.

## Mask sampler

Natural availability is `A[t,m]`, with branches geometry G, RGB R and LiDAR L. G is the OR of the six existing geometry validity groups, not a guarantee that every geometry field exists.

| Choice | Fixed value |
|---|---|
| Clean versus augmented | 0.5 / 0.5 per track presentation |
| Full-track persistence | Probability0.25 conditional on augmentation |
| Other persistence lengths | Remaining0.75 uniformly over `{1,5,10,20}` strictly less than track length T |
| Shortest track | If no finite length exists, use full-track persistence only |
| Retained branch count per block | `P(k=0,1,2,3)=(0.1,0.3,0.3,0.3)` |
| Branch subset | Uniform among subsets of the selected size; independent per block |
| Blocks | Start at first slot; truncate final block; no random phase |
| Candidate attempts | At most3 complete draws; then restore the original view of the same track |

Sample one persistence length per augmented track. The chosen branch subset is constant within a block, including full-track blocks. Define effective availability `E[t,m] = A[t,m] AND S[block(t),m]`. Never invent observations or switch to an available branch when a selected branch is absent. k=0 deliberately permits short complete outages; k=3 and intersection with natural missingness may yield unchanged views. Accept unchanged candidates and record them.

Training masks use an independent seed0 RNG keyed by source, epoch and track identity. They do not consume shuffle/model-dropout RNG or depend on cache hits, loading order or worker scheduling. Resampling redraws length/subsets, without redrawing the clean/augmented coin or adding presentations/updates.

## Severity checks

Use the full unpadded context, **never GT**, to accept a candidate. Let `O[t]=any(A[t,:])` and `V[t]=any(E[t,:])`.

1. Require `sum(V) >= ceil(0.25 * sum(O))`.
2. For each contiguous interval where V is false, count the originally observable slots O within that interval. This newly hidden count must be at most `min(10, floor(T/4))`. Natural gaps consume no budget but can connect hidden observations into one resulting gap. T<4 permits no newly fully hidden timestep.
3. After three rejected candidates, restore E=A for that same track; do not relax limits.

The ten-slot cap is2 seconds of grid coverage, not a bound on physical empty-interval duration: existing natural gaps can extend the interval. Record both the resulting interval length and newly hidden count. Retaining25% of observable context cannot guarantee behavioral identifiability. A candidate may retain unlabeled context while hiding every accepted-GT slot; do not use GT to reject it.

The preceding [training-only feasibility audit](../E002-multimodal-reference/README.md#training-gt-runs-and-temporal-mask-feasibility-2026-11-02) motivated finite lengths. A disposable five-presentation NumPy simulation with these agreed limits changed44.8% ROAD /42.6% LOKI presentations and fell back on about0.6% /0.8% of augmented draws. It retained roughly82.6% /82.9% of naturally available LiDAR slots overall. These approximate metadata-only draws are feasibility signals, not the final sampler audit, runtime estimates or training results.

## Input semantics and loading

Choose the accepted mask before packing/loading. Reuse it through forward/backward recomputation. Pack using retained LiDAR point counts, skip masked point-feature reads/readout, and preserve track lengths, timestamps/RoPE positions, padding, targets and GT masks. Existing caches stay immutable.

Mask G by zeroing all20 inputs, including its six internal validity flags. Masked branch descriptors remain zero after projections, affine normalization and existing dropout; effective branch validity is0. Retained branches keep their original partial-validity structure. Observation masking has no inverse-keep scaling. Existing descriptor/attention dropout keeps its usual implementation.

This masks **model branches**, not independent physical sensors. Geometry contains 2D bbox fields; retained RGB/LiDAR still use supplied target localization. Cached velocities may depend on adjacent observations. Do not recompute velocities or claim a raw-sensor outage. Keep natural/effective masks separately in local evidence; the model sees only effective validity, without an artificial-mask indicator.

## Evaluation and logging

Every epoch uses existing online training CE/F1 and **natural full source-validation** CE/F1. No new validation metric or additional epoch-level inference pass. Training scores remain changing-weight, dropout-active scores, now on clean/masked observations; they are not fixed-checkpoint train scores directly matched to natural validation difficulty.

Add compact epoch masking statistics: clean/changed/fallback shares, candidate/rejection counts, accepted lengths/subsets, branch coverage, observable-time retention, and resulting empty-gap/newly-hidden summaries. Save detailed masks and post-hoc retained/hidden GT support locally. GT/class/transition summaries never enter the sampler. Keep W&B tidy: existing main curves, compact masking scalars and final tables; checkpoints and full predictions stay local.

Reload `best.pt` and evaluate:

| Evaluation | Models | Availability | Purpose |
|---|---|---|---|
| Source validation | Masked model; existing control metrics | Natural | Source trade-off |
| Opposite validation | Masked model; existing frozen control transfer | Natural, source normalization | Primary transfer comparison |
| Source diagnostics | Masked model and matched E002d control | G-only, RGB-only, LiDAR-only, fixed mixed masks | Secondary missing-input robustness |

The three single-branch diagnostics gate directly, **without fallback or severity repair**. Keep all tracks and GT, including tracks with no remaining input; report the no-input cohort separately. The mixed diagnostic forces the augmented path of the exact training sampler, with the same three-draw checks/fallback, but diagnostic seed10000. Hold these masks fixed across models. Evaluation mode disables ordinary dropout. No diagnostic or target result participates in checkpoint selection.

Retain existing per-class/confusion/observation-stratum outputs for natural evaluations and a compact diagnostic comparison table. Save predictions and mask evidence so numerical results can be reconstructed without inference. Do not modify historical run artifacts.

## Implementation and acceptance

Use thin E003a assembly/launcher code over existing preparation, model, accumulation, lifecycle and evaluation operations. Fresh attempts live under ignored `outputs/experiments/E003a/`; one W&B run per new attempt. Do not resume or automatically retry training. Exact-code CUDA resource verification remains required; masking is not permission to bypass calibrated limits.

Acceptance covers deterministic source/epoch/track draws; no invented availability; finite/full-track boundaries; short tracks; bridged natural gaps; three-failure fallback; unchanged accepted GT/times/context; zero descriptors after affine normalization; consistent point counts; skipped masked point reads; immutable caches; shared diagnostic masks; and prediction-to-metric reconstruction. Run focused tests, the required full CPU suite, bounded checks on both CUDA sources, dependency/link checks where affected, and `git diff --check`. Measure masked/unmasked throughput on matched inputs; do not infer speedup from retained-token ratios.

### Acceptance evidence (2026-11-03)

Implementation revision `47170a4` was transferred through Git and verified on Aalto. Local CPU suite: **253 tests pass, 12 expected skips**; Aalto CUDA suite: **all253 pass**. Dependency lock/installed-package checks, local documentation targets/anchors and `git diff --check` pass. The [metadata-only sampler audit](../../outputs/experiments/E003a/sampler-audit-20261103/summary.json) covers all4,380 ROAD /8,574 LOKI training tracks at mask seed0/epoch1, with repeated-draw equality and no invented-availability, retained-coverage or added-gap violations. Changed views:1,922 /3,651; fallbacks:15 /36; natural LiDAR slots retained:82.80% /82.86%. Counts are realized draws, not assumed sampling probabilities; the input hash and regeneration script remain beside the summary.

Aalto calibration: `outputs/experiments/E003a/calibration/profile.json`, completed on the RTX4080 Laptop GPU using the existing E002 feature environment (PyTorch2.7.1+cu126 /CUDA12.6). Both-source full-track fixture and64-track/102-slot temporal-bound updates pass; peak allocations were312,635,392 ROAD /2,785,686,528 LOKI /325,294,080 shape bytes. These are bounded capacity checks, not full-batch/epoch memory or throughput claims. Packing retains the reference's two-frame spatial chunks and existing token/temporal ceilings. No model, feature or test-set change.

Two separately labeled one-epoch smoke attempts completed under `outputs/experiments/E003a/acceptance-20261103/smoke/`: three source training tracks, two source validation tracks and two opposite-validation tracks per attempt. [ROAD W&B smoke](https://wandb.ai/yammo-unipd/pedestrian-behaviour-labeling/runs/6p4sp4vi) / [LOKI W&B smoke](https://wandb.ai/yammo-unipd/pedestrian-behaviour-labeling/runs/wv6qarsa). Each produced best/last checkpoints,42 PNG/SVG plot pairs, natural source/opposite predictions and all eight source diagnostic model/view cells. Ten prediction archives per source reconstruct saved confusion/CE/accuracy, and control/model effective masks match in all diagnostics. Source/target protected-file checks report no changes. `acceptance-20261103/selection.json` and `verification.json` pin scope and checks. These are integration artifacts, not comparison scores. The ROAD training draws happened to be clean for all three tracks; LOKI changed one. Both sources exercised masked diagnostic inference.

The original CUDA-suite run exposed a pre-existing E001 test that set the RNG but omitted experiment FP32/TF32 backend settings: batch/single logits differed by about4e-6 against its1e-6 tolerance. Applying existing `seed_run(0)` made the test and complete CUDA suite pass; no tolerance or model was changed. Revision `8bfdb79` adds that test setup and the bounded timing script; calibrated training source remains identical to `47170a4`.

### Matched bounded timing

At revision `8bfdb79`, [the disposable timing script](../../scripts/benchmark-e003a.py) opened the full source/opposite/control-transfer assembly, verified existing control evidence, then used the same three short/typical/long **training** fixtures per source. One warmup and two measured updates per natural/masked view; fresh seed0 model/optimizer each time, weights discarded. Each timed update includes warm-cache reads, CPU preparation/packing, transfers, forward/backward and AdamW; model/optimizer creation and initial assembly are reported separately. No W&B or validation/test inference.

| Source | Natural→effective point tokens | Changed tracks | Natural median update | E003a median update | Initial assembly |
|---|---:|---:|---:|---:|---:|
| ROAD | 652,968→652,968 | 0/3 | 0.252s | 0.249s | 30.85s |
| LOKI | 712,568→573,892 | 1/3 | 0.205s | 0.180s | 26.98s |

ROAD happened to draw three clean views at epoch1, so it measures adapter overhead, not a masking speedup. LOKI's measured update is about12% shorter here. These tiny warm-cache single-physical-batch results **do not estimate full-epoch time, cold disk throughput or worst-case speedup**. Two repeats are descriptive only. Raw timings, cache counters, masks and allocation peaks are in Aalto `acceptance-20261103/benchmark-road-waymo/benchmark.json` and `benchmark-loki/benchmark.json`. The metadata audit's roughly83% retained LiDAR slots is not a runtime prediction.

Full comparison training is not part of implementation acceptance. Single-seed evidence will remain exploratory. The [manual launch command](../../README.md#e003a-structured-observation-masking) runs ROAD then LOKI using fresh timestamped attempts; calibration must match the current code.

## Results

**Both seed0 runs completed with patience stopping and no recorded failures.** Masking improves several fixed missing-branch diagnostics, but does not improve natural cross-dataset validation consistently: ROAD→LOKI loses6.24 F1 points, while LOKI→ROAD gains0.25. These are exploratory validation results, not held-out test or strict zero-shot evidence.

The E003a attempts are `20261103-105614/road-waymo` and `20261103-105614/loki` under Aalto `/home/user20/projects/pedestrian-behavior-labeling/outputs/experiments/E003a/runs/`. Provenance records launch from the `pedestrian-behavior-labeling-e002e` checkout at code revision `0be4a70`, with an empty working diff. The ROAD run trained39 epochs, selected epoch24, and stopped at epoch39 after15 non-improving epochs; the LOKI run trained27 epochs, selected epoch12, and stopped at epoch27 after15 non-improving epochs. Both record complete status and no failures. Their [ROAD W&B run](https://wandb.ai/yammo-unipd/pedestrian-behaviour-labeling/runs/0k4mt0rd) and [LOKI W&B run](https://wandb.ai/yammo-unipd/pedestrian-behaviour-labeling/runs/i7ln8dxq) preserve training logs. Matching E002d RGB-dropout0.5 controls selected epochs17/12 and stopped at32/27, respectively; their run links and artifacts remain in the [E002d review](../E002d-rgb-lidar-complementarity/results-review.md).

| Training source | Selected epoch: online train F1 / CE → natural source-val F1 / CE | Final epoch | Final online train F1 / CE → natural source-val F1 / CE |
|---|---:|---:|---:|
| ROAD-Waymo | 24: 80.50% /0.3898 →65.46% /0.8002 | 39, patience15 | 87.11% /0.2817 →63.62% /0.9488 |
| LOKI | 12: 80.39% /0.3100 →76.08% /0.3859 | 27, patience15 | 87.66% /0.2032 →71.20% /0.4589 |

Online training CE/F1 accumulates predictions made with changing weights and active dropout. E003a additionally trains on clean and masked views, while source validation is natural and in evaluation mode. The curves show online training CE falling and F1 rising after selection as natural-validation CE worsens and F1 falls. A smaller train/validation gap than E002d would not by itself establish less overfitting because the training input difficulty changed.

![E002d control and E003a online training and source-validation curves](../../outputs/experiments/E003a/results-review-20261104/figures/training-validation-curves.png) ([SVG](../../outputs/experiments/E003a/results-review-20261104/figures/training-validation-curves.svg))

### Natural validation comparison

Each cell is track-weighted four-class macro-F1 (%) / mean track CE at the source-F1-selected checkpoint. Deltas use unrounded scores. E002d values are the matching RGB-descriptor-dropout0.5 controls. Opposite validation uses the source-trained model's normalization; it did not select checkpoints. The support is **ROAD:78 groups /1,110 tracks /45,388 GT frames** and **LOKI:93 /1,861 /60,231**. F1 deltas use full-precision records before rounding.

| Training source → evaluation validation | Tracks / groups / GT frames | E003a F1 / CE | E002d F1 / CE | ΔF1 (pp) |
|---|---:|---:|---:|---:|
| ROAD-Waymo → ROAD-Waymo | 1,110 /78 /45,388 | 65.46 /0.8002 | 66.07 /0.8027 | −0.61 |
| ROAD-Waymo → LOKI | 1,861 /93 /60,231 | 40.26 /1.1923 | 46.50 /1.2573 | −6.24 |
| LOKI → LOKI | 1,861 /93 /60,231 | 76.08 /0.3859 | 74.68 /0.3853 | +1.41 |
| LOKI → ROAD-Waymo | 1,110 /78 /45,388 | 45.28 /1.2708 | 45.02 /1.3485 | +0.25 |

![Selected natural source and opposite-validation comparison](../../outputs/experiments/E003a/results-review-20261104/figures/natural-validation-comparison.png) ([SVG](../../outputs/experiments/E003a/results-review-20261104/figures/natural-validation-comparison.svg))

Natural transfer CE improves in both directions:1.192 vs1.257 for ROAD→LOKI and1.271 vs1.349 for LOKI→ROAD. This does not translate into consistent transfer F1 gains; LOKI’s source-F1 gain is also much larger than its transfer gain. Both validation populations informed development, so these are target-informed exploratory results. No test set was accessed.

### Coverage replay on opposite validation (2026-11-25)

Replay the saved logits for the two masked Transformer checkpoints and their E002d controls. Use max softmax with the existing recording-grouped calibration/assessment partitions (930/931 LOKI tracks from E004a and 418/692 ROAD tracks from E005). Each pair has identical tracks, labels and masks. Choose each cutoff at 5% calibration error and apply it unchanged to assessment. For matched coverage, take the first assessment cutoff reaching the stated coverage with ties kept. All rates use the original track weights.

| Transfer | Structured masking | Assessment coverage / error at 5% calibration target | Error at 30% coverage | Error at 60% coverage |
|---|---|---:|---:|---:|
| ROAD → LOKI | Off | 0.40% / 1.69% | 33.23% | 43.66% |
| ROAD → LOKI | On | 0.90% / 11.05% | 22.18% | 32.13% |
| LOKI → ROAD | Off | 0.07% / 0.00% | 14.63% | 22.08% |
| LOKI → ROAD | On | 0.00% / undefined | 14.46% | 22.98% |

Masking improves the ranking of ROAD → LOKI predictions at matched coverage even though full-validation macro-F1 falls. For LOKI → ROAD, the matched-coverage errors change little. The 5% rule accepts less than 1% of the assessment weight in every case. These single-seed results describe the earlier Transformer and its ROAD/LOKI transfer, with direct heads. [Saved-prediction replay](../../outputs/experiments/E003a/coverage-replay-20261125/summary.json).

**Missing-RGB error check (2026-11-11):** on identical LOKI validation timesteps, the ROAD-trained masked model reduces the track-weighted fraction of **GT Moving predicted Stopped** from 37.9% to 18.4% when RGB is unavailable. With RGB available, it changes 10.0%→11.0%. The missing/available cohorts contain 22,756/14,654 GT Moving frames; saved GT and RGB flags match between models. Overall class F1 improves for Moving (67.47%→70.81%) and Stopped (32.29%→43.54%), but Waiting to cross falls 45.75%→10.49% and Crossing falls 40.47%→36.20%. Thus one availability-associated error decreases despite lower overall transfer F1. This supports a specific robustness improvement, not a causal explanation of transfer or a general masking benefit. [Numerical evidence and native-inspection cases](../../outputs/experiments/E002/transfer-confusion-diagnostic-20261111/inspection-cases-and-masking.json); no new inference or training.

### Paired ROAD→LOKI failure audit (2026-11-11)

Four saved full-fusion prediction sets share **1,861 LOKI validation tracks /93 scenarios /60,231 GT timesteps**: **A** original E002d; **B** E003a masking; **C** fresh LOKI head on the frozen E002d body; **D** fresh LOKI head on the frozen E003a body. Natural inputs are retained at evaluation. Macro-F1 is46.50/40.26/64.16/62.77% for A/B/C/D. This compares selected seed0 checkpoints, not a causal isolation of individual masks. No training, inference or test access.

All rates retain timestep weight `1 / track_GT_count`, unchanged after filtering. **Fixed** means A wrong/B correct; **new error** means A correct/B wrong. Their denominators are the weighted GT mass of that row’s class. F1 columns show original head → fresh target head.

| GT class | E002d F1: A→C (%) | E003a F1: B→D (%) | Fixed (% GT class) | New error (% GT class) |
|---|---:|---:|---:|---:|
| Moving | 67.47→89.28 | 70.81→88.90 | 15.71 | 10.89 |
| Stopped | 32.29→54.05 | 43.54→53.59 | 11.26 | 2.07 |
| Waiting to cross | 45.75→68.41 | 10.49→64.94 | 0.08 | 29.95 |
| Crossing | 40.47→44.88 | 36.20→43.64 | 15.17 | 7.49 |

**Where Waiting fails:** 2,699 GT Waiting timesteps that A classified correctly become errors under B, representing29.95% of weighted Waiting GT. Of this new-error mass,82.23% is predicted Stopped,14.25% Crossing and3.52% Moving. The top five scenarios account for40.94% of it; this is descriptive concentration, not evidence of a recording shortcut.

Waiting-only slices below overlap across axes. Support is raw GT frames /tracks /scenarios. New-error rates divide by each slice’s weighted Waiting GT; recovery divides by its weighted new-error mass. Invalid velocity is separate;0.2m/s is a diagnostic bin, not a native label definition.

| GT Waiting condition | Support: frames / tracks / scenarios | New error (%) | New errors corrected by D (%) |
|---|---:|---:|---:|
| RGB missing | 4,351 / 210 / 45 | 23.99 | 81.35 |
| RGB present | 3,969 / 158 / 45 | 37.36 | 87.59 |
| valid speed <0.2 m/s | 6,550 / 211 / 44 | 32.54 | 86.49 |
| valid speed >=0.2 m/s | 1,768 / 192 / 45 | 26.63 | 81.53 |
| invalid velocity | 2 / 2 / 1 | 0.00 | — |
| transition near | 166 / 73 / 21 | 37.41 | 58.43 |
| transition steady | 8,152 / 223 / 47 | 30.16 | 85.34 |
| transition unknown | 2 / 2 / 1 | 0.00 | — |

**Reading:** the Waiting regression is not confined to missing RGB: its new-error rate is37.36% with RGB versus23.99% without. 98.09% of new-error mass lies in steady GT intervals. D repairs84.82% of the new Waiting-error mass with the body frozen, demonstrating accessible target information rather than establishing why the original readout fails. After target-head fitting, Waiting F1 remains3.48pp lower for the masked body (64.94% versus68.41%); the remaining gap does not establish information loss. Moving/Stopped gains also coexist with new false Crossing predictions:69.96% of new GT Moving errors are predicted Crossing. Crossing recall rises57.10%→64.78%, but precision falls31.34%→25.12%, explaining its lower F1 despite more corrections than new misses.

**Six viewer leads:** each link selects A/B/C/D above on **LOKI validation** and opens the start frame. The viewer must be running at `localhost:8765`. Windows have constant accepted GT and never bridge GT gaps. These are purposive examples, not prevalence estimates; native behavior/association has not been visually checked.

- **Fix:** [scenario_315 / `e270d715`](http://localhost:8765/#%7B%22dataset%22%3A%22loki%22%2C%22split%22%3A%22validation%22%2C%22runs%22%3A%2293be881b8f9c94b4%2Cf2d4b4fd70c71869%2C246352b2acb260e4%2Cf3cc253585f4fb24%22%2C%22search%22%3A%22e270d715-d618-42bf-a0ba-acd9e9b56601%22%2C%22locator%22%3A%22%7B%5C%22scenario%5C%22%3A%5C%22scenario_315%5C%22%2C%5C%22track_id%5C%22%3A%5C%22e270d715-d618-42bf-a0ba-acd9e9b56601%5C%22%7D%22%2C%22frame%22%3A0%7D), frames1–69, GT Moving. A/B/C/D: Stopped · Moving · Moving · Moving. RGB 0/69; median valid speed0.523m/s.
- **Fix:** [scenario_546 / `474b3963`](http://localhost:8765/#%7B%22dataset%22%3A%22loki%22%2C%22split%22%3A%22validation%22%2C%22runs%22%3A%2293be881b8f9c94b4%2Cf2d4b4fd70c71869%2C246352b2acb260e4%2Cf3cc253585f4fb24%22%2C%22search%22%3A%22474b3963-5671-41b0-b420-ae5294484587%22%2C%22locator%22%3A%22%7B%5C%22scenario%5C%22%3A%5C%22scenario_546%5C%22%2C%5C%22track_id%5C%22%3A%5C%22474b3963-5671-41b0-b420-ae5294484587%5C%22%7D%22%2C%22frame%22%3A0%7D), frames1–36, GT Moving. A/B/C/D: Stopped · Moving · Moving · Moving. RGB 0/36; median valid speed0.924m/s.
- **New error, recovered by D:** [scenario_139 / `fe60ee9e`](http://localhost:8765/#%7B%22dataset%22%3A%22loki%22%2C%22split%22%3A%22validation%22%2C%22runs%22%3A%2293be881b8f9c94b4%2Cf2d4b4fd70c71869%2C246352b2acb260e4%2Cf3cc253585f4fb24%22%2C%22search%22%3A%22fe60ee9e-1261-414e-b748-292197126c43%22%2C%22locator%22%3A%22%7B%5C%22scenario%5C%22%3A%5C%22scenario_139%5C%22%2C%5C%22track_id%5C%22%3A%5C%22fe60ee9e-1261-414e-b748-292197126c43%5C%22%7D%22%2C%22frame%22%3A0%7D), frames1–101, GT Waiting to cross. A/B/C/D: Waiting · Stopped · Waiting · Waiting. RGB 83/101; median valid speed0.030m/s.
- **New error, recovered by D:** [scenario_388 / `2ef213b5`](http://localhost:8765/#%7B%22dataset%22%3A%22loki%22%2C%22split%22%3A%22validation%22%2C%22runs%22%3A%2293be881b8f9c94b4%2Cf2d4b4fd70c71869%2C246352b2acb260e4%2Cf3cc253585f4fb24%22%2C%22search%22%3A%222ef213b5-01b5-469f-8cc3-3666c03dc535%22%2C%22locator%22%3A%22%7B%5C%22scenario%5C%22%3A%5C%22scenario_388%5C%22%2C%5C%22track_id%5C%22%3A%5C%222ef213b5-01b5-469f-8cc3-3666c03dc535%5C%22%7D%22%2C%22frame%22%3A3%7D), frames4–95, GT Waiting to cross. A/B/C/D: Waiting · Stopped · Waiting 90/92/Moving 2/92 · Waiting. RGB 31/92; median valid speed0.074m/s.
- **Residual after D:** [scenario_140 / `5185e1e6`](http://localhost:8765/#%7B%22dataset%22%3A%22loki%22%2C%22split%22%3A%22validation%22%2C%22runs%22%3A%2293be881b8f9c94b4%2Cf2d4b4fd70c71869%2C246352b2acb260e4%2Cf3cc253585f4fb24%22%2C%22search%22%3A%225185e1e6-a2fd-4dc1-b64b-fcca8ac10fbc%22%2C%22locator%22%3A%22%7B%5C%22scenario%5C%22%3A%5C%22scenario_140%5C%22%2C%5C%22track_id%5C%22%3A%5C%225185e1e6-a2fd-4dc1-b64b-fcca8ac10fbc%5C%22%7D%22%2C%22frame%22%3A0%7D), frames1–49, GT Waiting to cross. A/B/C/D: Waiting · Moving · Waiting · Moving. RGB 49/49; median valid speed0.095m/s.
- **Residual after D:** [scenario_618 / `1588089d`](http://localhost:8765/#%7B%22dataset%22%3A%22loki%22%2C%22split%22%3A%22validation%22%2C%22runs%22%3A%2293be881b8f9c94b4%2Cf2d4b4fd70c71869%2C246352b2acb260e4%2Cf3cc253585f4fb24%22%2C%22search%22%3A%221588089d-e3b7-4887-baa5-e13e24ae4a32%22%2C%22locator%22%3A%22%7B%5C%22scenario%5C%22%3A%5C%22scenario_618%5C%22%2C%5C%22track_id%5C%22%3A%5C%221588089d-e3b7-4887-baa5-e13e24ae4a32%5C%22%7D%22%2C%22frame%22%3A14%7D), frames15–44, GT Waiting to cross. A/B/C/D: Stopped · Stopped · Waiting · Stopped. RGB 0/30; median valid speed0.015m/s.

[Numerical audit](../../outputs/experiments/E003a/paired-error-audit-20261111/summary.json) / [full case identities, sequences and timestamps](../../outputs/experiments/E003a/paired-error-audit-20261111/six-case-shortlist.json). Input hashes, GT/time alignment and reconstruction of all four saved macro-F1 values are recorded there. The analysis does not attribute causality to a branch, establish label inconsistency or demonstrate a masking benefit across seeds.

### Fixed branch-view diagnostics

These source-validation diagnostics use fixed masks shared by the models, without checkpoint selection. Every validation track remains in each denominator. Cells show E003a / E002d track-weighted macro-F1 (%), with the change in percentage points.

| Training source | Geometry-only | RGB-only | LiDAR-only | Fixed mixed |
|---|---:|---:|---:|---:|
| ROAD-Waymo | 53.93 /42.80 (+11.13) | 36.58 /27.85 (+8.72) | 31.78 /29.14 (+2.64) | 62.10 /56.18 (+5.91) |
| LOKI | 44.29 /48.27 (−3.98) | 37.29 /24.79 (+12.50) | 40.22 /40.01 (+0.20) | 69.97 /68.24 (+1.73) |

![Fixed branch-view diagnostic F1 on source validation](../../outputs/experiments/E003a/results-review-20261104/figures/fixed-mask-diagnostics.png) ([SVG](../../outputs/experiments/E003a/results-review-20261104/figures/fixed-mask-diagnostics.svg))

The LOKI RGB-only view has **717 no-input tracks of1,861**; they remain in the reported full-population metric and are reported separately in the saved diagnostics. These are branch-view checks on existing feature inputs, not independent physical sensor outages or sensor-content-only efficacy. Geometry, localization and cached velocity dependencies remain as specified above. Better fixed-mask scores in several views do not imply better natural transfer.

The copied numeric evidence stays in ignored `outputs/experiments/E003a/results-review-20261104/evidence/`. Rebuild all three PNG/SVG pairs with `UV_CACHE_DIR=/tmp/uv-e003a-results-review MPLCONFIGDIR=/tmp/mpl-e003a-results-review uv run --locked --extra cpu python scripts/summarize-e003a-results.py`; the script asserts completion, selected metrics, matching support and diagnostic denominators before plotting.
