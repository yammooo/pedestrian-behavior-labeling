# Experiments

Shared evaluation safeguards and comparison index. The [joint five-seed E001/E001b/E001c review](E001b-2d-bbox-contribution/results-review.md) records 130 completed attempts / 260 test cells; the earlier single-seed budget review remains in E001. Inspection galleries are evidence about data, not model experiments.

| ID | Question | Status | Result |
|---|---|---|---|
| [E007](E007-cross-dataset-representation-learning/README.md) | Can joint training learn features that transfer more reliably to Euro-PVI? | Closed after the matched control | E007b masking dropped. ROAD remains the selective-labeling reference. |
| [E007a](E007a-cross-source-contrastive/README.md#epoch-6-plain-ce-control) | Does pairing steady frames by behavior across sources reduce transfer errors? | Contrastive and matched plain CE complete | At 100 tracks, contrastive adds **1.08 pp F1** and **1.73 pp error at 30% coverage** over the epoch-6 control. |
| [E006](E006-multi-source-training/README.md) | Does training on multiple labeled datasets improve the labeler? | Validation and Euro-PVI assessment complete | Joint matches separate training on source validation and trails ROAD-only on the primary Euro-PVI metric. |
| [E006a](E006a-joint-road-loki/README.md) | Can joint ROAD–LOKI training match the single-source E005 models? | One seed-0 run complete | Joint validation F1 is 70.68% on ROAD and 79.10% on LOKI, within 0.32 pp of the single-source models. |
| [E006b](E006b-euro-pvi-direct-transfer/README.md) | Does joint training transfer better to Euro-PVI than either single source? | Three frozen checkpoints evaluated | [Results](E006b-euro-pvi-direct-transfer/README.md#results): track-weighted macro-F1 is 62.10% ROAD-only, 60.58% joint and 59.62% LOKI-only. |
| [E006c](E006c-euro-pvi-head-adaptation/README.md#results) | How do ROAD-only, LOKI-only and joint models adapt to Euro-PVI? | 60 head fits, three anchors and 20 LiDAR + head fits complete | [LOKI LiDAR + head](E006c-euro-pvi-head-adaptation/README.md#lidar-adaptation-results) reaches 68.52% F1 with 100 tracks. ROAD head-only has the lowest error at 30% and 60% coverage. |
| [E006d](E006d-lidar-spatial-sensitivity/README.md) | How do the joint and LOKI-only checkpoints respond to removing LiDAR context and tokens? | 12-recording inference diagnostic complete | Removing a sector changes more labels than count-matched random token removal. Pre-cropping changes labels with similar total token counts. |
| [E006e](E006e-euro-pvi-adaptation-depth/README.md#results) | Which components need adaptation for selective labeling on Euro-PVI? | All 30 fits complete | LiDAR cuts error at matched coverage for LOKI. ROAD has lower error at 60% matched coverage. |
| [E005](E005-spatial-representations/README.md) | Do spatial DINO and native-level Tiny-Utonia readouts improve the reference labeler? | Both source runs, direct transfers and head-budget probes complete | Direct F1 is 54.81% on ROAD and [53.63% on LOKI](E005-spatial-representations/README.md#direct-transfer-results-2026-11-20). At 100 tracks, the [matched LOKI fits](E005-spatial-representations/head-adaptation.md#matched-head-budget-results-2026-11-20) reach 44.42% coverage at 5.53% observed error. Matched old-feature LOKI BiLSTM pending |
| [E001](E001-kinematic-transfer/README.md) | Four kinematic feature sets × MLP/BiLSTM; within and bidirectional ROAD-Waymo/LOKI transfer | 80 five-seed attempts complete; earlier 32 retained | BiLSTM consistently improves on MLP; RAW versus K+T+R depends on direction |
| [E001b](E001b-2d-bbox-contribution/README.md) | Exact K+T+R versus added bbox availability versus added geometry | 20 five-seed attempts complete | Geometry helps LOKI → ROAD in all seeds, mainly Stopped; other directions mixed |
| [E001c](E001c-bbox-inputs/README.md) | Native 3D/2D centers, dimensions and velocities, with matched availability flags | 30 five-seed attempts complete | Basic boxes average below E001b geometry in all directions; no systematic 2D size-velocity gain; 3D size velocities remain a redundant-input control |
| [E001d](E001d-temporal-capacity-control/README.md) | Framewise MLP sized to match the K+T+R BiLSTM parameter count | Ten new seed0–4 attempts complete; matched to 20 existing E001 controls | [Results](E001d-temporal-capacity-control/README.md#results): larger MLP improves on small MLP in all four directions but does not close the BiLSTM gap in three; LOKI→ROAD means are nearly tied; prior test inspection disclosed |
| [E002](E002-multimodal-reference/README.md) | Multimodal offline-labeling direction and shared constraints | Overview; concrete protocols owned by individual comparisons | [Eight-checkpoint cross-validation transfer](E002-multimodal-reference/transfer-results.md) complete; source-validation F1 lead does not imply transfer lead; held-out tests remain closed |
| [E002a](E002a-feature-feasibility/README.md) | First behavior pilot plus geometry + D-DITR follow-up; preparatory probes retained | Eight seed0 source-validation runs and eight `g-rgb` seed1–4 repeats complete | Geometry + D-DITR has highest selected F1 on both sources in seed0; [RGB five-seed results](E002a-feature-feasibility/README.md#selected-rgb-checkpoints-across-five-seeds) show a train/validation classification gap without isolating a modality effect |
| [E002b](E002b-normalization-capacity/README.md) | Final branch LayerNorm, reduced shared width or reduced branch widths across geometry / +RGB / +LiDAR | 15 trainings complete; three LOKI LiDAR interrupted at23 epochs, best checkpoints evaluated | [Joint review](E002b-normalization-capacity/results-review.md): smaller-temporal LiDAR highest F1 on both sources in seed0; normalization/branch reduction mixed |
| [E002c](E002c-rgb-regularization/README.md) | RGB temporal dropout and targeted RGB branch dropout, each versus matched controls | Eight temporal-dropout and four branch-dropout seed0 attempts complete | Higher temporal dropout has no consistent selected-F1 gain; branch dropout raises source-validation F1 on both sources in seed0, with a large train/validation gap remaining |
| [E002d](E002d-rgb-lidar-complementarity/README.md) | Does RGB complement geometry + LiDAR with matched normalized, smaller temporal model? | Four fusion and two LiDAR-dropout seed0 source-validation attempts complete | [Fusion comparison](E002d-rgb-lidar-complementarity/results-review.md): RGB dropout0.5 ties the ROAD LiDAR control in F1 and trails it on LOKI; held-out tests remain closed |
| [E002e](E002e-weight-decay-sensitivity/README.md) | Does stronger AdamW weight decay reduce the g-RGB train/validation gap? | Four matched seed0 attempts complete; two WD1.0 source runs ready for user launch | Existing runs show no selected-F1 gain; the final single-setting check is pending. Held-out tests remain closed |
| [E002f](E002f-temporal-architecture/README.md) | Does a parameter-matched one-layer Transformer or BiLSTM change source performance, ROAD→LOKI transfer and adaptation? | All six full runs complete; seed0 ROAD→LOKI | [Results](E002f-temporal-architecture/README.md#full-results-2026-11-11): smaller models remain competitive; temporal/head adaptation helps every architecture; tests closed |
| [E003](../docs/research.md#tentative-experiment-direction) | Generalization under incomplete observations; revised proposal2026-11-02 | First structured-masking comparison complete; retrieval deferred | See E003a; no consistent natural-transfer gain |
| [E003a](E003a-structured-observation-masking/README.md) | Does bounded temporal/branch masking improve robustness and transfer at fixed track presentations? | Two seed0 trainings and natural/source-diagnostic evaluations complete2026-11-04 | [Results](E003a-structured-observation-masking/README.md#results): ROAD→LOKI F1 falls6.24pp; LOKI→ROAD changes+0.25pp versus matched E002d controls; tests closed |
| [E003b](E003b-target-head-adaptation/README.md) | Can a new target-trained linear head recover information in frozen E002d/E003a representations? | Four seed0 adaptations complete2026-11-04 | [Results](E003b-target-head-adaptation/README.md#results): adapted F1 62.77–64.16% LOKI /59.49–60.49% ROAD; no consistent masking advantage; full target-label access, tests closed |
| [E003c](E003c-temporal-adaptation/README.md#full-source-initialized-results-2026-11-06) | From the original source checkpoint, does temporal/head fine-tuning improve over original-head-only fine-tuning? | Both ROAD→LOKI seed0 full runs complete2026-11-06; selected checkpoints and saved predictions verified | Temporal-head reaches68.17% F1 (+4.27pp vs head-only) but selected CE is slightly higher; validation CE rebounds after e21. Full target-label training/selection, tests closed |
| [E004](E004-label-efficiency/README.md) | Does source behavior training reduce target-label requirements, and what can be automatically accepted at a declared error? | E004a/E004b complete; later comparisons open | Earlier unexecuted complementary-supervision reservation superseded on2026-11-12 |
| [E004a](E004a-head-label-budget/README.md) | Head-only adaptation versus absolute labeled-track budget | ROAD→LOKI BiLSTM: original and early-check pilots complete on identical draws | [Paired results](E004a-head-label-budget/README.md#results): one-track +1.76pp; no broad gain;250/all larger budgets unchanged;5% target overruns45/47 early-check results |
| [E004b](E004b-class-covered-head-budget/README.md) | Does guaranteed initial four-class support improve low-label head adaptation? | Four initial tracks from distinct scenarios, then ordinary sampling; matched E004a early-check recipe | [Results](E004b-class-covered-head-budget/README.md#results): no consistent mean F1 gain;5-track45.95% vs47.13%; GT-informed sampling access disclosed |
| [E004c](E004c-adaptation-depth-budgets/README.md) | Does adapting the temporal block save target labels versus target-only training? | Deliberately stopped: 15 temporal+head and seven target-only fits complete; saved provisional comparison retains its earlier counts | Interrupted fit and completed checkpoints preserved; fixed development/assessment split |

[Research](../docs/research.md#tentative-experiment-direction) owns the tentative direction, branches and schedule. E002 owns the direction overview; E002a owns the first behavior pilot, its branch specification and preparatory evidence; E002b owns the normalization/capacity follow-up; E002c owns the targeted RGB dropout diagnostic; E002d owns the bounded fusion comparison; E002e owns the weight-decay sensitivity check. Source-validation development results are distinct from held-out within/cross-dataset comparisons. E003a owns the masking comparison; E003b target-head adaptation; E003c source-head/temporal fine-tuning; [E004](E004-label-efficiency/README.md) owns label-efficiency comparisons; E004a owns the first head-only pilot; E004b owns the class-covered sampling diagnostic. The earlier unexecuted complementary-supervision idea remains deferred.

E003a tests source-trained masking; E003b and E003c use target labels for adaptation. Their access regimes differ, and the shared ID prefix does not make their scores matched comparisons. E003c owns its separate continuation protocol.

## Before execution

Predeclare each question, baseline and key controls. Fix/version applicable releases and association provenance, native/output semantics, splits/cohorts, metrics/aggregation, selection rule, budget accounting, sampling and seed policy before its comparison. Definitions depend on the semantic/population gates; do not invent missing settings. Record failures, negative results and deviations. A score improvement alone does not establish causality or novelty.

## Strict zero-shot access

For ROAD-Waymo → LOKI, no LOKI observations are used for representation training, including unlabeled adaptation. For LOKI → ROAD-Waymo, apply the same exclusion to ROAD-Waymo. No target behaviour labels or evaluation scores select checkpoints, hyperparameters, architectures, features or source additions. Source validation determines the selected source model; feature normalization also uses source training data only.

The [2026-10-13 literature review](../docs/literature/offline-labeling-research-direction.md#encoder-shortlist-and-access-implications) clarifies that this accounting includes inherited pretrained encoders/teachers. Record corpus, recording IDs/splits and label exposure separately; a checkpoint trained on public Waymo train data may overlap E001's experimental source or target **test** clips. Unknown web-pretraining intersections remain unknown. Frozen weights or a new behavior head do not erase exposure. A practical model with known target-corpus pretraining needs a separately disclosed access description; it cannot establish dataset-excluded transfer or substitute for the scratch/source-only reference. Existing E001/E001b results and policies are unchanged.

Native annotation definitions may be compared to establish a predeclared evaluation projection. Existing qualitative LOKI inspection is preserved in the [inspection archive](../docs/archive/2026-09-28-loki-inspection.md#selected-clip-observations-2026-09-28); do not claim the target dataset was entirely unknown.

Within-dataset diagnostics and later low-shot experiments are separate access regimes. Freeze the baseline design and source-only selection rules before inspecting cross-dataset scores. Because both datasets are studied, do not call either corpus entirely unseen by the researcher. If target diagnostics or errors motivate a design change, disclose target-informed development; it cannot select a strict zero-shot model. Retain the original frozen comparison and separate any subsequent target-informed result.

Zero-shot must be tested when compatible semantics support it. Excellent zero-shot performance is not required for useful annotation-efficiency results.

## Low-shot label efficiency and human effort

Candidate adaptation budgets are 1%, 5%, 10%, 25%, and 100%. They are not accepted settings: explicit label counts may replace the smaller percentages. The population gate must determine the sampling unit and denominator. A 100% reference means the permitted training/development pool, never the held-out test set.

Compare scratch and source-pretrained methods using exactly the same target labels, input representation, architecture where applicable, and model-selection access. Report absolute unique tracks, annotated frames/duration, and scene coverage alongside any percentage. A track can contain several states; do not count it repeatedly as independent examples.

Declare how labels used for validation, early stopping, budget selection, or sampling are accounted for. Record any label knowledge used to stratify selection. Predeclare repeated draws/seeds where small budgets could be unstable.

No human-label quota or performance threshold has been accepted. If selective export is evaluated, report adaptation, audit, and review effort separately as well as their total. Do not equate reusing existing benchmark GT with measured human annotation time.

## Population and source ablations

Report evaluated pedestrian populations and modality availability at declared frame/track levels. [E001](E001-kinematic-transfer/README.md#samples-and-eligibility) includes eligible 3D-only LOKI tracks and defines annotated-box availability strata. Later RGB-visible cohorts require verified definitions. A missing 2D box is an availability signal, not automatically proof of being outside the camera FOV.

Examine class-wise errors, especially Stopped versus Waiting to cross, and failure patterns by distance, point sparsity, occlusion, and track length where these quantities are verified. Score only frames with applicable GT; do not fill missing behaviour labels as truth.

Test source additions individually before combinations. Keep splits, target labels, and evaluation rules fixed; record training exposure, compute, parameter counts, and tuning access so extra data/compute is not mistaken for a methodological effect. Negative transfer is a valid result. Modality, scene, and sensor-perturbation ablations require a named hypothesis.

## Recoverability and complementary supervision

Separate physical timing/horizon changes from dataset shift before interpreting transfer. Audit all pretraining data exposure for the declared access regime, including auxiliary tasks. Any context-removal invariance test needs a justified intervention and label policy: individually irrelevant elements can have a joint effect, and informative context should not be forced out of a representation. [Evidence](../docs/literature/transferable-motion-representations.md).

For RQ1, compare kinematics, added scene/LiDAR evidence and added RGB/context using matched evaluated frames/cohorts, GT semantics, splits and selection access. Report modality gains by class and observation condition (RGB availability, verified range, duration, occlusion and LiDAR sparsity); predeclare thresholds, metadata quality, support and exclusions. Natural missingness and controlled modality removal answer different questions. A weak model does not establish that sensing is insufficient; inspect data, labels, optimization and alternative explanations before attributing failure to ambiguity.

If a human-evidence comparison becomes useful, predeclare sample selection, annotator access to exactly the model's evidence and temporal extent, label definitions, blinding to benchmark/model labels, uncertainty/disagreement recording and effort. Human judgments are an independent diagnostic, not automatic replacement GT or proof of intrinsic ambiguity. Keep a target-informed audit separate from strict zero-shot model selection.

For RQ2, compare single-dataset end-task training with individually justified complementary sources and progressive combinations. Preserve native semantics/heads and independent supervision masks. To attribute gains to complementary supervision rather than extra data or compute, include appropriate matched data/exposure/tuning controls and, where feasible, supervision/task and shared-head/factorization ablations. Settings depend on the observed gap; no new comparison or dataset order is frozen. Report native label coverage, source/task conflicts, shortcuts, negative transfer and each target's access regime. Shared representation/native heads are candidates, not assumed solutions.

## Metrics for later comparisons

[E001](E001-kinematic-transfer/README.md#evaluation) owns its accepted primary/secondary metrics and strata. The candidates below concern later comparisons; they do not replace that protocol.

| Evaluation aspect | Candidates / definition needed |
|---|---|
| Frame states | Macro-F1, per-class precision/recall/F1, confusion matrices, balanced accuracy; aggregation and missing-GT policy. |
| Temporal quality | Segment overlap, segment F1 or edit measures, onset/offset error; segment definitions, thresholds, and gap handling. |
| Annotation efficiency | Target performance versus explicit label budget; any desired performance level must be declared first. |
| Missing RGB and source value | Matched cohort/modality/source comparisons with denominators and variability. |
| Conditional confidence experiment | Calibration and reliability versus automatic coverage; confidence definition, acceptance threshold, and independent audit. |

No study-wide primary metric, segment/event threshold, calibration method or numeric coverage target is canonical. Declare these per comparison.

## Split safeguards and later applications

Keep correlated frames and overlapping chunks of a track together. Verify scene/sequence/location grouping and identity overlap before accepting splits. Select adaptation examples only from permitted training scenes; freeze test manifests and never use held-out results for selection.

Confidence/abstention is an end goal and conditional experiment after baseline error analysis. ECP2.0 is a possible later application, not a required internship evaluation. Any export to an unlabeled dataset needs independent quality evidence; model-generated labels alone cannot validate that model.

## Comparison records and artifacts

Use a stable `E###-short-description/README.md` per meaningful comparison, with dates inside the record. Keep future comparison-specific configs beside it; shared configuration stays in `configs/`. Generated artifacts belong under ignored `outputs/experiments/E###/` or documented external storage. Create extra analysis files only when useful.

Each main record contains the question/baseline, design and controls; data/protocol references and unresolved settings; a compact variant/run table covering ablations, seeds, failures and results; config/command/revision/environment/output references; conclusions, limitations and next justified step.

For every actual run record code revision and uncommitted changes, exact command/effective config revision, dependency versions, hardware/host without credentials, start/end times, seed/draw and split/subset IDs, release/checksum provenance, available/derived modalities and masks, selected checkpoint and selection evidence, output locations including failures, metric artifacts, denominators/variability, compute/exposure/parameters and deviations. Use `unknown` or explain non-applicability.

Observed results live once in the comparison record. Dataset notes own measured release facts; [research](../docs/research.md) owns changed understanding; [log](../docs/log/README.md) records brief milestone pointers. Update only affected owners. Do not silently drop failed seeds or relabel target-informed development as strict zero-shot. Generated labels require independent validation.
