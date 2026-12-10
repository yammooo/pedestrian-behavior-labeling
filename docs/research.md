# Research definition and direction

Status: focused empirical direction; detailed protocol provisional. Updated **2026-11-12**: the [joint E002a/E002b review](../experiments/E002b-normalization-capacity/results-review.md) compares 26 selected seed0 source-validation models; smaller-temporal geometry + LiDAR has the highest F1 on both sources. The [E002a RGB seed repeat](../experiments/E002a-feature-feasibility/README.md#selected-rgb-checkpoints-across-five-seeds) quantifies variation, and [E002c](../experiments/E002c-rgb-regularization/README.md) finds no consistent F1 gain from stronger dropout. [E002d](../experiments/E002d-rgb-lidar-complementarity/results-review.md) completed four fusion runs; its two LiDAR-dropout follow-up controls are complete: descriptor dropout0.5 lowers late CE but not selected F1 on either source. The [E002e weight-decay check](../experiments/E002e-weight-decay-sensitivity/README.md#results) finds no selected-F1 gain, although weight decay0.1 modestly reduces late CE divergence; the train/validation F1 gap remains large. The [eight-checkpoint cross-dataset validation comparison](../experiments/E002-multimodal-reference/transfer-results.md) shows16.61–33.00 pp source-to-opposite-validation F1 drops; LiDAR-only's source F1 lead does not transfer. The completed [E003a masking comparison](../experiments/E003a-structured-observation-masking/README.md#results) does not consistently improve natural transfer: ROAD→LOKI F1 falls6.24pp and LOKI→ROAD changes+0.25pp versus matched E002d controls. These are previously inspected validation sets, not held-out results. Repeated-seed evidence for the LiDAR/regularization/transfer comparisons remains absent. The [five-seed E001-family review](../experiments/E001b-2d-bbox-contribution/results-review.md) and earlier evidence remain unchanged.

The completed [E003c source-checkpoint fine-tuning comparison](../experiments/E003c-temporal-adaptation/README.md#full-source-initialized-results-2026-11-06) raises selected ROAD→LOKI validation F1 by4.27pp for temporal-head versus head-only, but selected CE is slightly higher and validation CE rebounds after its epoch21 minimum. These inspected validation sets are not held-out evidence.

## Task and scope

**Current study agreed 2026-11-12:** [E004](../experiments/E004-label-efficiency/README.md) owns target-label efficiency and adaptation depth, with error–coverage as a bounded secondary endpoint. [E004a](../experiments/E004a-head-label-budget/README.md) starts with an all-modality ROAD→LOKI BiLSTM and original-head fine-tuning versus absolute labeled-track budgets. Sampling, fitting and validation-label accounting remain open. This supersedes the earlier unexecuted E004 complementary-supervision reservation; the older reasoning below remains context.

Given an existing pedestrian track over a recorded sequence, assign a dense per-frame behavior-state sequence. A tracked temporal segment may contain several states. This is offline annotation: complete past and future observations, bidirectional processing and non-causal post-processing are permitted. Online future-action/intention prediction is a separate causal task. The [tracking pivot](archive/2026-09-22-tracking-pivot.md) records why detection, lifting and association reconstruction are excluded.

The intended artifact is a general offline pedestrian-behavior labeler for autonomous-driving datasets, supported by reproducible experiments and traceable results. Reliable automatic coverage and minimal human review are end goals; no numeric target or human-label quota is accepted. Outputs may later include derived segments/transitions/crossing onset and end, plus uncertainty for acceptance/review, only with explicit definitions and quality evidence.

The study is framed under a concrete contract: **RGB + 2D pedestrian tracks + LiDAR/3D point clouds + 3D pedestrian tracks + ego motion + timestamps/calibration**. [Dataset conventions](datasets/README.md) distinguish this contract from per-observation availability and heterogeneous source supervision; exact alignment, fields and usable-observation rules still need verification. Missing RGB or GT never implies a behavior class. Synthetic private state and behavior labels are supervision, not deployable observations.

The current target ontology is motivated by [LOKI](datasets/loki.md): Moving, Stopped, Waiting to cross and Crossing. [E001's four-state projection](../experiments/E001-kinematic-transfer/README.md#accepted-four-state-projection) is accepted for that diagnostic, with native semantic differences retained. The longer-term endpoint may be a transferable shared representation with lightweight dataset-specific behavior heads; no universal hard-coded ontology is required. Native semantics stay in dataset notes.

**Bounded architecture check agreed 2026-11-10:** [E002f](../experiments/E002f-temporal-architecture/README.md) compares a one-layer Transformer and parameter-matched BiLSTM against the existing two-layer reference, only ROAD→LOKI at seed0. Two end-to-end source trainings retain E002d's inputs and recipe, followed by direct target-validation transfer and E003c-style original-head-only/temporal-head adaptation. This checks dependence on temporal architecture; it does not replace the label-efficiency study or authorize a wider search. Full runs remain user-launched; held-out tests stay closed.

## Primary question and practical endpoint

**Direction agreed 2026-11-06; detailed experiment protocol remains provisional.** Narrow the remaining internship work to annotation efficiency and adaptation, using the existing offline multimodal reference. The earlier broad questions below provide context, not additional required experiments.

**Primary question:** Does source-trained offline pedestrian behavior labeling reduce target annotation requirements compared with target-only training, and which components need adaptation at different label budgets?

**Practical endpoint:** At a declared tolerated labeling error, what fraction of target observations can be automatically accepted, and how does that coverage change with the target-label budget?

The evidence motivates this question without answering it. [E002 transfer](../experiments/E002-multimodal-reference/transfer-results.md) shows substantial direct-transfer failures; [E003b](../experiments/E003b-target-head-adaptation/README.md#results) recovers target information with a new linear head; [E003c](../experiments/E003c-temporal-adaptation/README.md#full-source-initialized-results-2026-11-06) improves ROAD→LOKI validation F1 from63.90% with head-only adaptation to68.17% with temporal/head adaptation. These adaptations use full target labels. They do not establish label savings, that source behavior training created the useful information, or why transfer fails.

The candidate contribution is reproducible evidence about **target-label requirements, adaptation depth and useful automatic-labeling coverage**. Architecture integration, higher F1 and head recovery alone do not establish novelty. Check the closest transfer/annotation work and agree the positioning with the supervisor; publication strength remains unknown. Poor model performance is not proof of intrinsic behavior ambiguity.

The [2026-11-09 focused literature update](literature/label-efficient-transfer.md) supports this as an empirical **adaptation-depth × label-budget** study. Few-label video/temporal transfer and LP/FT are established; several close protocols also use target-base labels or unlabeled target data beyond their headline shots. Our controls must isolate the additional value of source behavior supervision, count total target-label access and retain class/missing-observation trade-offs. This is a plausible contribution to verify, not established novelty or a reason to expand the architecture search. Optional bias-only and LP-then-temporal controls are proposals, not new agreed runs.

### Proposed comparisons and accounting

| Comparison | Question |
|---|---|
| Target-only training | What can the same target labels achieve without source behavior training? |
| Source model → head adaptation | Is adapting only the classifier sufficient at each budget? |
| Source model → temporal + head adaptation | Does adapting the temporal representation provide a useful additional benefit? |

Keep one architecture and the same externally pretrained encoders across comparisons; target-only does not mean removing DINO/D-DITR pretraining. Freeze exact trainable components, initialization, normalization, tuning access and compute budgets before execution. Preserve natural missingness and the existing dataset/split contracts. Both transfer directions are intended, subject to measured cost; do not launch another modality or architecture sweep.

Earlier provisional budget design, superseded by the [E004a absolute-track proposal](../experiments/E004a-head-label-budget/README.md): three reduced budgets plus 100% of the permitted target-training pool, provisionally 5%, 10%, 25%, 100%. **Exact budgets, repeated-draw/seed counts and training settings are TBD.** Check scenario counts and class support before accepting the smallest budget. The former complete-clip/scenario sampling proposal is superseded; E004a's recording-aware track selection remains TBD. Nest budgets within each draw and give methods the same labels. Repeat reduced-budget draws and distinguish draw variability from model-seed variability. Report unique groups, tracks and labeled timesteps, not percentages alone.

Count labels used for validation, early stopping, model/budget selection and acceptance-threshold calibration. Report any fixed development-label overhead separately and include it in total target-label access; do not claim tiny-label adaptation while hiding a large labeled validation pool. Disclose any GT-informed sampling. Source annotations are reused existing resources, not free total annotation effort. Benchmark label counts do not measure human hours saved. These details follow the [shared accounting safeguards](../experiments/README.md#low-shot-label-efficiency-and-human-effort).

The primary result is target performance versus target-label budget, with uncertainty across declared repeats and label savings at matched performance where supported by the curves. Retain negative transfer and cases where no saving is established. Final evaluation must be separate from tuning, with earlier E001 test inspection and target-informed validation development disclosed; a new protocol cannot erase previous access.

### Bounded practical evaluation

Start with a simple confidence-based acceptance rule and measure error versus coverage, including per-class retention and missing-observation cohorts. Select thresholds on permitted development data and assess them on separate evaluation data. Report observed accepted-label error and its uncertainty; a confidence threshold alone is not an error guarantee. The [selective-prediction review](literature/papers/selectivenet.md) supplies the precedent and limitations.

**Error tolerance, error weighting, acceptance unit, calibration/audit split and uncertainty method are TBD.** Timesteps are the proposed simplest starting unit; whole-track acceptance is not implied. Acceptance/review and audit labels count as additional effort. Coverage on benchmark GT is a practical proxy, not measured end-to-end human annotation savings. Keep this evaluation secondary to the label-efficiency comparison.

### Scope and stopping rules

Defer new encoders, further masking/regularization sweeps, map distillation and heterogeneous/multi-task supervision. Earlier proposals remain documented below; none is a required remaining deliverable. Prioritize decisive controls and confirmation of the central finding over improving the reference model.

If transfer does not reproducibly reduce target-label requirements, report the limitation and narrow the claim instead of searching unrelated architectures for a positive result. If it helps, confirm where and at what adaptation/compute cost. No numeric success threshold is frozen. The schedule below protects closure; this direction update authorizes no new training or final-test access. A dedicated experiment record will own the agreed protocol once settled, without renaming existing comparisons.

## Research questions

**Earlier framing, retained for context.** These were the broader motivating questions before the 2026-11-06 narrowing. Their hypotheses and limitations are retained; complementary supervision and a separate recoverability study are deferred, rather than accepted claims or current work requirements.

**RQ1: Given RGB, LiDAR, 2D/3D pedestrian tracks, and ego motion, which pedestrian behaviors can be reliably labeled offline, what does each modality contribute, and under which observation conditions do the labels become ambiguous?**

RQ1 characterizes empirical recoverability, rather than asking whether the data is sufficient. Moving/Stopped may be strongly observable from kinematics; Stopped/Waiting may need road geometry, orientation, barriers, traffic context or the complete future trajectory. Distant, occluded, short or 3D-only observations may make labels weakly identifiable. Poor classification alone cannot prove sensor insufficiency or intrinsic ambiguity: model, protocol and annotation failures remain alternatives.

The initial design started with [E001](../experiments/E001-kinematic-transfer/README.md): motion, added trajectory, added ego-relative interaction and a raw-state control, each with a framewise MLP and whole-track BiLSTM; E002 then added scene/LiDAR and RGB evidence. Class-wise performance and observation conditions remain relevant. A later comparison with human judgments from exactly the same evidence may help distinguish model limitations from ambiguity; it needs a predeclared protocol and is not conclusive by itself. Future observations are limited to the complete observed track, not unknown future behavior.

**RQ2: Can heterogeneous partial supervision across datasets be used to learn representations that improve cross-dataset pedestrian behavior labeling compared with single-dataset end-task training?**

RQ2 tests whether complementary supervision teaches a more transferable representation, rather than assuming that more datasets help. ROAD-Waymo supplies real action/location labels with partial verified Waymo correspondence; nuScenes offers another multimodal setting with motion attributes and scene/maps; ROAD or IDD-PeD may add visual action/context without corresponding 3D state; LOKI supplies a 3D-first behavior setting with missing RGB evidence. [Dataset notes](datasets/README.md) own release-specific evidence and limitations.

A shared representation with native heads where semantics differ remains a candidate. Partly separable factors (`z_motion / z_scene / z_crossing`) are a hypothesis, not a preferred architecture: [MulCPred](literature/papers/mulcpred.md) and [partial pedestrian multitask learning](literature/papers/detecting-32-attributes.md) already establish relevant precedents. Compare single-source behavior training with one justified addition, preserving partial-label masks and reporting conflict, shortcuts and negative transfer. Matched extra-observation/generic-objective controls are necessary to attribute a gain to complementary semantics. Factorization, source order and loss balancing remain open.

The earlier progression was **characterize recoverability → identify useful evidence → learn transferable representations from complementary supervision**. It motivated the initial studies; complementary supervision is now deferred. Higher F1 or cross-dataset evaluation alone is not a novelty claim; see the [literature comparison](literature/README.md).

Neither transfer direction is permanently primary (former Q18). E001 compares ROAD-Waymo ↔ LOKI and both within-dataset evaluations. Camera-visible-first versus 3D-track-first annotation is useful to study, but geography, sensors, scene structure, semantics and class frequencies also change. Directional asymmetry cannot isolate any one cause. Strict zero-shot and target-informed characterization are separate [access regimes](../experiments/README.md); disclose existing inspection and later target-informed changes. Excellent zero-shot performance is not required for useful label-efficiency results.

## Priorities and gates

1. Agree the focused contribution with the supervisor and freeze the [label-efficiency protocol](#proposed-comparisons-and-accounting): target-only control, adaptation depths, label accounting, repeated draws and evaluation access. Use E003b/E003c as full-label diagnostic evidence, not proof of savings. Measure the narrow pilot's cost before committing the run matrix; practical acceptance settings remain TBD.
2. Arrange separate backup storage for valuable runs (**TBD**). The frozen LOKI collection/setup are checksum-verified on `aalto` for both-dataset runs. [E001 populations, frozen clip splits and source normalization](../experiments/E001-kinematic-transfer/README.md#real-data-setup-evidence-2026-10-08) are implemented; clip/scenario independence is the accepted user assumption and needs no further approval/audit.
3. Preserve [ROAD's qualified association acceptance](../experiments/E001-kinematic-transfer/README.md#road-association-acceptance-2026-10-08): a full source/ID/context audit and purposive 33-track review, with inconclusive cases disclosed. This closes the E001 gate, without establishing population-wide visual matching accuracy.
4. Before a new representation, check native crop/local-cloud usability and its exact checkpoint exposure. [Utonia](literature/papers/utonia.md) supports missing color/normals but includes Waymo/nuScenes pretraining; [OmniVGGT](literature/papers/omnivggt.md) takes RGB with optional aligned depth/cameras, not RGB-free raw LiDAR. Known or unknown target/source-test exposure must be disclosed separately from source-only behavior training. [Dataset notes](datasets/README.md) retain physical timing, calibration and map/context unknowns; these are not reopened prerequisites for E001.

E001's protocol and data/association gates are accepted with recorded limitations. Training/evaluation, GPU acceptance and the E001/E001b/E001c five-seed comparisons are complete; [the joint report](../experiments/E001b-2d-bbox-contribution/results-review.md) retains their results and earlier budget deviations. Broader ontology, paired sensor projection, final models and auxiliary-source protocols remain provisional. E002a's eight controls and eight RGB repeats, E002b's 18 selected checkpoints, and E002c's eight additional RGB dropout attempts have source-validation results; three E002b LOKI LiDAR trainings remain interrupted at23 epochs. These development results do not establish held-out generalization or explain an RGB shortcut.

## Tentative experiment direction

**Historical progression; superseded for remaining-work priorities by the [2026-11-06 direction](#primary-question-and-practical-endpoint).** The October literature review motivated one established multimodal reference, with a bidirectional Transformer chosen by the user rather than an architecture search. E002a owns that pilot; BiLSTM remains the historical reference. E003a's agreed November masking follow-up is complete. Retrieval and complementary supervision are deferred; the table preserves existing comparison ownership, not a new execution plan.

| Comparison | Question / initial design |
|---|---|
| [E001](../experiments/E001-kinematic-transfer/README.md) — agreed baseline | Four kinematic feature sets × MLP/BiLSTM, within each dataset and in both transfer directions. |
| [E002 — multimodal working reference](../experiments/E002-multimodal-reference/README.md) | Direction overview. [E002a](../experiments/E002a-feature-feasibility/README.md) owns the first pilot and RGB seed repeat; [E002b](../experiments/E002b-normalization-capacity/README.md) owns the LayerNorm/capacity comparison; [E002c](../experiments/E002c-rgb-regularization/README.md) owns the RGB dropout diagnostics; [E002d](../experiments/E002d-rgb-lidar-complementarity/README.md) owns the bounded fusion comparison. Adding a modality includes availability; Utonia remains deferred. |
| E003 — incomplete-observation generalization, agreed2026-11-03 | [E003a structured masking](../experiments/E003a-structured-observation-masking/README.md): vary branch subsets and temporal persistence, with input-only severity checks and bounded resampling. The first sampler, reference and diagnostic policy are fixed in E003a; two seed0 comparisons and final evaluations are complete; natural transfer does not consistently improve. The unused scene-retrieval placeholder is deferred, not an implemented comparison. |
| [E003b — target-head adaptation](../experiments/E003b-target-head-adaptation/README.md#results) | Four seed0 frozen-body adaptations complete. Target-trained heads recover substantial F1, but masking has no consistent adaptability advantage; two runs hit budget. Original source normalization throughout; full target-label access, tests closed. |
| [E003c — source-head and temporal fine-tuning](../experiments/E003c-temporal-adaptation/README.md#full-source-initialized-results-2026-11-06) | Two seed0 ROAD→LOKI runs complete from original E002d weights. Temporal-head raises selected F1 by4.27pp but selected CE is slightly higher than head-only, with a large train/validation gap. Full target labels/validation selection; tests closed. |
| Former E004 reservation — complementary supervision, unexecuted | Earlier proposal: fixed inference representation/initialization, source behavior training, +one source with a generic objective, +the same observations with native semantic supervision. nuScenes remains an unselected candidate, subject to usable semantics/observations and checkpoint-exposure controls. |

E002/E003 retain their recorded ownership. On2026-11-12, the user reassigned the unused E004 reservation to [label efficiency](../experiments/E004-label-efficiency/README.md); E002a owns the first behavior pilot and feasibility evidence, E002b the normalization/capacity follow-up, E002c the completed targeted dropout check, and E002d the completed four-run source-validation fusion pilot. Their source-validation results do not authorize a broader seed/architecture search; the bounded shared-preparation measurements do not establish full-epoch runtime for future models. E001's accepted settings and past results remain unchanged. Retain within-dataset and bidirectional transfer where semantics permit; define preprocessing, availability, exposure, objectives, budgets and seeds before execution. The [experiment index](../experiments/README.md) links the E002 comparisons; E003a owns the masking comparison; E003b and E003c own their distinct target-label adaptation comparisons and initialization rules; E004 and E004a own the new label-efficiency protocols; complementary supervision remains deferred. The [closest-work comparison](literature/offline-labeling-research-direction.md#closest-work-comparison) identifies useful adaptations and their protocol differences.

Hold the temporal backbone fixed across modalities within each E002 configuration. E002b explicitly varies capacity between its declared configurations; do not attribute that contrast to modality alone. Hold the model fixed in E003a; hold the temporal backbone fixed if the deferred retrieval mechanism is revisited, and inference representation/initialization fixed in any deferred complementary-supervision comparison. Keep populations/GT comparable, including missing target-RGB tracks, and report class/condition support. For a mechanism comparison, give every offline control the same full observations and frozen spatial features; match a pooled-summary/capacity control. Auxiliary labels are supervision, not invented behavior GT or extra inference inputs. Preserve source-only selection, qualify external pretraining and disclose target-informed changes under the [shared safeguards](../experiments/README.md).

The literature review alone authorizes no preparation or training; earlier execution and results stay in their owners. Before a new increment, agree its data flow/acceptance and verify the narrow native/checkpoint gates. The earlier complementary-supervision RQ remains unresolved and deferred. Avoid an architecture × encoder × source search; repeat only central comparisons and retain failures.

### Possible follow-up branches

Earlier conditional branches, retained for context and deferred under the current scope:

| Finding | Possible follow-up |
|---|---|
| Modalities help within datasets but hurt transfer | One missing-modality or regularization comparison. |
| Additional supervision hurts | One auxiliary-loss or source-sampling diagnostic. |
| Stopped/Waiting remains difficult across models | Focused, blinded human judgments from the same evidence; not automatic replacement GT or proof of intrinsic ambiguity. |

If results are consistent, prioritize repeat runs and validation. Cut optional follow-ups first if the schedule slips; revise infeasible data/source plans explicitly rather than searching for a positive score.

## Broader hypotheses and unresolved direction

The [2026-10-13 review](literature/offline-labeling-research-direction.md#strongest-contribution-candidates) ranks empirical/benchmark evidence first, a conditional complete-track retrieval mechanism second and complementary semantic supervision third. None is established novelty. Empirical findings and advisor alignment still determine the contribution (former Q9). The hypotheses below remain possibilities, not extra required deliverables; E001 is diagnostic, not the final method.

A separate [static-map feature-distillation proposal](static-map-feature-distillation.md) records a possible frozen LiDAR branch: clean a recording-level static map, cache its features, and distill a frame-specific update from Utonia features before behavior training. Map quality, teacher suitability and downstream value are unverified; this is not a selected experiment.

| Provisional hypothesis | Evidence needed before adoption |
|---|---|
| H1: heterogeneous real sources improve transfer | Single-source versus the first feasible addition; further ROAD/IDD-PeD inclusion and order remain open (Q15) |
| H2: native supervision heads support a shared representation | Audit incompatible taxonomies/missing labels; compare without a forced universal mapping |
| H3: 3D road/scene understanding adds value | Kinematics versus scene evidence for an identified road-relation failure |
| H4: paired multimodal evidence contributes under incomplete observations | Matched RGB-visible/3D-only populations and validated pairing; inference versus privileged-training use remains open (Q7) |
| H5: pretraining saves target annotations | Pretrained versus scratch at exactly equal target-label budgets and selection access |
| H6: source additions can hurt | Keep negative source/task ablations and report exposure/compute |

If justified, candidate flow is verified native observations → kinematic/visual/3D-scene representations → fusion if useful → offline temporal representation → native supervision/target heads → dense states → later uncertainty/review/export. Derived pose, pedestrian-centered clouds, bbox/orientation, road-relative features, barriers/accessibility and ego/maps remain alternatives to the initial crop/BEV candidates; the study contract does not require every model to consume every modality. Recurrence, temporal convolutions and ASFormer-like encoders/chunking are established alternatives; no temporal family is mandatory.

For justified multi-source work, start with ordinary joint training, dataset-balanced sampling, native-label loss masks and explicit missing modalities; balancing/loss weights remain open. Do not assume a sequential curriculum retains knowledge. Paired dropout, consistency or teacher/student distillation need a demonstrated 3D-only benefit; complementary embeddings need not be identical. Gradient-similarity diagnostics, PCGrad, GradNorm, CAGrad or task/source adapters require observed conflict and failure of simpler changes (Q16).

[Motion-representation evidence](literature/transferable-motion-representations.md) motivates separating temporal setup from domain shift and, after E001 if justified, testing auxiliary motion/scene supervision with frozen-encoder behavior probes before more complex adaptation. These are candidate comparisons, not selected models.

Sensor stress tests require a diagnosed shift: LiDAR ring/beam subsampling, angular/range sparsification, point dropout, FOV/noise/sweep/intensity changes; RGB resolution/blur/crop/lighting/weather/FOV perturbations for observed shortcuts. Canonical coordinates and verified road-relative quantities may reduce sensor dependence. Do not assume multimodal fusion is necessary.

Confidence, calibration, abstention, selective acceptance, independent audit and human effort remain conditional after error analysis (Q10). Unlabeled-target adaptation would be a separate future regime, excluded from strict zero-shot. [PedSynth++ investigation](archive/2026-10-01-synthetic-supervision.md) preserves the demoted rich-synthetic label-efficiency hypothesis; future synthetic controlled road/scene supervision, rare cases or sensor stress tests need a measured gap. No new CARLA FSM is planned. EMT is background (former Q11); ECP2.0 is a possible later application, not a traineeship dependency.

## Schedule

The traineeship ends **17 December 2026** (`2026-12-17`). The remaining-work plan was outlined on 2026-11-06; detailed run costs and protocol remain provisional. Write up each comparison as it finishes. Later paper writing may continue, but required scientific evidence should not depend on post-internship availability.

| Window | Work / gate |
|---|---|
| 6–10 October — completed | E001/E001b native/runner gates, user-run five-seed sweeps and joint results review |
| 13–23 October | Literature-based direction agreement; development error/semantic review and narrow representation/exposure feasibility gates |
| 26 October–6 November — completed foundation | E002 multimodal/regularization comparisons; E003a masking and E003b/E003c adaptation diagnostics |
| 6–13 November | Supervisor alignment; freeze focused question, controls, label budgets/accounting and evaluation access; small runtime/feasibility pilot |
| 16–27 November | Central target-only/adaptation label-budget comparisons and repeated draws; both transfer directions if feasible; cut peripheral comparisons first |
| 30 November–4 December | Essential controls/repeats, final evaluation and bounded error–coverage analysis; consolidate conclusions and freeze experimental scope |
| 7–17 December | Protected closure and buffer: interpretation, report, figures, reproducibility, documentation, handover and presentation |

Scale claims to evidence and preserve the buffer. Label efficiency is now the primary study; acceptance coverage is a bounded secondary evaluation. Additional sources, encoder changes, synthetic generation and ECP2.0 deployment remain deferred. Narrow scope and claims explicitly if core work cannot fit; do not plan required work beyond the traineeship.
