# Label-efficient transfer for offline pedestrian labeling

Focused update **2026-11-09**, following the [agreed direction](../research.md#primary-question-and-practical-endpoint). This supplements the [earlier task/architecture review](offline-labeling-research-direction.md); it does not replace that review or establish exhaustive novelty. Eight new paper notes cover the closest useful transfer neighbors and two misleading keyword matches. Existing [automatic-labeling](papers/minimizing-human-labeling.md) and [selective-prediction](papers/selectivenet.md) reviews remain relevant. No experiments were launched or results changed.

## Decision

**Keep the label-efficiency study as the next bounded comparison. Position it as an empirical investigation of source behavior supervision and adaptation depth, not a new transfer-learning method.** The broad ingredients already exist. A few-label improvement alone will not establish publication novelty.

The scientifically useful hypothesis is that **the benefit of source behavior training and the components needing adaptation depend on the target-label budget**. Head-only adaptation may suffice in one regime; deeper adaptation may help, saturate or overfit in another. These are hypotheses, not expected outcomes. The study must be able to find no benefit or negative transfer.

The current E003b/E003c full-label recovery motivates this comparison but does not answer it. Nor does a similar source score and adapted target score measure transfer quality. Compare methods on the same target population and label access.

## Closest work and protocol differences

| Work | What already overlaps | Access / task boundary | Use here |
|---|---|---|---|
| [TAMT, CVPR 2025](papers/tamt.md) | Source-pretrained video models and temporal adaptation | Novel-class clip episodes; supervised target-base tuning precedes the reported support-shot budget | Closest temporal-adaptation precedent; do not treat its headline shots as total target-label cost |
| [CDFSL-V, ICCV 2023](papers/cdfsl-v.md) | Cross-domain video representations and few-label heads | Uses unlabeled target training data before novel-class support episodes | Distinguish source behavior transfer from additional target-observation adaptation |
| [MMF-TAS, ICCV 2025](papers/mmf-tas.md) | Dense offline labeling, multimodal few-example support and dataset transfer | Video/text procedural tasks with novel-task episodes, not fixed pedestrian-state budgets | Dense multimodal transfer is not new; useful support/prototype and annotation-boundary references |
| [SSTDA, CVPR 2020](papers/sstda.md) | Temporal domain adaptation and annotation reduction | Subject-held-out action segmentation; evaluated target videos are used unlabeled; reduction counts source frame labels | Strong precedent, different access and sampling unit; no automatic adversarial-training requirement |
| [LP / FT / LP-FT, ICLR 2022](papers/lp-ft.md) | Frozen head fitting versus deeper adaptation and initialization | Image classification; OOD tests differ from the adaptation distribution | Existing-method baseline logic; its OOD explanation does not diagnose our target-held-out results |
| [Cross-dataset crossing, 2022](papers/cross-dataset-crossing.md) | Empirical pedestrian transfer failures and calibration | Short-history binary prediction, without our matched target-label curves | Closest pedestrian empirical positioning; cross-dataset failure itself is already known |
| [PedX-LLM, 2026 preprint](papers/pedx-llm.md) | Few-example pedestrian inference across sites | Crossing **location choice**, manual attributes/site imagery, in-context examples | Screened neighbor; not dense crossing-state labeling or five-label gradient adaptation |
| [EfficientPIE, IJCAI 2025](papers/efficientpie.md) | Pedestrian prediction and small per-stage sample fractions | Incremental stages consume additional samples | A per-stage fraction is not total annotation savings; not a mandatory baseline |

The existing [Riaz et al. review](papers/minimizing-human-labeling.md) is closer to the automatic-annotation motivation: it uses synthetic labels, unlabeled real tracks and labeled real validation. Its access is different from supervised target adaptation; generated-label evaluation matters. Reliability and rejection are also established [prior art](papers/selectivenet.md), not a new method merely because applied to these models.

## What a defensible contribution could be

**Plausible empirical gap:** under dense full-track labeling with naturally missing RGB/LiDAR observations, establish whether source behavior supervision reduces the labels needed by a new dataset, how adaptation depth interacts with label budget, and which behaviors/observation cohorts benefit. The four projected output names do not certify identical native semantics. Two transfer directions provide an asymmetry study, not broad domain-generalization evidence.

**Potential benchmark contribution:** a reproducible given-track protocol, explicit source/target access, recording-based label draws and complete label accounting. This matters if it exposes a substantive difference in conclusions; transparent accounting alone is not a novel algorithm.

**Practical endpoint:** accepted-label error versus automatic coverage as target annotation increases. State the acceptance/error unit, class retention and audit effort. Benchmark label counts are not measured human hours, and confidence thresholds do not guarantee error under shift.

Already established: source pretraining, frozen linear probes, partial fine-tuning, temporal adapters, LP-FT, dense offline action segmentation, prototype matching and risk–coverage plots. A new combination, a new dataset pair or a high fraction of full-label F1 is insufficient by itself. An empirical paper needs a useful, reproducible finding and meaningful comparisons; publication strength remains conditional.

## Minimal decisive comparison

Retain the proposed three arms: **target-only task-network training; source body + target head; source initialization + temporal/head adaptation**. Keep DINO/D-DITR initialization and inference inputs fixed. Target-only means no source **behavior** training, not no external pretraining. Its task-specific readouts/fusion/temporal layers must be trained from their declared target-only initialization; feeding it source-trained fusion/temporal embeddings would invalidate that control. Frozen external-encoder caches can be shared.

Before committing the matrix, fix:

1. **Labels and draws.** Paired, nested complete-clip/scenario subsets; report actual groups, tracks, labeled timesteps/duration and class support. Preserve rare-class omissions rather than secretly consulting labels outside the budget. Repeat subset draws; separate their variation from optimization-seed variation.
2. **All target access.** Count fitting, validation/stopping, tuning, subset selection and threshold-calibration labels. Report fixed development overhead and total annotation access. Declare unlabeled target use and inherited checkpoint exposure separately. Support episodes are not unique-label cost across deployment.
3. **Initialization and normalization.** Fresh versus retained source head, dropout, trainable blocks, normalization fitting data and tuning allowance must be explicit. E003b fresh heads and E003c retained heads are distinct historical comparisons, not interchangeable adaptation-depth controls. If policies differ, report a system comparison rather than attributing everything to initialization.
4. **Endpoints.** Plot target track-weighted macro-F1 against label counts, with paired uncertainty. Compare at the same budget and at matched attainable F1. Use full-label target-only and per-method full-label endpoints as references, not theoretical upper bounds. State when no saving is supported. Existing per-class, natural-availability and near-transition **state** diagnostics can qualify gains without inventing event metrics.

Start with a small and an intermediate budget to check whether transfer beats a credible target-only control and whether the comparison fits the remaining compute. Exact percentages, draws/seeds and schedules remain **TBD** in the research owner. This is a feasibility gate, not permission to select favorable draws or final test outcomes. Full experiments need a dedicated record before execution. Prior E001 test inspection and target-informed development remain disclosed.

## Cheap optional checks, not another search

If interpreting **why head recovery occurs**, class-bias-only logit adjustment is a cheap restricted control: can changed class decision thresholds explain the recovery? Success would weaken a feature-reorientation explanation; failure would not prove annotation mismatch. It is not required to draw the primary learning curve.

If direct temporal fine-tuning loses at small budgets, [LP-then-fine-tuning](papers/lp-ft.md) is an established initialization control before claiming a structural temporal limitation. Test only at a decisive budget if motivated, with matched label/tuning access. Neither control is an agreed extra experiment family. Do not implement TAMT's target-base tuning or CDFSL-V/SSTDA target access without changing the declared regime.

## Stop and interpretation rules

- Consistent label savings: confirm the central result and its supported classes/cohorts before changing encoders.
- Head-only matches temporal adaptation: report that deeper adaptation is unnecessary in that measured regime.
- Deeper adaptation helps only at larger budgets, or harms a class: retain the interaction and trade-off instead of selecting a universal winner.
- No reproducible advantage over target-only training: narrow the claim; do not call full-label recovery proof of annotation efficiency or start an unrelated model search.

The [remaining schedule](../research.md#schedule) stays appropriate. Existing encoders/readouts are adequate to test this question; the review does not authorize DINO/PTv3 modifications or imply that their representations are optimal.

## Verification limits and access

Downloaded primary sources and SHA256 records are retained under ignored `outputs/inspection/literature/20261109-transfer/` ([manifest](../../outputs/inspection/literature/20261109-transfer/sources.json)); portable links remain in each note. Primary full texts were available for all selected papers; no user download is currently needed. TAMT/CDFSL-V and MMF-TAS supplements and relevant official repository documentation were checked; exact reading scope is in each note. Selected result tables were visually checked. No implementations, weights, numerical results, guarantees or annotation-time savings were reproduced. The search was focused through 2026, not exhaustive; semantic-equivalent pedestrian work may still exist. Resolve the closest baseline/claim with the supervisor before promising publication. Earlier architecture/research choices remain historical evidence, not obligations.
