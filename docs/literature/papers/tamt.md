# TAMT: Temporal-Aware Model Tuning for Cross-Domain Few-Shot Action Recognition

Wang et al., CVPR 2025. Reviewed **2026-11-09**: [full paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_TAMT_Temporal-Aware_Model_Tuning_for_Cross-Domain_Few-Shot_Action_Recognition_CVPR_2025_paper.pdf), §§3–4/Table 1; [supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Wang_TAMT_Temporal-Aware_Model_CVPR_2025_supplemental.pdf); [official code/checkpoint links](https://github.com/TJU-YDragonW/TAMT). No reproduction.

## Protocol and reported evidence

RGB clip classification uses VideoMAE ViT-S, 16 frames, 112×112. Source/target action classes are disjoint; overlapping Kinetics classes are removed. Source training is 400-epoch reconstruction then 140-epoch supervised learning. Target adaptation freezes the encoder and trains temporal adapters/global temporal-moment features for 40 epochs on **labeled target base classes**. Evaluation uses disjoint novel classes with 5-way support/query episodes. The 1/5-shot headline excludes those target-base labels. The paper averages 10,000 evaluation episodes, not independent training repeats; seed variation/confidence intervals and complete target-label cost are not reported. [Paper, §§3–4](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_TAMT_Temporal-Aware_Model_Tuning_for_Cross-Domain_Few-Shot_Action_Recognition_CVPR_2025_paper.pdf).

Kinetics-400→HMDB/SSV2/Diving48/UCF/RareAct 5-shot mean accuracy is 68.37%; TAMT* uses 224×224 and reports 72.31%, a different setting. Supplement Table S5 adds 20-shot evaluation. Repository training code/checkpoint links exist; runtime/downloads were not tested. [Supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Wang_TAMT_Temporal-Aware_Model_CVPR_2025_supplemental.pdf); [code](https://github.com/TJU-YDragonW/TAMT).

## Relevance and limits for us

Temporal adaptation is a close established precedent. However, our question concerns dense given-track labeling with four projected behavior classes, not novel-category clip episodes. Its advertised shot count cannot be compared directly with a percentage of our entire target-label allowance.

Borrowing the adapter idea would not establish methodological novelty or provide an automatically matched baseline. Count every target fitting/selection label, keep additional target-data access explicit, and first compare ordinary head versus temporal adaptation against target-only task-network training. Many test episodes do not substitute for repeated target-label draws in our study. [Focused comparison](../label-efficient-transfer.md).
