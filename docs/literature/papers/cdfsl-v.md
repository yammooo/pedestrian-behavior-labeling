# CDFSL-V: Cross-Domain Few-Shot Learning for Videos

Samarasinghe et al., ICCV 2023. Reviewed **2026-11-09**: [full paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Samarasinghe_CDFSL-V_Cross-Domain_Few-Shot_Learning_for_Videos_ICCV_2023_paper.pdf), §§3–4/Tables 1–2; [supplement](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Samarasinghe_CDFSL-V_Cross-Domain_Few-Shot_ICCV_2023_supplemental.pdf); [official implementation](https://github.com/Sarinda251/CDFSL-V). No reproduction.

## Protocol and reported evidence

VideoMAE ViT-S classifies 16-frame 112×112 RGB clips. Kinetics-100/400 sources transfer to UCF101, HMDB51, SSV2, Diving48, RareAct with disjoint source/target classes and overlap removal where applicable. **Unlabeled source and target training splits** enter 400-epoch self-supervised pretraining, followed by a 200-epoch source-supervised/target pseudo-label-consistency curriculum. Logistic regression then fits novel-class target support; queries score 5-way episodes. Thus few support labels follow extensive target-observation adaptation. [Paper, §§3–4](https://openaccess.thecvf.com/content/ICCV2023/papers/Samarasinghe_CDFSL-V_Cross-Domain_Few-Shot_Learning_for_Videos_ICCV_2023_paper.pdf).

Kinetics-400 5-shot mean accuracy is 47.24%. Kinetics-100 supplementary 1/20-shot means are 19.31%/31.17%; these are different settings. Evaluation episode counts, seed repeats, uncertainty and additional target-label selection are not itemized. Official training/evaluation code exists; checkpoint execution was not tested. [Supplement, Tables 1, 3–4](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Samarasinghe_CDFSL-V_Cross-Domain_Few-Shot_ICCV_2023_supplemental.pdf); [code](https://github.com/Sarinda251/CDFSL-V).

## Relevance and limits for us

This is related representation/transfer work, but not source-only representation learning followed solely by the budgeted target labels. Its unlabeled target-training access must be separated from any exposure of evaluated query observations; this note does not assert those queries were used for training.

The novel-class clip task also differs from dense labeling of our four projected states with natural sensor missingness. A support-set linear classifier is a useful simple control already present in our direction. Importing the target-unlabeled stages would change our access regime and computational scope; the headline support count would not describe the full procedure. Record both labels and unlabeled observations before interpreting annotation savings. [Focused comparison](../label-efficient-transfer.md).
