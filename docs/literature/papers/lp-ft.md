# Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution

Kumar, Raghunathan, Jones, Ma and Liang, ICLR 2022. Reviewed **2026-11-09**: [full manuscript, including experimental appendix](https://arxiv.org/pdf/2202.10054), [conference PDF](https://openreview.net/pdf?id=UYneFzXSJWh) and [official repository](https://github.com/AnanyaKumar/transfer_learning). Table 2 visually checked; OpenReview browser access was blocked but arXiv full text was available. No reproduction or full proof audit.

## Comparison and evidence

Image classification compares frozen-feature linear probing (LP), full fine-tuning (FT), and LP followed by FT (LP-FT), starting from pretrained MoCo/CLIP models. Adaptation uses one labeled distribution; testing includes that distribution and a separate OOD distribution. Main selection uses ID validation. Across ten shifts, average OOD accuracy is 66.2 LP, 59.3 FT and 68.9 LP-FT. Most experiments use three seeds; ImageNet has a different, single-run protocol. [Paper, §§4.1–4.2, Tables 1–2](https://arxiv.org/pdf/2202.10054).

The theory concerns two-layer linear regression under specified feature/shift conditions. It does not prove that head adaptation is universally preferable. The official implementation provides cached-feature logistic regression and LP-FT paths, and distinguishes ordinary versus OOD-oracle selection. [Code README](https://github.com/AnanyaKumar/transfer_learning).

## Relevance and limits for us

Head-only versus deeper adaptation and head-first initialization are established baselines, not methodological novelty. A low-cost LP→temporal/head continuation could test whether initialization weakens our direct temporal-adaptation baseline. It remains a proposed control, not an agreed extra run family; match labels, selection and compute if used.

Crucially, our labeled-target adaptation evaluated on a target held-out split is **within the adaptation distribution**. It is not automatically the paper's post-adaptation OOD test. Their feature-distortion explanation cannot be imported as the cause of our source→target gap or ordinary overfitting. Source-head continuation in E003c also differs from replacing the head randomly. Fix this choice before interpreting adaptation depth. [Focused comparison](../label-efficient-transfer.md).
