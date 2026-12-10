# Action Segmentation with Joint Self-Supervised Temporal Domain Adaptation

Chen, Li, Bao, AlRegib and Kira, CVPR 2020, pp.9454–9463. Reviewed **2026-11-09**: full [paper and appended supplement](https://arxiv.org/pdf/2003.02824), [proceedings record](https://openaccess.thecvf.com/content_CVPR_2020/html/Chen_Action_Segmentation_With_Joint_Self-Supervised_Temporal_Domain_Adaptation_CVPR_2020_paper.html) and [official README](https://github.com/cmhungsteve/SSTDA). Supplement Table 8 visually checked; no reproduction.

## Task and actual label-saving contract

Dense action segmentation uses I3D features and MS-TCN, with local frame-domain and shuffled-segment domain discrimination through gradient reversal, plus attentive entropy. GTEA/50Salads/Breakfast use subject-held-out splits. Labeled training subjects are the source; the **evaluation/validation subjects are available unlabeled during training**, explicitly transductive. This is not source-only transfer between separately collected datasets. [Paper, §§3–4](https://arxiv.org/pdf/2003.02824).

The 65% claim reduces **source frame labels by uniform sampling**, not complete target scenarios. Table 8 gives 50Salads F1@25=75.0 with 65% labels versus 73.4 for fully labeled source-only MS-TCN; GTEA 65% gives 82.6 versus 83.6. Savings are metric/dataset dependent, not uniform superiority. [Supplement, “Less Training Labeled Data,” Table 8](https://arxiv.org/pdf/2003.02824).

The implementation publishes feature-data links and split scripts; it targets Python 3.7/PyTorch 1.1-era dependencies. No checkpoint execution, feature-pretraining recording audit or independent label-budget repeats were verified. [Official code](https://github.com/cmhungsteve/SSTDA).

## Relevance and limits for us

Temporal domain adaptation and reduced-label dense recognition are established. The useful lesson is to specify what a percentage counts and what unlabeled target access is allowed. Uniformly withholding correlated frame labels can be much easier than withholding complete recording annotations.

Using our target test observations during representation adaptation would change the access regime. SSTDA is a related-work reference, not an automatic baseline to add to the current bounded study. Its segment-overlap F1 is not our four-class track-weighted macro-F1. Any later adversarial comparison would need matched target-observation access and evidence that it addresses a diagnosed failure. [Focused comparison](../label-efficient-transfer.md).
