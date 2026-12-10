# Multi-Modal Few-Shot Temporal Action Segmentation

Lu and Elhamifar, ICCV 2025, pp. 14106–14116. Reviewed **2026-11-09**: full [paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Lu_Multi-Modal_Few-Shot_Temporal_Action_Segmentation_ICCV_2025_paper.pdf), [supplement](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Lu_Multi-Modal_Few-Shot_Temporal_ICCV_2025_supplemental.pdf) and [official README](https://github.com/ZijiaLewisLu/ICCV2025-MMF-TAS). Main Tables 2–3 visually checked; no reproduction.

## Task, access and mechanism

Dense offline action segmentation of procedural videos. Base/novel **tasks** are disjoint: CrossTask uses 12/6 and COIN 120/60. A K-way V-shot episode supplies V frame-labeled support videos per task and an unlabeled query video. PGNet constructs action-relation graphs/prototypes, matches query frames and fuses separate visual/text predictions. Its modalities are **video and action-name text**, not RGB/LiDAR. Query features participate in prototype construction. [Paper, §§3–4](https://openaccess.thecvf.com/content/ICCV2025/papers/Lu_Multi-Modal_Few-Shot_Temporal_Action_Segmentation_ICCV_2025_paper.pdf).

COIN→CrossTask 5-way 3-shot Table 3 reports Edit 41.5 and segment F1@50=12.4; CrossTask-trained PGNet gives 34.7/17.5 respectively. A better sequence-order score does not mean better boundaries. These metrics differ from our track-weighted class F1. [Paper, Table 3](https://openaccess.thecvf.com/content/ICCV2025/papers/Lu_Multi-Modal_Few-Shot_Temporal_Action_Segmentation_ICCV_2025_paper.pdf).

The supplement uses ProceduralVRL pretrained on HowTo100M, reports checking test-video overlap, and adds temporal side tuning. It compares 1/3/5 support videos and weak supervision with one labeled frame per action instance. Code and weight links are published; downloads/runtime and exact evaluation-repeat uncertainty were not verified. [Supplement, §§1, 4–5](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Lu_Multi-Modal_Few-Shot_Temporal_ICCV_2025_supplemental.pdf).

## Relevance and limits for us

This defeats any general claim that few-example dense multimodal temporal labeling or cross-dataset segmentation is new. It also motivates separately inspecting boundary/annotation effects without diagnosing them from head recovery alone.

Our proposed comparison concerns fixed four-state given-track labels, source behavior initialization and total target-label budgets. PGNet instead learns support-conditioned recognition of novel procedural tasks. A shot counts an entire labeled support video; it is not a fraction of a fixed training pool. Reimplementing its graph/text system would not be a fair small control. A simple frozen-feature prototype classifier is a possible cheap diagnostic, not a reproduction of PGNet and not yet selected. [Focused comparison](../label-efficient-transfer.md).
