# A Vision-and-Knowledge Enhanced Large Language Model for Generalizable Pedestrian Crossing Behavior Inference

Pu, Xie, Yang and Zhai, January 2026 preprint. Reviewed **2026-11-09**: full [manuscript](https://arxiv.org/pdf/2601.00694) and [version record](https://arxiv.org/abs/2601.00694). Table 7 visually checked; no reproduction. A useful warning against judging task equivalence from the title/abstract.

## Actual task and access

The binary label is **intersection versus mid-block crossing location**, not crossing/non-crossing or per-frame behavior state. Inputs are manually recorded pedestrian/infrastructure attributes, LLaVA descriptions of site-level satellite imagery, and behavioral-prior prompts. A LoRA-adapted LLaMA-2 model is evaluated on 687 observations across 35 reported sites. [Paper, §§3–4](https://arxiv.org/pdf/2601.00694).

Cross-site Table 7 reports balanced accuracy 66.9% without prompt examples and 72.2% with five validation examples. Those examples are **in-context demonstrations**, not five-sample gradient fine-tuning. The split also uses 455 training and 102 validation observations, so “five examples” is not total label access. [Paper, §5.3/Table 7](https://arxiv.org/pdf/2601.00694).

## Reliability and relevance

The cross-site description lists 22+5+5 sites despite claiming 35; this discrepancy remains unresolved. Code/data release, the reported variance procedure and independence of behavioral-prior construction from evaluated sites were not verified. Do not turn its reported generalization or reasoning language into an established mechanism claim.

This is relevant to few-example pedestrian adaptation broadly, but is a weaker methodological neighbor than its title suggests. It neither solves our given-track dense labeling task nor supplies a cheap matched baseline for it. It reinforces the need to distinguish in-context shots, gradient-training labels and model-selection labels. No LLM branch is motivated by this screen. [Focused comparison](../label-efficient-transfer.md).
