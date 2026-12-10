# PedFormer

Rasouli and Kotseruba, ICRA 2023. Reviewed 2026-11-27. [Author manuscript](https://arxiv.org/abs/2210.07886) · [DOI](https://doi.org/10.1109/ICRA48891.2023.10161318).

## Task and evidence

Predicts future image-space pedestrian boxes and a binary crossing action from supplied track observations. Inputs include box history, ego motion and a semantic scene embedding derived from RGB. Motion-conditioned attention summarizes scene patches, pairwise cross-modal attention combines the streams, and task-specific and shared gated paths decode the outputs. PIE and JAAD evaluation reports a 0.5-second observation and 1-second prediction setting. There are no raw LiDAR point inputs in this setup. [Paper, §§III–IV](https://arxiv.org/pdf/2210.07886).

Table I reports binary F1 of 0.87 on PIE and 0.54 on JAAD, against BiPed's 0.85 and 0.60. JAAD precision rises from 0.52 to 0.65 in that comparison. The fusion ablations in Table II primarily measure trajectory localization. They support that use of cross-modal attention and do not isolate a gain in pedestrian-state F1 or transfer. [Paper, Tables I–II](https://arxiv.org/pdf/2210.07886#page=5).

## Connection to our work

Prior art for using motion to query spatial scene features instead of relying only on independent summaries, and for auxiliary trajectory supervision. That informs any future comparison of target-conditioned spatial summaries with our learned-query readouts. Its gates control how tasks share representations. Missing-sensor behavior and the value of later real observations in dense offline labeling remain separate questions. See also [BiPed](biped.md) and [CrossFeat](crossfeat.md).
