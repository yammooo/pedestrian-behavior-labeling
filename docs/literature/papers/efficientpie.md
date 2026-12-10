# EfficientPIE: Real-Time Prediction on Pedestrian Crossing Intention with Sole Observation

Qu et al., IJCAI 2025, pp.1793–1801. Screened **2026-11-09** using the full [proceedings PDF](https://www.ijcai.org/proceedings/2025/0200.pdf) and [publisher full-text record](https://ijcai.org/proceedings/2025/200). No reproduction or official-code audit.

## Why it appeared in this search

Single-observation crossing-intention prediction uses pedestrian/surrounding visual information, an efficient convolutional model, incremental learning and progressive perturbation. It evaluates PIE/JAAD and reports inference efficiency. Section 3.4 starts training with 1/15 of the samples and then incrementally learns from the remaining 14/15. [Paper, §§3.3–3.5](https://www.ijcai.org/proceedings/2025/0200.pdf).

**That fraction is not evidence of reaching a fixed quality with only 1/15 of the unique labels.** The later samples are used too. It does not establish source-trained, fixed-four-state, full-track target-label savings against target-only controls.

## Project use

Keep as a screened prediction/efficiency neighbor, not a mandatory adaptation baseline. It illustrates why per-training-stage sample counts must not be confused with total annotation budgets. A faster single-frame crossing predictor also cannot justify removing temporal context from dense current-state labeling. No model change follows from this screen. [Focused comparison](../label-efficient-transfer.md).
