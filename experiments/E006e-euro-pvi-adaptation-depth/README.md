# E006e — Euro-PVI adaptation depth

Does adapting the temporal model or LiDAR readout alongside the classifier improve selective labeling on Euro-PVI, and does the gain depend on the starting checkpoint? [E006c](../E006c-euro-pvi-head-adaptation/README.md) found that adapting the LiDAR readout improved the LOKI checkpoint. This comparison repeats the test with matched recipes and includes ROAD.

| Starting checkpoint | Trainable components |
|---|---|
| ROAD epoch 11, minimum source validation CE | Head only, head + temporal, head + LiDAR readout |
| LOKI epoch 14, original source-selected checkpoint | Head only, head + temporal, head + LiDAR readout |

Compare adaptation depths within each fixed source checkpoint. The source checkpoints were selected by different rules, which qualifies comparisons between their absolute scores.

Head-only updates the linear classifier (516 parameters). Head + temporal also updates the BiLSTM, its projection and the final LayerNorm (199,044 parameters). Head + LiDAR also updates the LiDAR projections, spatial attention and branch normalization (238,148 parameters). Disable dropout in all arms. Reuse the frozen features before the trainable blocks for the head-only and temporal arms.

Use AdamW at `3e-4` with weight decay `1e-4` and global gradient clipping at `1.0`. Shuffle the same complete tracks with seed 0. Use up to 64 tracks per optimizer update, retaining the final partial batch. The LiDAR arm accumulates gradients over two-track CUDA microbatches. The head-only and temporal arms fit on CPU from compact frozen features.

Use the five saved E006c 100-track draws for all six conditions, for 30 fits plus two original-head anchors. Run 1,100 updates for each fit and check development at updates 0, 1, 5, 10, 25, 50, 100 and every 100 through the cap. This covers the archived 100-track head minima on both sources. Select the lowest track-averaged CE on the 194 Euro-PVI development tracks, with update 0 eligible and earliest ties. Save the best-F1 checkpoint for comparison. Keep DINO, Tiny-Utonia and source normalization frozen.

Report track-weighted macro-F1 and paired changes in coverage and error on the same 469 assessment tracks. Calibrate a max-softmax threshold for each fit on development at 5% error. Also report error at matched 30% and 60% assessment coverage. Count the 194 development/calibration tracks separately from the 100 fitting tracks. Prior inspection of this assessment split informed the arms, so the result remains exploratory on these recordings.

[Aalto command](../../README.md#e006e-euro-pvi-adaptation-depth).

The one-update CUDA smoke passed all six conditions at `38e6ea3` on three separate calibration groups. Both checkpoint files and prediction archives were saved per fit. Aalto smoke artifacts are under `outputs/experiments/E006e/smoke-20261129-170234/`.

## Results

All 30 fits and both original-head evaluations are complete. Each fit completed 1,100 updates. The fitted rows use minimum development CE and show means across five matched draws. Macro-F1 includes sample SD in percentage points. The original-head rows use the E006e feature extraction. All metrics use track weights on 469 Euro-PVI assessment tracks and 7,190 labeled timesteps. The 30% and 60% columns use retrospective cutoffs on assessment.

| Source | Adaptation | Assessment macro-F1 | Coverage / error at 5% development cutoff | Error at 30% coverage | Error at 60% coverage | Assessment draws at ≤5% error |
|---|---|---:|---:|---:|---:|---:|
| ROAD | Original head, 0 tracks | 61.73% | 52.64% / 5.70% | 2.92% | 7.41% | 0/1 |
| ROAD | Head only, 100 tracks | 65.63% ± 1.31 | 55.42% / 6.93% | 3.47% | 8.12% | 0/5 |
| ROAD | Head + temporal, 100 tracks | **67.53% ± 1.37** | 55.97% / 6.91% | 3.26% | 7.97% | 0/5 |
| ROAD | Head + LiDAR, 100 tracks | 66.03% ± 0.84 | **58.69%** / 6.85% | 3.45% | 7.26% | 0/5 |
| LOKI | Original head, 0 tracks | 59.62% | 31.70% / 7.05% | 6.72% | 16.39% | 0/1 |
| LOKI | Head only, 100 tracks | 66.09% ± 1.84 | 24.10% / 5.88% | 5.94% | 12.94% | 1/5 |
| LOKI | Head + temporal, 100 tracks | 67.68% ± 1.10 | 26.40% / 4.40% | 5.16% | 12.54% | 2/5 |
| LOKI | Head + LiDAR, 100 tracks | **69.04% ± 1.96** | **32.05% / 3.96%** | 3.47% | 11.32% | **5/5** |

- **ROAD.** Temporal adaptation raises F1 by **1.90 ± 0.73 pp** over head-only and lowers error at 30% coverage in every draw. Stopped F1 rises from 58.24% to 65.00%. LiDAR adaptation yields **3.27 ± 1.61 pp** more coverage at the development cutoff, with similar mean error. It lowers error at matched 60% coverage by **0.86 ± 0.54 pp** relative to head-only and by 0.15 pp relative to the original ROAD head.
- **LOKI.** LiDAR adaptation improves F1 by **2.95 ± 2.68 pp** and coverage by **7.96 ± 8.36 pp** over head-only. It cuts error at matched 30% and 60% coverage in all five draws. At the development cutoff, coverage ranges from **28.69% to 35.02%**. The cutoff accepts **42.86% of true Moving** and **36.14% of true Crossing** by track weight, with **1.71% of Stopped** and **2.73% of Waiting to cross** accepted. The improvement leaves considerable class imbalance in the accepted labels.
- **Across sources.** LiDAR adaptation brings LOKI close to ROAD at 30% matched coverage (**3.47% versus 3.45% error**). At 60%, ROAD retains lower error (**7.26% versus 11.32%**). The development cutoff yields more accepted labels for ROAD, with observed error above 5% in all five draws. The LOKI LiDAR cutoff meets that target in all five draws at lower coverage.

**Checkpoint selection.** Minimum development CE occurs at updates 100, 5, and 1–5 for ROAD head, temporal, and LiDAR. For LOKI, the corresponding ranges are 200–1,100, 10–25, and 10–25. With development-F1 selection, LOKI LiDAR still meets 5% error in all five draws, at **27.14% coverage and 3.67% error**. ROAD temporal rises from **64.72% to 67.53% F1** under CE selection while its assessment error at the development cutoff rises from **5.87% to 6.91%**. The primary comparison uses the agreed CE rule.

[ROAD per-draw results](../../outputs/experiments/E006e/runs/euro-pvi-depth-20261129-172551/road-partial-summary.json) · [LOKI per-draw results](../../outputs/experiments/E006e/runs/euro-pvi-depth-loki-20261130-094735/summary.json) · [LOKI provenance](../../outputs/experiments/E006e/runs/euro-pvi-depth-loki-20261130-094735/provenance.json).

## Run history

The original run at `38e6ea3` saved all 15 ROAD fits on 29 November. At 19:50 the user system journal recorded a kernel out-of-memory kill in the tmux scope during the handoff to LOKI. That build retained ROAD token references during LOKI extraction. Revision `db14873` scopes those references to each source and adds `--source loki`. The one-update LOKI-only and two-source smokes passed, and the separate LOKI run completed all 15 fits in about 5 h 4 min on 30 November. The RAM fix left the fitting protocol unchanged.

[Original run status](../../outputs/experiments/E006e/runs/euro-pvi-depth-20261129-172551/status.json) · [LOKI run status](../../outputs/experiments/E006e/runs/euro-pvi-depth-loki-20261130-094735/status.json).
