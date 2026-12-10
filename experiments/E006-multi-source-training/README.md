# E006 — Multi-source training

Does training on more than one labeled dataset improve the offline labeler over single-source training? E006 changes the training sources while reusing the [E005 model and feature pipeline](../E005-spatial-representations/README.md).

| Comparison | Question | Status |
|---|---|---|
| [E006a — Joint ROAD–LOKI training](../E006a-joint-road-loki/README.md) | Can one jointly trained model match the two single-source models on ROAD and LOKI validation? | Complete |
| [E006b — Direct transfer to Euro-PVI](../E006b-euro-pvi-direct-transfer/README.md#results) | Does the jointly trained model transfer better than the single-source checkpoints? | Complete. ROAD-only leads track-weighted macro-F1. |
| [E006c — Euro-PVI adaptation](../E006c-euro-pvi-head-adaptation/README.md#results) | How do source checkpoints adapt at matched Euro-PVI label budgets? | All head fits and the [LOKI LiDAR + head follow-up](../E006c-euro-pvi-head-adaptation/README.md#lidar-adaptation-results) are complete. The latter leads F1. ROAD head-only leads at matched coverage. |
| [E006d — LiDAR spatial sensitivity](../E006d-lidar-spatial-sensitivity/README.md) | Do the joint and LOKI-only checkpoints depend on broader encoder context or particular parts of the 20 m pedestrian neighborhood? | Complete. Sector removal changes more labels than count-matched random removal. |
| [E006e — Euro-PVI adaptation depth](../E006e-euro-pvi-adaptation-depth/README.md#results) | Does adapting the temporal model or LiDAR readout improve selective coverage for ROAD and LOKI? | All 30 fits complete. LiDAR adaptation meets 5% assessment error in all five LOKI draws. |

E006b evaluates all three frozen checkpoints on the same Euro-PVI split. Euro-PVI remained outside E006a training and checkpoint selection. Use [E004](../E004-label-efficiency/README.md) for label-budget and coverage accounting if adaptation is evaluated.
