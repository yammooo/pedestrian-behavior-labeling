# E006d — LiDAR spatial sensitivity

Does the behavior model rely on context outside the pedestrian's 20 m neighborhood when Tiny-Utonia encodes a sweep? Within that neighborhood, does the spatial readout depend on where evidence is sampled?

## Protocol

Replay the frozen seed-0 [E005 LOKI-only checkpoint](../E005-spatial-representations/README.md#source-training-and-validation) at epoch 14 and [E006a joint checkpoint](../E006a-joint-road-loki/README.md#results) at epoch 30 on a small panel of complete LOKI validation tracks with Moving and Crossing support. Select the panel without inspecting predictions. Each checkpoint uses its own frozen normalization. All conditions use the same track features, RGB, labels and native 3D box cue policy.

The panel uses seed 0 and one track per recording. The selector first samples from recordings with a track containing both Moving and Crossing. Within each recording it prefers a track with both states, then Crossing, then Moving, with accepted-frame count and locator breaking ties. The full diagnostic uses 12 recordings.

| Condition | LiDAR input |
|---|---|
| Full | Cached stage 3 and 5 features from the full sweep, with the usual pedestrian-centered 20 m crop. |
| 20 m before encoding | Crop the raw sweep around the pedestrian to 20 m horizontally at all heights, then encode and apply the usual output crop. Preserve ego coordinates and the full sweep's voxel-grid origin. |
| Wedge | Remove cached tokens from a 90° sector at horizontal radii 2–20 m, at all heights. The tip follows the target center and the direction is fixed in the track's initial ego-heading frame. Both levels use the same sector. |
| Random | Match the wedge's number of removed tokens independently for each frame and level, sampling outside the same 2 m core. |
| LiDAR off | Empty both levels and set LiDAR availability to zero for the complete track. |

Full versus 20 m before encoding probes how the encoding changes when wider context is removed. Record the token counts because cropping can also move pooled centroids and change which cells remain occupied. Wedge versus count-matched random probes dependence on where evidence is observed. Both retain the original feature vectors of the surviving tokens. If both stages become empty, mark LiDAR unavailable under the usual policy.

Measure paired changes in the Crossing-minus-Moving logit, new and rescued errors in both directions, and retained tokens and availability by level and condition. Compare on the same track frames throughout. This exploratory source-validation panel describes sensitivity in the two checkpoints. It cannot establish whether an augmentation would improve Euro-PVI transfer.

## Verification

The [one-recording GPU smoke](../../outputs/experiments/E006d/smoke-20261126-142219/summary.json) passed on Aalto at revision `33c8a80` with 52 sweeps in 32 s. Full inputs reproduced the saved LOKI logits exactly and the joint logits within 1.91e−6. The two masking conditions retained equal counts on each frame and level. [Command](../../README.md#e006d-lidar-spatial-sensitivity).

## Results

The 12-recording replay completed in 172 s on Aalto at the same revision. The panel has 701 context slots and **690 labeled slots** (314 Moving, 0 Stopped, 14 Waiting, 362 Crossing). Native LiDAR is usable on 690 slots. The full condition reproduces the LOKI logits exactly and the joint logits within 2.39e−6. [Panel](../../outputs/experiments/E006d/loki-validation-20261126-142219/panel.json) · [Summary and per-frame archives](../../outputs/experiments/E006d/loki-validation-20261126-142219/summary.json).

Values are raw frame counts. Changed predictions compare each condition with Full on the same labeled slots.

| Condition | LOKI changed | Joint changed | LOKI Moving → Crossing / Crossing → Moving | Joint Moving → Crossing / Crossing → Moving |
|---|---:|---:|---:|---:|
| Full | 0 | 0 | 25 / 87 | 30 / 71 |
| 20 m before encoding | 25 | 9 | 27 / 93 | 31 / 71 |
| Wedge | 15 | 14 | 25 / 82 | 22 / 74 |
| Count-matched random | 2 | 1 | 26 / 86 | 30 / 70 |
| LiDAR off | 231 | 264 | 36 / 221 | 1 / 300 |

- **Encoder context.** Pre-cropping changes predictions despite stage 3 and 5 token counts increasing by only 0.21% and 1.36%, respectively. Wider scene context can affect the features available within 20 m. Per-frame pooling and token locations can also change.
- **Spatial evidence.** Wedge and random retain the same token counts per frame and level, about 71% at stage 3 and 73% at stage 5 overall. The wedge changes more predictions in both models. On joint, it removes eight Moving → Crossing errors and adds none of that type. Crossing → Moving increases by three frames overall.
- **Complete loss.** Removing LiDAR makes both models miss substantially more crossings. Joint's total frame errors rise from 111 to 311, while LOKI's rise from 126 to 271. A model can therefore depend on LiDAR for genuine Crossing and still make false crossings when parts of the scene are observed.

These movements characterize this Moving/Crossing-enriched panel. Neither the wedge nor the raw pre-crop consistently worsens both crossing errors. The replay does not establish which evidence causes Euro-PVI's coverage gap.
