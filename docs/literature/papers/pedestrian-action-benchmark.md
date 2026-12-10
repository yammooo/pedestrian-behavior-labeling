# Benchmark for Evaluating Pedestrian Action Prediction

Kotseruba, Rasouli and Tsotsos, WACV 2021. Reviewed 2026-11-27. [Proceedings](https://openaccess.thecvf.com/content/WACV2021/html/Kotseruba_Benchmark_for_Evaluating_Pedestrian_Action_Prediction_WACV_2021_paper.html) · [Full paper](https://openaccess.thecvf.com/content/WACV2021/papers/Kotseruba_Benchmark_for_Evaluating_Pedestrian_Action_Prediction_WACV_2021_paper.pdf) · [Author code](https://github.com/ykotseruba/PedestrianActionBenchmark).

## Task and evidence

The input is a supplied target pedestrian observed for 16 frames. The prediction is whether it will start crossing, from windows ending 1–2 seconds before crossing onset or before the last observable frame if no crossing occurs. The authors compare framewise, recurrent and video models on PIE, JAAD-behavior and JAAD-all. Features include RGB crops of the person and its surroundings, human pose, image-space boxes and ego speed or qualitative motion labels, depending on the dataset. Their PCPA model uses attention to combine explicit pedestrian features with contextual appearance. Evaluation includes binary F1 and AUC over sampled windows. [Paper, §§3–4](https://openaccess.thecvf.com/content/WACV2021/papers/Kotseruba_Benchmark_for_Evaluating_Pedestrian_Action_Prediction_WACV_2021_paper.pdf#page=2).

Adding the JAAD-all pedestrians introduces many clearly non-crossing people farther from the road. The authors report better aggregate results driven by those examples while results for pedestrians close to the road deteriorate. They also examine time to event, occlusion and apparent box height. JAAD-behavior is a subset of JAAD-all. [Paper, §5 and Fig. 4](https://openaccess.thecvf.com/content/WACV2021/papers/Kotseruba_Benchmark_for_Evaluating_Pedestrian_Action_Prediction_WACV_2021_paper.pdf#page=7).

## Connection to our work

- Best reference in this export for defining the standard **future crossing** benchmark. Our Crossing label describes a specific scored timestep and can use the entire observed track. Even after collapsing our labels, the prediction target and scored population differ.
- The cohort result gives a concrete reason to report class retention and evaluated support at the operating point. If coverage grows through easy non-crossing frames, check how many true Crossing frames are accepted and how often accepted Crossing predictions are correct.
- The architecture could be adapted by retraining its RGB and box streams for per-timestep outputs on the same tracks. The original results provide historical context. The matched baseline for the value of future observations is the same current-state model trained and evaluated with past-only access.
