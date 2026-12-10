# Pedestrian Behavior Labeling

Aalto research workspace for a general offline pedestrian-behavior labeler from existing tracks under the [multimodal study contract](docs/datasets/README.md). Kinematic models, training/evaluation and a brief single-seed comparison review are implemented. Start with the [research dashboard](docs/README.md); [E001](experiments/E001-kinematic-transfer/README.md) owns the comparison and repetition protocol.

## Layout

- `docs/`: research definition, dataset/literature evidence, historical archive and log.
- `experiments/`: stable comparison records and future comparison-specific configs.
- `src/`: package code following the [agreed architecture](ARCHITECTURE.md); `scripts/` and `notebooks/`: one-off inspection/exploration.
- `configs/`: shared configuration; `tests/`: checks.
- `data/`: local datasets; `outputs/`: ignored generated artifacts. Never commit either datasets or large outputs.

## Setup and validation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) once on each machine, then run from the repository root. Setup targets Linux x86-64. uv uses managed Python **3.11.16** from [.python-version](.python-version), dependencies from [pyproject.toml](pyproject.toml) and their resolved versions/hashes in [uv.lock](uv.lock). Inspection requires `ffmpeg` on `PATH`.

Choose **one** backend. Each checkout gets an ignored `.venv`; uv installs this package in editable mode and downloads the pinned Python if necessary.

```bash
# ThinkPad: CPU
uv sync --locked --extra cpu
```

```bash
# RTX 4080 laptop: CUDA
uv sync --locked --extra cu118
```

PyTorch **2.7.1** provides both builds in the [official installation instructions](https://pytorch.org/get-started/previous-versions/#v271). CUDA 11.8 is selected for the inspected 535.309.01 NVIDIA driver; newer drivers support older CUDA runtimes through [backward compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html). The wheel supplies its runtime dependencies. The [explicit PyTorch indexes and conflicting extras](https://docs.astral.sh/uv/guides/integration/pytorch/#configuring-accelerators-with-optional-dependencies) prevent installing both backends together.

W&B **0.30.0** is included in both environments for experiment tracking. [E001's run provenance](experiments/E001-kinematic-transfer/README.md#run-provenance) records the destination and user-reported login on both laptops; training logging is implemented; E001 records upload validation separately.

Validate locally; replace `cpu` with `cu118` on `aalto`. Include the selected extra on project commands. `--locked` rejects an outdated lockfile instead of changing it.

```bash
uv lock --check
uv pip check --python .venv/bin/python
uv run --locked --extra cpu python -m unittest discover -s tests
uv run --locked --extra cpu python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
uv run --locked --extra cpu wandb --version
```

To authenticate, run `uv run --locked --extra cpu wandb login --verify` locally. On `aalto`, run `/home/user20/.local/bin/uv run --locked --extra cu118 wandb login --verify` from its repository root. Paste your W&B API key into the interactive prompt; credentials are stored outside Git. Login does not configure training logging.

## Git checkout on the RTX 4080 laptop

The remote checkout is `/home/user20/projects/pedestrian-behavior-labeling`, reached with SSH host `aalto`:

```bash
ssh aalto
cd ~/projects/pedestrian-behavior-labeling
git status --short
git pull --ff-only
uv sync --locked --extra cu118
git rev-parse HEAD
```

Develop and validate locally, commit reviewed changes including `uv.lock` and push them, then pull and sync the intended revision on `aalto`. Verify its commit before a run; record any uncommitted changes. Run the installed package from this checkout instead of copying individual code files. Dataset paths remain machine-specific, and generated outputs stay ignored. Historical gallery workspaces remain evidence, not the current code checkout.

## Aalto native dataset paths

The Samsung T9 holds the raw datasets under `/run/media/user20/T9/pedestrian-datasets/`. Use `loki_data` for `--loki-root` or the LOKI `--native-input`, and `waymo_v2` for `--waymo-root`. The original ROAD package is `road_waymo`. The merged ROAD index is still at `/home/user20/road_waymo_mapping/merged_pedestrians_20261002`.

The [Euro-PVI behavior-label package](docs/datasets/euro-pvi.md) is at `/run/media/user20/T9/ped_intention_1000`.

If the T9 is unmounted, run `udisksctl mount --block-device /dev/disk/by-label/T9` on Aalto and use the reported mount path. Pass the native-root overrides when older manifests reference the former internal mount. Keep the paths recorded in frozen experiment artifacts for provenance.

## Inspect LOKI

```bash
uv run --locked --extra cpu python -m pedestrian_behavior.inspection summary --root data/loki_data
uv run --locked --extra cpu python -m pedestrian_behavior.inspection gallery --root data/loki_data \
  --action "Crossing the road" --offset 0 --limit 8 \
  --output outputs/inspection/loki/crossing-000
```

Use exact native action names. Change `--offset` and `--output` for subsequent batches; nonempty output directories are rejected. [LOKI notes](docs/datasets/loki.md#inspection-display) explain counts, BEV conventions and missing-data display.

## Inspect ROAD-Waymo

The shared environment supplies Pillow/NumPy/PyArrow. No Waymo SDK or TensorFlow is required. Run where original Waymo files are accessible.

```bash
uv run --locked --extra cu118 python -m pedestrian_behavior.inspection.road_waymo \
  --index /home/user20/road_waymo_mapping/merged_pedestrians_20261002 \
  --action Wait2X --limit 8 --offset 0 \
  --output outputs/inspection/road_waymo/waiting-000
```

Use exact actions (`Stop`, `Wait2X`, `Xing`, `XingFmLft`, etc.). Selection is deterministic with `--seed`; `--clip`/`--track` restrict it. `--waymo-root` relocates original component paths without editing the index. Nonempty output directories are rejected. [ROAD-Waymo notes](docs/datasets/road-waymo.md#rgb--lidar-bev-inspection-gallery-2026-10-02) explain timing, geometry and markers.

## Inspect track lengths and gaps

Annotation-only statistics retain internal gaps inside each pedestrian's first-to-last clip-scoped extent. Run the ROAD command from the Git checkout on `aalto`, where its index is accessible. Choose a fresh output directory; existing directories are rejected.

```bash
uv run --locked --extra cpu python scripts/track-statistics.py --self-check
uv run --locked --extra cpu python scripts/track-statistics.py --dataset loki --input data/loki_data \
  --output outputs/inspection/track-statistics/loki
uv run --locked --extra cu118 python scripts/track-statistics.py --dataset road-waymo \
  --input /home/user20/road_waymo_mapping/merged_pedestrians_20261002 \
  --output outputs/inspection/track-statistics/road-waymo
```

Each scan writes `tracks.csv` and `summary.json`, including whole-track duration, observed/missing frames, modality masks, overlapping action cohorts and conservative 5 Hz window capacities. [LOKI](docs/datasets/loki.md#track-extents-and-gaps-2026-10-05) and [ROAD-Waymo](docs/datasets/road-waymo.md#track-extents-and-gaps-2026-10-05) own interpretation and limitations.

## Review completed E001 comparisons

The [joint E001/E001b/E001c review](experiments/E001b-2d-bbox-contribution/results-review.md) covers 130 five-seed attempts / 260 test cells. Rebuild its numerical tables and all ten PNG/SVG figure pairs from the retained metadata snapshot:

```bash
uv run --locked --extra cpu python scripts/review-e001-results.py \
  --output outputs/experiments/E001b/analysis/20261015-seed-review
```

This does not run inference or edit the Markdown conclusions. The script's `--collect --prior-verification <previous-audit.json> --output <fresh-directory>` mode runs on Aalto to snapshot the three named frozen sweeps and audit saved E001c logits against earlier identities/GT/conditions; full predictions/checkpoints stay there. The [review evidence](experiments/E001b-2d-bbox-contribution/results-review.md#e001c-extension-evidence-2026-10-15) records exact scope, source paths and reproducibility checks. Neither mode modifies original run artifacts or W&B.

## Inspect model predictions

Run the browser viewer on `aalto` from its isolated checkout. It reads completed E001/E001b/E001c test predictions and E002a–E002f / E003a–E003c validation predictions, including direct cross-dataset evaluations, adapted heads/temporal models and nested shared-LiDAR outputs. **Refresh runs** discovers newly completed attempts. No inference, training, encoder cache or W&B connection is needed.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-viewer
uv run --locked --extra cu118 python -m pedestrian_behavior.inspection.predictions \
  --loki-root /run/media/user20/T9/pedestrian-datasets/loki_data \
  --road-index /home/user20/road_waymo_mapping/merged_pedestrians_20261002 \
  --waymo-root /run/media/user20/T9/pedestrian-datasets/waymo_v2
```

From the ThinkPad, forward the loopback port and open [the viewer](http://127.0.0.1:8765):

```bash
ssh -F /home/yammo/.ssh/config -N -L 8765:127.0.0.1:8765 aalto
```

Choose the evaluation dataset, **test or validation split**, and up to four runs (A–D); only runs with predictions for that dataset/split are offered. The run search matches experiment, training source, architecture, input arm, capacity variant, seed, budget and attempt name. E002a is the original Transformer; E002b distinguishes `norm`, `temporal-small` and `branches-small`. A useful four-run comparison is an E002a arm versus its three E002b variants. The track table shows **one metric at a time**: accuracy, mean CE, supported-class macro-F1, or a selected GT→prediction confusion rate. Sort any model or its signed difference from A; accuracy/F1 differences use percentage points, CE differences use loss units. Smaller scores are worse for accuracy/F1; larger scores are worse for CE/confusion rate. These per-track diagnostics do not replace the experiment's four-class track-weighted primary score. E001 test predictions cannot be substituted for missing E001 validation predictions in an E002 comparison.

An optional observation-axis/value filter selects tracks with matching context. **Matching frames** scores only accepted GT in that condition; **Whole track** retains complete-track scores. The table always distinguishes scored, matching and total GT counts. Unscored slices show `—`; minimum scored GT defaults to zero. Specific-confusion views show numerator/support and retain tracks where at least one selected model makes that error. Only identically defined/matching condition memberships shared by selected predictions are offered; E001's annotated-2D flags are not a substitute for verified E001b/E001c boxes.

For the transfer inspection, choose **ROAD-Waymo → Validation (E002/E003)** and compare E002d's ROAD-trained source model with its LOKI-trained direct-transfer model. Search `train_00261` or pedestrian prefix `7e335ee1` and inspect frames74–80. Run labels distinguish source validation, direct transfer, fresh target heads and fine-tuned heads/temporal models; E003b labels also identify the E002d/E003a reference body. The [case shortlist](outputs/experiments/E002/transfer-confusion-diagnostic-20261111/inspection-cases-and-masking.json) retains full identities and three further examples. Incomplete, smoke and superseded attempts are excluded.

Click a track for synchronized RGB/crop/LiDAR BEV, GT and model timelines, probability values and a confusion matrix. The crop view retains a tight target crop and adds E002's3× square crop convention using the shared extraction helper, including border padding. The native BEV marks a20 m radius around an available native pedestrian3D box; missing centers are explicit. These views illustrate native context and crop extent, not cached point features or learned attention. Click a prediction row to choose the model for next/previous error navigation. Predictions on unlabeled context stay visible and unscored. Native boxes are yellow; the optional ROAD annotation overlay is cyan and never supplies missing Waymo input boxes or crops. LOKI source times are nominal; Waymo source times are physical. Missing observations are never interpolated. The trajectory view uses the fixed prepared coordinate frame separately from the native BEV.

Native previews prepare once per track in a background worker, then reuse a separate cache across models/seeds. The first native visit can take time; progress and loading-frame status remain explicit. Missing native storage leaves scores/timelines usable. **Save case** records the run/prediction hashes, track/time, dataset/split, browsing state, reason and note in `outputs/inspection/prediction-viewer/reviews.json`; changed predictions prevent saved-case reopening. Browser links retain the current selection; old links/notes without a split default to test. Predictions, loaded-index caches and comparisons are scoped by split. Validation views show saved selected-checkpoint predictions, not training predictions or epoch playback. This is retrospective inspection: disclose test access in subsequent research decisions; do not use it to retrospectively select seeds/checkpoints.

`--outputs-root`, `--cache` and `--port` override local paths/port. Defaults are `outputs`, `outputs/inspection/prediction-viewer` and loopback 8765. The isolated remote checkout links its ignored `outputs` to the original machine-specific outputs; model results remain read-only. Locally use `--extra cpu` and available native roots. Neither model checkpoints nor prediction archives are copied into the viewer cache.

Extension acceptance (2026-11-11): **274 CPU tests pass (13 CUDA skips); all13 Aalto viewer tests pass.** The real catalog exposes86 validation entries and162 legacy test runs without warnings. Source/transfer/adapted comparisons align on1,110 ROAD /1,861 LOKI tracks, including E002f direct predictions and original source-head exports. All four shortlisted ROAD windows reproduce GT and both prediction sequences; native RGB/BEV previews work on both datasets. Missing export timestamps are restored from validated prepared-track references. [Live verification](outputs/inspection/prediction-viewer/acceptance/new-models-20261111/verification.json). Browser visual automation was unavailable; HTTP/API, JavaScript and native JPEG checks passed. No training or prediction rewrite.

Acceptance (2026-10-15): **77 CPU tests, five CUDA skips; all 77 CUDA tests passed**. Fixture browser checks covered playback, four-model selection, scopes/confusions, saved notes and link restoration; real browser checks covered both datasets. The [repeatable native check](scripts/check-prediction-viewer.py) compared four runs across E001/E001b/E001c, reconstructed track accuracy and verified **366 unchanged source artifacts**. [Numerical evidence](outputs/inspection/prediction-viewer/acceptance/native-b297d5a/verification.json), [real browser checks](outputs/inspection/prediction-viewer/acceptance/real-browser.json), [CPU](outputs/inspection/prediction-viewer/acceptance/acceptance-cpu.log) / [CUDA logs](outputs/inspection/prediction-viewer/acceptance/acceptance-cuda.log) and [original-checkout verification](outputs/inspection/prediction-viewer/acceptance/checkout-verification.json) remain local/remote under ignored inspection outputs. Representative four-model index loading took 1.0–1.4 s, warm queries 0.18–0.25 s; first native preparation took 7.7 s for 42 LOKI frames and 44.2 s for 56 ROAD-Waymo frames, with cache reuse verified. These are example timings, not latency guarantees. Training checkouts/results were preserved; no new comparison training or inference was launched.

Extension acceptance (2026-10-26): full CPU discovery passes217 tests (12 CUDA-only skips), including10 viewer tests; JavaScript syntax and owner-link checks pass. The isolated Aalto viewer discovers23 completed E002 validation runs and162 E001-family test runs without warnings. Four-model E002a/E002b comparisons share all1,110 ROAD /1,861 LOKI validation tracks and reconstruct their saved confusion/CE metrics;72 protected artifacts remain unchanged. Real Chrome checks on both datasets cover four-model timelines, native previews,3×/tight crop switching, frame navigation, difference queries and legacy test bookmarks, with no JavaScript errors. [Browser evidence/screenshots](outputs/inspection/prediction-viewer/acceptance/e002-extension/browser/verification.json) are generated separately from [the native result audit](outputs/inspection/prediction-viewer/acceptance/e002-1c90c10/verification.json); the latter also lives under the canonical Aalto outputs root. No model inference, held-out evaluation, training checkout update or W&B access was needed. The existing viewer command above uses the updated isolated checkout; no training calibration is required to browse predictions.

## Prepare and inspect complete tracks

Steps 1–2 save every native candidate's complete 5 Hz extent, kinematics, masks and unchanged native supervision. Output directories must be fresh. The [schema](docs/datasets/README.md#reader-and-prepared-track-schema) and [E001 protocol](experiments/E001-kinematic-transfer/README.md) own interpretation. This does not train a model or project targets.

```bash
uv run --locked --extra cpu python scripts/check-reader-preparation.py \
  --output outputs/experiments/E001/reader-preparation/acceptance
uv run --locked --extra cpu python scripts/verify-loki-transform.py \
  --root data/loki_data --output outputs/experiments/E001/reader-preparation/loki-transform-evidence.json
uv run --locked --extra cpu python -m pedestrian_behavior.data.preparation --dataset loki \
  --input data/loki_data --loki-transform configs/loki-transform.json \
  --output outputs/experiments/E001/reader-preparation/loki
```

Run ROAD-Waymo on `aalto`, from its Git checkout:

```bash
uv run --locked --extra cu118 python -m pedestrian_behavior.data.preparation --dataset road-waymo \
  --input /home/user20/road_waymo_mapping/merged_pedestrians_20261002 \
  --output outputs/experiments/E001/reader-preparation/road-waymo
```

Each collection has `manifest.json`, `audit.json` and `tracks/*.npz`; `status=complete` requires matching native/saved candidate inventories. Source roots are unnecessary to reload numeric tracks. `--scene` may repeat for an explicitly restricted smoke collection.

Inspect the frozen eight native cases per dataset; ROAD-Waymo uses `--extra cu118` and its index path on `aalto`. Original sources are needed for RGB/LiDAR previews.

```bash
uv run --locked --extra cpu python -m pedestrian_behavior.inspection.prepared_tracks \
  --collection outputs/experiments/E001/reader-preparation/loki \
  --cases experiments/E001-kinematic-transfer/reader-cases.json \
  --input data/loki_data --loki-transform configs/loki-transform.json \
  --output outputs/experiments/E001/reader-preparation/loki-inspector
```

Open `acceptance/index.html` for independent expected/actual fixture checks or the dataset inspector's `index.html` for synchronized native context, fixed trajectories, feature timelines, masks and annotation values. Copy the complete inspector directory for portable viewing. Missing slots stay blank; the viewer does not interpolate.

Reproduce the ROAD association/context audit and review pack on `aalto`, after pulling and verifying the intended Git revision. The output directory must be fresh; the full native index and saved collection are required. E001 owns the [acceptance record](experiments/E001-kinematic-transfer/README.md#road-association-acceptance-2026-10-08).

```bash
uv run --locked --extra cu118 python scripts/audit-road-associations.py \
  --index /home/user20/road_waymo_mapping/merged_pedestrians_20261002 \
  --collection outputs/experiments/E001/reader-preparation/road-waymo \
  --output outputs/experiments/E001/association-review/complete
```

`audit.json` freezes source hashes, native counts, selected identities/timestamps and command/revision; `index.html` shows same-frame RGB/BEV and original-resolution box crops. Structural success is not automatic visual acceptance. Native-only extensions have no ROAD GT; images with tiny boxes or occlusion may remain inconclusive.

## E001 saved tracks to batches

Audit native supervision once, then freeze the eligible population, clip/scenario splits and source-training normalization. Setup outputs must be fresh. Native files are required only for this audit; subsequent samples/batches use the existing saved archives and setup artifacts. [E001](experiments/E001-kinematic-transfer/README.md#saved-tracks-to-batches-2026-10-08) owns targets, settings and population evidence.

```bash
uv run --locked --extra cpu python scripts/check-e001-data.py \
  --output outputs/experiments/E001/data-setup/acceptance
uv run --locked --extra cpu python -m pedestrian_behavior.experiments.e001 \
  --collection outputs/experiments/E001/reader-preparation/loki \
  --native-input data/loki_data --output outputs/experiments/E001/data-setup/loki
```

On `aalto`, pull the intended Git revision and verify `git rev-parse HEAD` before running:

```bash
uv run --locked --extra cu118 python -m pedestrian_behavior.experiments.e001 \
  --collection outputs/experiments/E001/reader-preparation/road-waymo \
  --native-input /home/user20/road_waymo_mapping/merged_pedestrians_20261002 \
  --output outputs/experiments/E001/data-setup/road-waymo
```

Load batches without native sensor files (run through the same uv environment):

```python
import json
from pathlib import Path
from pedestrian_behavior.data.loading import track_batches
from pedestrian_behavior.experiments.e001 import dataset_from_setup

base = Path("outputs/experiments/E001")
source_setup = base / "data-setup/loki/setup.json"
statistics = json.loads(source_setup.read_text())["normalization"]["K+T+R"]
dataset = dataset_from_setup(base / "reader-preparation/loki", source_setup,
                             "training", "K+T+R", statistics)
batches = track_batches(dataset, training=True)
batch = next(iter(batches))
```

For transfer, pass the target collection/setup and split while retaining the source statistics. A sample returns CPU `inputs[T,D]` float32, `targets[T]` int64, `gt_valid[T]` bool, locator and archive reference. A batch adds original `lengths`, a mask true only for padding, and reference lists; padding is zero/−100/false. Internal missing slots stay in the sequence.

## E001b bbox extension

Prepare [E001b](experiments/E001b-2d-bbox-contribution/README.md) separately; this reads the frozen E001 collections/setup and writes only a fresh bbox cache/statistics directory. No training or W&B run is started. Locally:

```bash
uv run --locked --extra cpu python scripts/prepare-e001b.py \
  --collection outputs/experiments/E001/reader-preparation/loki \
  --setup outputs/experiments/E001/data-setup/loki/setup.json \
  --native-input data/loki_data --output outputs/experiments/E001b/bbox-native/loki
```

On `aalto`, use an isolated Git worktree and its own uv environment while E001 runs; do not pull/sync into the active training checkout. Pass absolute E001 collection/setup paths from `/home/user20/projects/pedestrian-behavior-labeling`, use `--extra cu118`, and set `--native-input` to the current mounted `loki_data` path (below) or `/home/user20/road_waymo_mapping/merged_pedestrians_20261002`. Write separate E001b outputs. The command requires a fresh directory, retains failure evidence and checks all original collection/setup file hashes before/after.

Use the [current Aalto dataset paths](#aalto-native-dataset-paths) for native reads. The E001b `--waymo-root` override preserves the frozen E001 references and their checksum checks. From the isolated E001b checkout on `aalto`:

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e001b
/home/user20/.local/bin/uv run --locked --extra cu118 python scripts/prepare-e001b.py \
  --collection /home/user20/projects/pedestrian-behavior-labeling/outputs/experiments/E001/reader-preparation/road-waymo \
  --setup /home/user20/projects/pedestrian-behavior-labeling/outputs/experiments/E001/data-setup/road-waymo/setup.json \
  --native-input /home/user20/road_waymo_mapping/merged_pedestrians_20261002 \
  --waymo-root /run/media/user20/T9/pedestrian-datasets/waymo_v2 \
  --output /home/user20/projects/pedestrian-behavior-labeling/outputs/experiments/E001b/bbox-native/road-waymo
```

For LOKI native reads, pass `/run/media/user20/T9/pedestrian-datasets/loki_data` as `--native-input`. Reuse the existing saved LOKI caches.

For saved-cache sample construction, call `pedestrian_behavior.experiments.e001b.dataset_from_extension(collection, setup_path, extension, split, configuration, baseline_statistics, bbox_statistics)`, with configuration `availability` or `geometry`. Both statistics come from the **training source**, including for opposite-dataset evaluation. Read the extension's `baseline_normalization` and `normalization` fields. Samples use unchanged E001 targets/references, with 14 or 20 input columns. The [E001b training commands](#e001b-training-and-evaluation) reuse the shared attempt runner.

Use `outputs/experiments/E001b/bbox-native/{loki,road-waymo}/` for the accepted native-only policy: Waymo FRONT boxes without ROAD fallback, and native LOKI boxes. The original ROAD-preferred `bbox/` caches remain historical evidence and fail the current loader policy check. [Source decision and verification](experiments/E001b-2d-bbox-contribution/README.md#native-only-cache-acceptance-2026-10-09) own acceptance; both native-only caches are complete on both machines. ROAD preparation uses the verified `/run/media/...` mount override. Use the [E001b training commands](#e001b-training-and-evaluation) after acceptance checks.

## E001c bbox cache

Recompute native inputs while preserving E001/E001b. Run at the intended Git revision on `aalto`; outputs must be fresh. [Protocol/schema/acceptance](experiments/E001c-bbox-inputs/README.md).

```bash
uv run --locked --extra cu118 python scripts/prepare-e001c.py \
  --collection /home/user20/projects/pedestrian-behavior-labeling/outputs/experiments/E001/reader-preparation/loki \
  --setup /home/user20/projects/pedestrian-behavior-labeling/outputs/experiments/E001/data-setup/loki/setup.json \
  --native-input /run/media/user20/T9/pedestrian-datasets/loki_data \
  --loki-transform configs/loki-transform.json \
  --output /home/user20/projects/pedestrian-behavior-labeling/outputs/experiments/E001c/box-cache/loki

uv run --locked --extra cu118 python scripts/prepare-e001c.py \
  --collection /home/user20/projects/pedestrian-behavior-labeling/outputs/experiments/E001/reader-preparation/road-waymo \
  --setup /home/user20/projects/pedestrian-behavior-labeling/outputs/experiments/E001/data-setup/road-waymo/setup.json \
  --native-input /home/user20/road_waymo_mapping/merged_pedestrians_20261002 \
  --waymo-root /run/media/user20/T9/pedestrian-datasets/waymo_v2 \
  --output /home/user20/projects/pedestrian-behavior-labeling/outputs/experiments/E001c/box-cache/road-waymo
```

These commands prepare caches only. The [native mount guidance](#e001b-bbox-extension) still applies. Local checks: `uv run --locked --extra cpu python -m unittest discover -s tests -p test_e001c.py`.

## E001c training and evaluation

Use the existing frozen E001 collections/setups and E001c `box-cache/{loki,road-waymo}/`; native storage is unnecessary. The [final protocol](experiments/E001c-bbox-inputs/README.md#inputs-and-bounded-comparison) fixes BiLSTM and `boxes` (19 inputs), `boxes-2d-size-vel` (21), `boxes-2d-3d-size-vel` (24). All share four flags, source-only normalization and E001/E001b's 13 evaluation axes.

On `aalto`, the isolated checkout `/home/user20/projects/pedestrian-behavior-labeling-e001c` links its ignored E001/E001c output roots to the existing data. After pulling/verifying the intended `e001c-box-cache` revision, run:

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e001c
uv run --locked --extra cu118 python scripts/train-e001c-seeds.py --jobs 2
```

This launches **30 attempts / 60 test cells**, seeds 0–4, max 75 epochs/patience 8, with two concurrent processes and two CPU threads per process. `--jobs 1` is sequential; `--seeds 0` runs six attempts. A fresh timestamped `outputs/experiments/E001c/runs/seeds-<UTC>/` contains `sweep.json`, per-attempt logs and readable source/configuration/BiLSTM/seed directories. Optional `--output <fresh-directory>` names the batch. Failures stop the queue and propagate, preserving evidence; no resume/retry. Reuse the [E001 tmux guidance](#e001-multiple-seeds) if needed.

For one attempt:

```bash
uv run --locked --extra cu118 python scripts/train-e001c.py \
  --source road-waymo --configuration boxes --seed 0 --device cuda \
  --output outputs/experiments/E001c/runs/road-boxes-seed0
```

Single attempts default to 75/8 and accept `--seed`, `--epochs`, `--patience`. Local commands use `--extra cpu --device cpu`. `--smoke` restricts a ROAD CUDA attempt to one epoch, two training batches and one source-validation batch; it never evaluates held-out tests. Comparisons reload the source-validation-selected checkpoint, then evaluate both tests. Local checkpoints/predictions, PNG/SVG plots and tidy W&B step/epoch/final namespaces reuse the shared runner. W&B names include E001c/source/final configuration/BiLSTM/seed/UTC time; no model or prediction artifacts are uploaded. The 3D size-velocity variant remains a redundant-input control, as documented in the protocol. Full comparisons remain user-launched.

## E001 models

The [model protocol](experiments/E001-kinematic-transfer/README.md#first-diagnostic-baseline) defines A (framewise MLP) and B (one-layer BiLSTM), with the same encoder/linear-head structure and independent weights. Generate data/model expected/actual acceptance evidence in a fresh directory:

```bash
uv run --locked --extra cpu python scripts/check-e001-data.py \
  --output outputs/experiments/E001/models/acceptance-local
```

On `aalto`, pull/verify the intended revision, use `--extra cu118` and a fresh output path. CUDA acceptance checks run when a GPU is available; the local CPU report records that check as skipped. Open the generated `index.html`.

Run this after obtaining `batch` above, through the same uv environment:

```python
import torch
from pedestrian_behavior.experiments.e001 import build_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model("K+T+R", "B").to(device).eval()  # "A" for framewise
with torch.no_grad():
    logits = model(batch["inputs"].to(device), batch["lengths"])  # lengths stay on CPU
predictions = logits.argmax(dim=-1)
# Only non-padding predictions are meaningful; score only accepted GT slots.
```

Logits have shape `[B,T,4]`; padded logits are zero, internal missing slots remain predictions. This is model inference/acceptance only; Use the fixed single-attempt command below for training and final evaluation.


## E001 training and evaluation

Both frozen collections/setups must be available under `outputs/experiments/E001/{reader-preparation,data-setup}/{loki,road-waymo}/`. Native files are unnecessary. The command uses the [fixed protocol](experiments/E001-kinematic-transfer/README.md#loss-and-training), selects only on source validation, reloads `best.pt`, then evaluates both held-out tests using source normalization.

```bash
uv run --locked --extra cpu python scripts/train-e001.py \
  --source loki --configuration K --variant A --device cpu \
  --output outputs/experiments/E001/runs/loki-k-a-seed0
```

Use `--extra cu118 --device cuda` on `aalto` after Git push/pull and revision verification. Configurations are `K`, `K+T`, `K+T+R`, `RAW`; variants are A/B. Single attempts accept `--seed`, `--epochs` and `--patience`; defaults retain the original 0/30/5 protocol. W&B names include E001, source, configuration, `MLP`/`BiLSTM`, requested seed and UTC attempt time; see [naming and logging](experiments/E001-kinematic-transfer/README.md#wb-workspace-and-logging). Output directories must be fresh, including after failure. No resume/retry is implemented. W&B errors propagate after saving available local evidence.

Each attempt contains config/provenance/status, epoch history, per-update `steps.jsonl`, `best.pt`, `last.pt`, dataset-specific `metrics.json` and pickle-free `predictions.npz`, and PNG/SVG plots. Checkpoints and full predictions stay local; W&B receives configuration/provenance, per-update training CE, epoch training/validation curves and final metrics/tables/PNG plots. Subsequent runs also save `training_f1` and log `train/macro_f1` against `epoch`; this uses existing training forwards with dropout/changing weights, as [documented](experiments/E002b-normalization-capacity/README.md#online-training-f1--2026-10-26). Provenance and denominators stay in configuration rather than metric history. Before valuable runs, arrange a separate backup; external backup storage remains **TBD**.

Open the [manual E001 workspace](https://wandb.ai/yammo-unipd/pedestrian-behaviour-labeling?nw=71j6lc3jv4g) for the main native curves and collapsible final-evaluation/observation-strata sections. Automatic panel generation is disabled in that saved view. Detailed tables remain available in each run; local numerical files retain all metrics. [Metric names and axes](experiments/E001-kinematic-transfer/README.md#wb-workspace-and-logging) are fixed separately from W&B's internal logging-row counter.

### E001 multiple seeds

The [accepted repetition round](experiments/E001-kinematic-transfer/README.md#multiple-seed-launcher-2026-10-09) uses **75 maximum epochs / patience 8 / training seeds 0–4**: 80 attempts and 160 evaluation cells, including fresh seed-0 runs. Splits and source normalization remain frozen. The launcher defaults to **two separate processes sharing the selected GPU**; each has two CPU compute threads and zero loader workers. `--jobs 1` runs sequentially; `--seeds 0 1 2` gives the smaller 48-attempt matrix. Increasing concurrency may increase GPU/CPU/I/O contention; no throughput gain is promised.

On `aalto`, use the isolated checkout prepared at the revision from branch `e001-multiple-seeds`; its ignored E001 output directory links to the existing frozen data/output root. The original checkout and its 50/8 working edit stay intact. Run directly on the GPU laptop, or first connect from the ThinkPad using `ssh -F ~/.ssh/config aalto`:

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e001-seeds
git rev-parse HEAD
tmux new -s e001-seeds
uv run --locked --extra cu118 python scripts/train-e001-seeds.py --jobs 2
```

Detach with **Ctrl-b, then d**; reconnect with `tmux attach -t e001-seeds`. An automatically fresh `outputs/experiments/E001/runs/seeds-<UTC timestamp>/` contains `sweep.json`, per-attempt log files in `logs/`, and separate readable `<source>-<configuration>-<MLP|BiLSTM>-seed<N>/` directories. Supply `--output <fresh-directory>` to name the batch explicitly. If a child fails, the launcher stops new launches, interrupts other active children and exits with failure, preserving available evidence. No automatic retries or resume. Use a fresh batch directory for a manually restarted subset of seeds.

The separate GPU smoke command uses one epoch, two training batches and one source-validation batch. It logs to the same W&B project with `job_type=gpu-smoke`, never accesses held-out tests and is not a comparison result:

```bash
uv run --locked --extra cu118 python scripts/train-e001.py \
  --source road-waymo --configuration K --variant B --device cuda --smoke \
  --output outputs/experiments/E001/runs/road-k-b-gpu-smoke
```

Generate the extended expected/actual report with `scripts/check-e001-data.py --output <fresh-directory>` through uv. Recompute metrics without inference:

```python
from pedestrian_behavior.evaluation import load_predictions, prediction_metrics, stratified_metrics
from pedestrian_behavior.experiments.e001 import CLASSES, STRATA
tracks = load_predictions("outputs/experiments/E001/runs/loki-k-a-seed0/loki-test/predictions.npz")
primary = prediction_metrics(tracks, len(CLASSES))
strata = stratified_metrics(tracks, len(CLASSES), STRATA)
```

`experiments.e001_run.plots()` can regenerate PNG/SVG exports from these results plus saved history/selection. Saved arrays retain every non-padding prediction, targets/GT masks, offsets, identities, archive references, source/grid times, condition memberships and individual 2D provenance flags.

## E001b training and evaluation

[E001b](experiments/E001b-2d-bbox-contribution/README.md) reuses E001 training/evaluation/reporting through thin wrappers. The two inputs are `availability` (14 columns) and `geometry` (20); both use BiLSTM only. Defaults are seed 0, 75 epochs and patience 8; the sweep declares seeds 0–4, two sources and two inputs: **20 training runs / 40 evaluation cells**, reusing matching E001 K+T+R BiLSTM baselines. Numeric baseline/bbox normalization comes from the training source for both tests. Existing E001 commands/defaults stay unchanged.

Use the isolated checkout `/home/user20/projects/pedestrian-behavior-labeling-e001b` on `aalto`. Its own ignored output links point to the original checkout's generated E001/E001b artifacts; the active E001 training checkout/environment is never updated. Code transfer is Git fetch/checkout with verified revision. From the isolated checkout, one fresh attempt:

```bash
/home/user20/.local/bin/uv run --locked --extra cu118 python scripts/train-e001b.py \
  --source road-waymo --configuration geometry --device cuda --seed 0 \
  --output outputs/experiments/E001b/runs/road-geometry-seed0
```

After E001 completes, run the full E001b matrix on the laptop:

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e001b
tmux new -s e001b \
  '/home/user20/.local/bin/uv run --locked --extra cu118 python scripts/train-e001b-seeds.py --jobs 2'
```

Detach with `Ctrl-b d`; reconnect with `tmux attach -t e001b`. The launcher creates a timestamped fresh directory, per-attempt logs and `sweep.json`; failures stop the queue and propagate. No resume or retries. `--output`, `--jobs`, `--seeds` and `--device` are explicit overrides. Single-attempt `--epochs`/`--patience` changes are recorded deviations; the sweep fixes 75/8. Commands read saved caches; native mounts are needed only to prepare them.

A separate ROAD CUDA smoke uses `--smoke` with either configuration and a fresh output directory: one epoch, at most two training batches and one source-validation batch, with actual W&B logging and local checkpoint/plot checks. It never evaluates held-out tests or counts as a comparison result. Full checkpoints/predictions stay local. W&B keeps E001's step/epoch/evaluation namespaces, with additional verified-bbox strata and metadata in config. [Implementation and acceptance](experiments/E001b-2d-bbox-contribution/README.md#shared-runner-and-launcher-2026-10-09) record evidence.

## E001d temporal capacity control

[E001d](experiments/E001d-temporal-capacity-control/README.md) adds a framewise K+T+R MLP with 30,342 parameters, matched to the original E001 BiLSTM's 30,340. It reuses the original K+T+R MLP/BiLSTM seed0–4 attempts as controls and the E001 runner/data setup. Original E001 held-out tests informed development; this follow-up is not a pristine-test claim. On `aalto`, after pulling and verifying the intended revision in `/home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation`, launch exactly ten new runs:

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation
git rev-parse HEAD
uv run --locked --extra cu118 python scripts/train-e001d-seeds.py --jobs 2 --device cuda
```

The E001 outputs are already linked in that evaluation checkout. Outputs go to a fresh timestamped `outputs/experiments/E001d/runs/` directory. Set `--jobs 1` for sequential execution or supply `--output <fresh-directory>`. The [completed five-seed results](experiments/E001d-temporal-capacity-control/README.md#results) compare the matched MLP with both original controls.

## E002a pretrained-feature feasibility

The [E002a behavior pilot](experiments/E002a-feature-feasibility/README.md) has separate preparation, calibration, integration and training commands below. Use its isolated CUDA extractor environment and pinned author clones/weights; the main E001 environment and caches remain unchanged. RGB cache reads verify native source file identity, so keep the native dataset partition mounted during RGB training even though the model consumes saved CLS features. The earlier bounded probe (`scripts/probe-e002a.py --help`) checks native crops, semantic BEV/alignment and resources without behavior training, held-out scoring, W&B or full caches.

The [pilot specification](experiments/E002a-feature-feasibility/README.md#deferred-training-pilot) fixes scope, dropout, fitting and sequential execution. The implementation reuses E001 loss, validation selection, checkpoints, metrics, plots and W&B; the pilot evaluates source validation only.

### E002a feature caches

On 17 November the old `indexed-road-waymo` cache was removed with user approval to make room for E005. Older ROAD D-DITR commands require rebuilding it; LOKI and RGB caches are retained. [Retirement record](experiments/E005-spatial-representations/implementation.md#full-preparation-launch).

The [cache inventory](experiments/E002a-feature-feasibility/README.md#cache-inventory-and-retirement--2026-10-22) records current paths. The old450 GB point LRU was deleted at the user's request; geometry and geometry+RGB training remain independent of it. Historical LRU cache utilities below can recreate that cache; current training cannot. Indexed storage and training wiring pass bounded checks; full preparation and operational acceptance remain pending. Existing prototype shards remain usable, while new preparation extracts directly from native sweeps.

The standalone indexed builder reads native LiDAR directly and does not use the retired LRU. The verified builder checkout on aalto is `/home/user20/projects/pedestrian-behavior-labeling-indexed-build`; its outputs alias the canonical root. It leaves the other checkouts unchanged. From that checkout, prepare **one source at a time**:

```bash
probe_root="$PWD/outputs/experiments/E002a"
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/build-e002a-point-cache.py \
  --device cuda --dataset road-waymo --output "$probe_root/indexed-road-waymo"
```

For LOKI, change `--dataset` to `loki` and `--output` to `"$probe_root/indexed-loki"`. Check remaining space after the first source; the208 GB ROAD and112–251 GB LOKI projections are estimates. Each command prepares only frozen eligible source training/validation tracks, using the existing full-sweep5 cm D-DITR input and target-specific20 cm output pooling. Features are stored FP16 and loaded FP32. No RGB inference, W&B or training is invoked. `--min-free-gb` defaults to20 (decimal GB); it guards each frame write, not total-cache fit. Fresh directories only; failures propagate with local `cache.json` evidence, no automatic retry/resume. A successful root publishes `manifest.json` after scene checksum/readback and frozen-input checks. For bounded native acceptance only, add `--max-scenes 1 --max-frames-per-scene 2`; that manifest is explicitly tagged partial. **Training wiring remains pending:** the existing full-arm trainer does not consume this format yet. [Builder protocol/evidence](experiments/E002a-feature-feasibility/README.md#standalone-indexed-cache-builder--2026-10-22).

Run from the isolated aalto checkout using its pinned extractor environment. This prepares **all frozen eligible training/validation RGB**, with3× crops; it performs no behavior training or test inference:

```bash
probe_root="$PWD/outputs/experiments/E002a"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/cache-e002a.py \
  --device cuda --dataset both --kind rgb \
  --point-cache-gb 450 \
  --output "$probe_root/rgb-cache-preparation"
```

RGB defaults to`outputs/experiments/E002a/rgb-cache/`; LiDAR defaults to`outputs/experiments/E002a/point-cache/`. Set`--rgb-cache-root`, `--point-cache-root`, `--point-cache-gb` and`--min-free-gb` without editing code. GB is decimal;450 GB is one shared point-payload ceiling, excluding RGB/index/temp files. Keep the20 GB free-space guard and operating headroom. A fresh evidence`--output` is required; matching immutable feature entries may be reused. One cache owner, zero workers. [Schemas, identities and failure semantics](experiments/E002a-feature-feasibility/README.md#production-feature-caches--2026-10-21).

Point entries are supplied lazily on misses by `FeatureSupply.iter_points(dataset, locator)`; measured `point_cost` references survive eviction and remain unknown until first measurement. `--kind points` explicitly warms the source population and is optional. Avoid full warming merely to fill the LRU. For bounded native/GPU acceptance on the six existing development tracks, use fresh dedicated roots:

```bash
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/check-e002a-cache.py \
  --device cuda --selection "$probe_root/execution-probe-04/execution.json" \
  --rgb-cache-root "$probe_root/cache-check-data/rgb" \
  --point-cache-root "$probe_root/cache-check-data/points" \
  --point-cache-gb 450 --output "$probe_root/cache-check"
```

This caches six complete RGB tracks and at most two usable point frames/track, then checks warm/reopened hits, independent native re-encoding, shared-frame reuse, capacity reduction and unchanged input/RNG evidence. It also compares bounded scene-image reuse against independent per-track extraction exactly. `--selection` may bound preparation requests; it never changes union populations or permits held-out tracks. Preparation groups requests by scene and reuses at most2 GB decoded images in RAM; saved crop semantics and16-crop encoder batches stay unchanged. Cache checking logs locally, with no W&B or training.

The accepted full RGB preparation is already complete at `rgb-cache-preparation-03/cache.json`:15,925 tracks, with every entry read back successfully. To repeat the hits-only integrity/GT-support audit, choose a fresh output:

```bash
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/audit-e002a-rgb.py \
  --device cuda --preparation "$probe_root/rgb-cache-preparation-03/cache.json" \
  --output "$probe_root/my-rgb-audit"
```

For a bounded CPU-only output-pooling/storage diagnostic on existing frozen features (no encoder inference or production cache writes), choose a fresh output:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/measure-e002a-pooling.py \
  --output "$probe_root/my-output-pooling-measurement"
```

It compares original tokens, constant10/20 cm and original target-near tokens with20 cm context. Diagnostic FP16 storage does not enable FP16 training. [Measurement scope/results](experiments/E002a-feature-feasibility/README.md#output-pooling-measurement--2026-10-22).

The separate target-specific two-resolution prototype reuses those frozen outputs and six complete development tracks. It writes new scene shards, checks selections/integrity and times complete-track loading plus bounded model CE/backward/validation; it does not change production caches or launch a comparison run:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/prototype-e002a-indexed.py \
  --device cuda --output "$probe_root/my-indexed-prototype"
```

Defaults use `native-probe-07`, `output-pooling-20261022/measurement.json`, `execution-probe-04` and `geometry-revision-calibration/profile.json`; each is overridable. A fresh output and25 GB free disk are required; the GPU probe requires10 GiB free VRAM and stops on failures. [Protocol and acceptance](experiments/E002a-feature-feasibility/README.md#target-specific-indexed-prototype--2026-10-22).

### E002a source-validation pilot

The first full attempt exposed a [population-scale input-pipeline bottleneck](experiments/E002a-feature-feasibility/README.md#full-population-throughput-check--2026-10-22); meet the [agreed throughput gate](experiments/E002a-feature-feasibility/README.md#throughput-gate--agreed-2026-10-22) before further pilot execution. The gate remains a documentation prerequisite, not an automated launcher check. **Current training reads prepared caches only:** RGB NPZ/SQLite are read-only and LiDAR uses the source's completed indexed cache. No encoder loading, native feature generation, point LRU or fallback on a miss. Geometry reads neither cache; geometry+RGB never opens a point cache or asks for point costs. Enabled-only65/194/323→256 fusion, normalization, settings and source-validation selection are unchanged.

Use `/home/user20/projects/pedestrian-behavior-labeling-indexed-train` on aalto, with shared canonical outputs and explicit `PYTHONPATH`; the active dataset-builder checkout stays unchanged. Complete both source caches before the six-attempt launcher. A missing/incomplete/wrong-population cache fails before W&B initialization. The supplied source manifest and all small scene manifests are pinned and checked; binary chunks are verified on access. Packing costs come from precomputed counts, without opening feature payloads or running inference. Full attempts reject partial caches; smoke attempts may use partial roots only if every selected complete track is covered.

The accepted 23 October profile is stored separately from the checkouts. Use it with the matching execution code and extractor environment (fresh output directories):

```bash
probe_root="$PWD/outputs/experiments/E002a"
execution_root="/home/user20/projects/e002a-execution-optimizations-20261023"
execution_profile="$execution_root/calibration-chunk4-final/profile.json"
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/smoke-e002a.py \
  --profile "$execution_profile" \
  --rgb-preparation "$probe_root/rgb-cache-preparation-03/cache.json" \
  --indexed-cache-root "$probe_root" --output "$probe_root/my-indexed-integration"
```

Calibration retains the six complete development tracks and labelled shape stresses, reads their new pooled points and existing3× RGB fixtures, and measures real CE/backward/AdamW plus spatial concurrency. It preserves the78% VRAM allocation ceiling; frozen-miss reserve is zero because no encoder runs during fitting. The accepted profile uses up to four spatial frames per call, 1,810,000 ordinary padded tokens and 1,460,024 raw point tokens per physical microbatch; complete oversized tracks still use the existing fallback. [Execution measurements](experiments/E002a-feature-feasibility/README.md#execution-optimization-checks--2026-10-23) retain rejected larger budgets and asynchronous transfers. CPU point checks remain enabled using NumPy; GPU checks remain Torch operations. Feature caches need no rebuild.

After execution-code changes, revalidate the limits, then use the new complete output profile:

```bash
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/calibrate-e002a.py \
  --device cuda --indexed-cache-root "$probe_root" --reference-profile "$execution_profile" \
  --output "$execution_root/my-revalidated-calibration"
```

`--reference-profile` accepts completed profiles or explicit proposed settings; proposed settings become usable only after successful calibration. Revalidation measures an ordinary-mode boundary at or above the requested limit. Training requires a complete profile with matching execution hashes/backend/GPU and indexed point protocol. The smoke command makes first/repeated prepared reads (not guaranteed physically cold/warm disk) on both sources with actual W&B and checkpoint/plot/prediction reconstruction. These are operational checks, not comparison results; full-population throughput acceptance is separate.

Before the six attempts, measure complete64-track updates on shuffled, dense and long groups using the actual prepared pipeline:

```bash
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/check-e002a-throughput.py \
  --source road-waymo --arm g-rgb-dditr --device cuda \
  --profile "$execution_profile" \
  --rgb-preparation "$probe_root/rgb-cache-preparation-03/cache.json" \
  --output "$probe_root/my-road-throughput"
```

For a quick split, add `--breakdown`: only the same shuffled training group is run twice. LiDAR loading now overlaps one prepared CPU microbatch with model work; input iteration measures **consumer wait**, while nested point/RGB timers and `loader.prepared_seconds` measure background preparation and can overlap the remainder. Add `--serial` for non-overlapping stage attribution using the optimized reader. The remainder includes H2D, forward/backward, loss and optimizer/host bookkeeping; it is not pure GPU kernel time. Repeat per source/arm with fresh outputs. This is bounded operational timing with discarded weights, no W&B or held-out scoring. Each input-only case gets advisory-cold files with freshly reset chunk verification, then repeated files with retained process-local verification; `throughput.json` retains timings, packing/read counts and a conservative sampled stress-envelope extrapolation with explicit60 s overhead. It is not a measured full epoch or guaranteed cold/worst-case bound. [Readiness evidence](experiments/E002a-feature-feasibility/README.md#completed-caches-and-gpu-readiness--2026-10-23).

For one measured complete training+source-validation epoch, add `--full-epoch` instead of `--breakdown`. This runs the full frozen populations once with fresh verification/advisory-cold source pages, fixed seed/packing/settings, local per-update timings and source-validation metrics; weights are discarded. It records input wait, background preparation, data/model remainder, peak memory and assembly/cleanup time. W&B and checkpoint/plot export overhead are excluded, so this timing alone does not establish the complete operational or worst-case30-minute gate.

LiDAR frame preparation uses **four ordered CPU workers** by default. Override with `--point-workers N` on the single-run, pilot, calibration or smoke commands. Keep the BLAS/OpenMP limits above to avoid nested numerical threading; model-side PyTorch uses two CPU threads. `--worker-sweep` replaces the ordinary throughput cases with the same seeded64-track GPU update at1/2/4/8/16/32 workers (fresh-verification/advisory-cold and repeated reads). It preserves complete tracks/tensor order, records exact loss/token/packing parity and does not launch comparison training. The [worker measurements](experiments/E002a-feature-feasibility/README.md#parallel-frame-preparation--2026-10-23) select the default. `scripts/measure-e002a-spatial-chunks.py --help` exposes the bounded chunk/validation/physical-budget diagnostic; it records temporary overrides without changing a saved profile. Resource profiles from before the execution-code changes must be regenerated.

Then the manual six-attempt interface is:

```bash
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/train-e002a-pilot.py \
  --device cuda --profile "$execution_profile" \
  --rgb-preparation "$probe_root/rgb-cache-preparation-03/cache.json" \
  --indexed-cache-root "$probe_root"
```

Six sequential seed0 attempts: ROAD-Waymo then LOKI, each `g`, `g-rgb`, `g-rgb-dditr`; names `e002a-<source>-<arm>-s0`. Fresh outputs under `outputs/experiments/E002a/runs/pilot-<time>/`;100 epochs/patience15, effective64 tracks and warmup remain fixed. Both training and selection use frozen source development splits only. Read `sweep.json`, `history.json`, `steps.jsonl`, `packing.jsonl`, runtime read counters and W&B. Final paired validation changes/PNG/SVG comparisons are generated after all six; summaries reject mixed fusion or point-storage protocols. No retry/resume.

For one LiDAR attempt, replace the launcher with:

```bash
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/train-e002a.py \
  --source road-waymo --arm g-rgb-dditr --device cuda \
  --profile "$execution_profile" \
  --rgb-preparation "$probe_root/rgb-cache-preparation-03/cache.json" \
  --indexed-point-cache "$probe_root/indexed-road-waymo" \
  --output "$probe_root/runs/my-fresh-attempt"
```

`--indexed-point-cache` defaults to `outputs-root/experiments/E002a/indexed-<source>`; the sweep's `--indexed-cache-root` is their parent. Retired training options `--point-cache-root`, `--point-cache-gb`, `--min-free-gb` are removed; storage capacity/headroom belong to preparation. Geometry (`--arm g`) needs neither RGB preparation, point cache nor encoder probe. The existing [cache inventory](experiments/E002a-feature-feasibility/README.md#cache-inventory-and-retirement--2026-10-22) distinguishes training dependencies from historical fixtures.

### E002a geometry + RGB repeat, seeds 1–4

The [predeclared repeat](experiments/E002a-feature-feasibility/README.md#geometry--rgb-repeat--seeds-14-prepared-2026-10-28) runs eight source-validation attempts sequentially, with the unchanged E002a `g-rgb` model and a fresh output directory. Use the isolated E002a extractor environment on `aalto` after pulling this branch. A new calibration is required because the online train-F1 implementation changed hashed execution code; the matching fixed-limit profile is at `outputs/experiments/E002a/calibration-train-f1-seeds-20261028/profile.json`.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
e002a_root="$PWD/outputs/experiments/E002a"
uv run --no-project --python "$e002a_root/extractor-env/bin/python" python scripts/run-e002a-g-rgb-repeat.py \
  --device cuda --profile "$e002a_root/calibration-train-f1-seeds-20261028/profile.json" \
  --rgb-preparation "$e002a_root/rgb-cache-preparation-03/cache.json" \
  --output "$e002a_root/runs/g-rgb-seeds-1-4-$(date -u +%Y%m%d-%H%M%S)"
```

The launcher checks that both pinned native source roots are mounted before creating an output/W&B run. The 28 October first launch stopped before a training batch because the partition was unmounted; that failed sweep and W&B run remain evidence. The launcher creates a sweep record and per-attempt logs; failures stop the queue without retry or resume. Each attempt saves `training_f1` in `history.json` and logs W&B `train/macro_f1` and `val/macro_f1` per epoch, plus step loss. Training F1 is measured on changing training weights with dropout, so these curves do not give fixed-checkpoint train performance. The historical seed-0 run lacks training F1. No test or opposite-dataset evaluation is performed.

### E002a RGB seed history figures

The completed repeat is `outputs/experiments/E002a/runs/g-rgb-seeds-1-4-20261028-083613-197026/` on Aalto. To regenerate the two PNG/SVG figures there from saved histories, after the training checkout is idle and updated through Git:

```bash
uv run --no-project --python "$e002a_root/extractor-env/bin/python" python scripts/plot-e002a-g-rgb-histories.py \
  --runs-root "$e002a_root/runs/g-rgb-seeds-1-4-20261028-083613-197026" \
  --output "$e002a_root/rgb-seed-curves-20261028"
```

The current figures are also under ignored local `outputs/experiments/E002a/rgb-seed-curves-20261028/figures/`. The plot includes seeds1–4; seed0 lacks online training F1.

### Geometry + D-DITR follow-up

The post-pilot `g-dditr` diagnostic uses Geometry64 + D-DITR128 with only `geometry_valid` and `lidar_valid` flags. It does not need RGB preparation, the RGB cache or DINO weights. The six-attempt launcher above remains unchanged. The revalidated profile is already saved at `/home/user20/projects/e002a-execution-optimizations-20261023/calibration-g-dditr-followup/profile.json`; use it directly for a run. The commands below run from the new isolated checkout, whose `outputs` link points to the canonical Aalto output directory. They do not change the existing training checkout.

The profile is complete, so **skip this calibration command** unless execution code changes again. For a future revalidation, use the current completed profile as the reference and choose a fresh output directory; then point training to that new profile:

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-gdditr
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
probe_root="$PWD/outputs/experiments/E002a"
execution_root="/home/user20/projects/e002a-execution-optimizations-20261023"
execution_profile="$execution_root/calibration-chunk4-final/profile.json"
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/calibrate-e002a.py \
  --device cuda --indexed-cache-root "$probe_root" --reference-profile "$execution_profile" \
  --output "$execution_root/my-fresh-recalibration"
```

Run one source at a time, with a fresh output directory for each:

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-gdditr
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
probe_root="$PWD/outputs/experiments/E002a"
point_only_profile="/home/user20/projects/e002a-execution-optimizations-20261023/calibration-g-dditr-followup/profile.json"
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/train-e002a.py \
  --source road-waymo --arm g-dditr --device cuda \
  --profile "$point_only_profile" --indexed-point-cache "$probe_root/indexed-road-waymo" \
  --output "$probe_root/runs/my-g-dditr-road-waymo-s0"
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/train-e002a.py \
  --source loki --arm g-dditr --device cuda \
  --profile "$point_only_profile" --indexed-point-cache "$probe_root/indexed-loki" \
  --output "$probe_root/runs/my-g-dditr-loki-s0"
```

These are full source train/validation runs under the existing100-epoch /15-patience recipe, not a smoke or part of the original paired six-run summary. Keep each output directory fresh. See the [follow-up protocol and limits](experiments/E002a-feature-feasibility/README.md#post-pilot-geometry--d-ditr-follow-up--2026-10-24).

### E002b geometry and geometry + RGB

The independent launcher runs the three [E002b variants](experiments/E002b-normalization-capacity/README.md) for `g` and `g-rgb`: six sequential seed0 models per source,100 epochs maximum/patience15, complete source validation and no held-out evaluation. The shared LiDAR runner is separate; see below. Each model has its own W&B run, checkpoints and numerical evidence; the existing feature caches stay read-only.

Use the isolated E002b checkout on `aalto`. The accepted independent calibration is complete at the profile path below. Changing execution code requires a fresh calibration output. Existing E002a profiles are not accepted as E002b profiles.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
e002a_root="$PWD/outputs/experiments/E002a"
e002b_profile="$PWD/outputs/experiments/E002b/calibration-independent/profile.json"

uv run --no-project --python "$e002a_root/extractor-env/bin/python" python scripts/run-e002b-independent.py \
  --source road-waymo --device cuda --profile "$e002b_profile" \
  --rgb-preparation "$e002a_root/rgb-cache-preparation-03/cache.json" \
  --output outputs/experiments/E002b/runs/road-independent-s0

uv run --no-project --python "$e002a_root/extractor-env/bin/python" python scripts/run-e002b-independent.py \
  --source loki --device cuda --profile "$e002b_profile" \
  --rgb-preparation "$e002a_root/rgb-cache-preparation-03/cache.json" \
  --output outputs/experiments/E002b/runs/loki-independent-s0
```

Keep each output directory fresh and do not update this checkout while its launcher is running. Add `--arms g` or `--arms g-rgb` to run only that arm's three variants. `scripts/train-e002b.py --help` exposes a single explicit arm/variant attempt. No resume, retry, cache rebuild or encoder inference is introduced.

For later recalibration, choose a new output directory and point subsequent training at its `profile.json`:

```bash
uv run --no-project --python "$e002a_root/extractor-env/bin/python" python scripts/calibrate-e002b.py \
  --device cuda \
  --reference-profile /home/user20/projects/e002a-execution-optimizations-20261023/calibration-g-dditr-followup/profile.json \
  --output outputs/experiments/E002b/my-fresh-calibration
```

### E002c RGB temporal dropout

The [completed E002c diagnostic](experiments/E002c-rgb-regularization/README.md) ran `g-rgb` with `norm` and `temporal-small`, each at temporal dropout 0.3 and 0.5, on both sources. The old 0.1 E002b runs are controls. These are the original reproducibility commands: the E002b runner and output paths remain unchanged. The completed calibration measured the changed code at 0.1 dropout, which has the same tensor shapes as 0.3/0.5.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
e002a_root="$PWD/outputs/experiments/E002a"
e002b_root="$PWD/outputs/experiments/E002b"
probe_id="dropout-$(date -u +%Y%m%d-%H%M%S)"
for source in road-waymo loki; do
  uv run --no-project --python "$e002a_root/extractor-env/bin/python" python scripts/run-e002b-independent.py \
    --source "$source" --arms g-rgb --variants norm temporal-small --dropouts 0.3 0.5 \
    --device cuda --profile "$e002b_root/calibration-rgb-dropout-d6babbd/profile.json" \
    --rgb-preparation "$e002a_root/rgb-cache-preparation-03/cache.json" \
    --output "$e002b_root/runs/$probe_id-$source" || break
done
```

Each source launches four sequential attempts with distinct W&B names and local evidence. The completed runs used revision `ca46415` and fresh output identifier `dropout-20261028-114606`. No held-out test was opened.

### E002c RGB branch dropout

The [completed four-run comparison](experiments/E002c-rgb-regularization/README.md#rgb-branch-dropout--completed-2026-10-29) kept the `g-rgb temporal-small` temporal dropout at0.1 and tested track-consistent RGB branch dropout0.3/0.5. The historical command below starts full source-validation training; it does not open held-out tests.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
e002a_root="$PWD/outputs/experiments/E002a"
e002c_profile="$PWD/outputs/experiments/E002b/calibration-rgb-branch-20261028/profile.json"
attempt_id="rgb-branch-$(date -u +%Y%m%d-%H%M%S)"
for source in road-waymo loki; do
  for rgb_dropout in 0.3 0.5; do
    uv run --no-project --python "$e002a_root/extractor-env/bin/python" python scripts/train-e002b.py \
      --source "$source" --arm g-rgb --variant temporal-small --dropout 0.1 \
      --rgb-branch-dropout "$rgb_dropout" --device cuda \
      --profile "$e002c_profile" \
      --rgb-preparation "$e002a_root/rgb-cache-preparation-03/cache.json" \
      --output "outputs/experiments/E002c/runs/$attempt_id-$source-rgbdrop${rgb_dropout#0.}0" || break 2
  done
done
```

Use a fresh attempt identifier if rerunning. Each attempt has its own W&B run, checkpoint and local predictions.

### E002d RGB + LiDAR complementarity

The [four-run E002d pilot](experiments/E002d-rgb-lidar-complementarity/README.md) uses the single-model trainer sequentially: ROAD-Waymo then LOKI, each with RGB branch dropout0 and0.5. Temporal dropout stays0.1; LiDAR dropout is unchanged. The combined-model CUDA calibration is complete at revision `d81a97a`; use that exact Aalto checkout and its existing RGB/indexed-point caches. This command starts source-validation training only.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
e002a_root="$PWD/outputs/experiments/E002a"
e002d_root="$PWD/outputs/experiments/E002d"
attempt_id="fusion-$(date -u +%Y%m%d-%H%M%S)"
for source in road-waymo loki; do
  for drop in 0 50; do
    uv run --no-project --python "$e002a_root/extractor-env/bin/python" python scripts/train-e002b.py \
      --source "$source" --arm g-rgb-dditr --variant temporal-small --dropout 0.1 \
      --rgb-branch-dropout "0.$drop" --device cuda \
      --profile "$e002d_root/calibration-20261030-sequential-ready/profile.json" \
      --rgb-preparation "$e002a_root/rgb-cache-preparation-03/cache.json" \
      --indexed-point-cache "$e002a_root/indexed-$source" \
      --output "$e002d_root/runs/$attempt_id-$source-rgbdrop$drop" || break 2
  done
done
```

This runs source-validation training only and stops launching further attempts if one fails. Each attempt has separate local/W&B evidence. Do not reuse an output directory. The earlier E002b LiDAR-only reference is retained without retraining; its interrupted LOKI training remains a comparison limitation.

### E002d follow-up: LiDAR descriptor dropout

This launches the separate two-run geometry + LiDAR control, ROAD-Waymo then LOKI, with track-consistent dropout at 0.5 after the LiDAR branch LayerNorm. It has no RGB branch and uses no RGB cache. The exact CUDA calibration is complete; use the profile described in the [E002d record](experiments/E002d-rgb-lidar-complementarity/README.md#follow-up-lidar-branch-regularization). The command stops after a failed attempt and uses fresh output directories:

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
e002a_root="$PWD/outputs/experiments/E002a"
e002d_root="$PWD/outputs/experiments/E002d"
attempt_id="lidardrop-$(date -u +%Y%m%d-%H%M%S)"
for source in road-waymo loki; do
  uv run --no-project --python "$e002a_root/extractor-env/bin/python" python scripts/train-e002b.py \
    --source "$source" --arm g-dditr --variant temporal-small --dropout 0.1 \
    --lidar-branch-dropout 0.5 --device cuda \
    --profile "$e002d_root/calibration-lidar-dropout-20261102/profile.json" \
    --indexed-point-cache "$e002a_root/indexed-$source" \
    --output "$e002d_root/runs/$attempt_id-$source-lidardrop50" || break
done
```

Each attempt gets its own W&B run and fresh local output. No training is started by calibration. After these runs, the planned comparison is exploratory opposite-dataset validation; held-out tests remain untouched.

### E002e weight-decay sensitivity

The original [E002e check](experiments/E002e-weight-decay-sensitivity/README.md) compares `g-rgb / temporal-small` with AdamW weight decay0.01 and0.1 against the existing0.0001 E002b controls. Those four attempts are complete. The historical launch command below records the original execution, including its wait and calibration.

```bash
(
set -euo pipefail
cd /home/user20/projects/pedestrian-behavior-labeling-e002e
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
outputs_root="/home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation/outputs"
e002a_root="$outputs_root/experiments/E002a"
attempt_id="wd-$(date -u +%Y%m%d-%H%M%S)"
profile_dir="$outputs_root/experiments/E002b/calibration-e002e-$attempt_id"

tail --pid=765491 -f /dev/null
uv run --no-project --python "$e002a_root/extractor-env/bin/python" python scripts/calibrate-e002b.py \
  --experiment E002b --device cuda \
  --reference-profile /home/user20/projects/e002a-execution-optimizations-20261023/calibration-chunk4-final/profile.json \
  --fixtures "$e002a_root/execution-probe-04" \
  --output "$profile_dir"

for source in road-waymo loki; do
  for wd in 0.01 0.1; do
    wd_id="${wd/./p}"
    uv run --no-project --python "$e002a_root/extractor-env/bin/python" python scripts/train-e002e.py \
      --source "$source" --weight-decay "$wd" --device cuda \
      --outputs-root "$outputs_root" --profile "$profile_dir/profile.json" \
      --rgb-preparation "$e002a_root/rgb-cache-preparation-03/cache.json" \
      --output "$outputs_root/experiments/E002e/runs/$attempt_id-$source-wd$wd_id"
  done
done
)
```

#### E002e weight decay 1.0 follow-up

This adds one seed0 run per source with weight decay1.0; all other settings stay fixed. The runs are sequential and use fresh local directories. Reuse the accepted calibration and prepared RGB cache from the original E002e comparison; no calibration or cache build is needed.

```bash
(
set -euo pipefail
cd /home/user20/projects/pedestrian-behavior-labeling-e002e
git pull --ff-only origin e002a-feature-feasibility
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
outputs_root="/home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation/outputs"
e002a_root="$outputs_root/experiments/E002a"
attempt_id="wd1p0-$(date -u +%Y%m%d-%H%M%S)"
profile="$outputs_root/experiments/E002b/calibration-e002e-wd-20261102-185738/profile.json"

for source in road-waymo loki; do
  uv run --no-project --python "$e002a_root/extractor-env/bin/python" python scripts/train-e002e.py \
    --source "$source" --weight-decay 1.0 --device cuda \
    --outputs-root "$outputs_root" --profile "$profile" \
    --rgb-preparation "$e002a_root/rgb-cache-preparation-03/cache.json" \
    --output "$outputs_root/experiments/E002e/runs/$attempt_id-$source-wd1p0"
done
)
```

### E002b shared LiDAR training

`scripts/train-e002b-lidar-group.py` trains the three `g-dditr` variants with shared training and validation preparation. Each retains its own initialization, dropout RNG, optimizer, stopping, W&B run, checkpoints and predictions. It loads each physical batch once, then runs the models sequentially; model computation and device transfers remain separate. Caches are read-only. Full source validation and the100/15 recipe are unchanged.

Use the separate shared-training checkout; leave the independent checkout unchanged while its launcher runs. The shared runner requires its own completed exact-code calibration, not the independent geometry/RGB profile. Local numerical checks and timing pass; the actual shared W&B smoke awaits specific approval. See [acceptance and timing](experiments/E002b-normalization-capacity/README.md) before launching.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-shared
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
e002a_root="$PWD/outputs/experiments/E002a"
group_profile="$PWD/outputs/experiments/E002b/calibration-lidar-group-extractor/profile.json"

uv run --no-project --python "$e002a_root/extractor-env/bin/python" python scripts/train-e002b-lidar-group.py \
  --source road-waymo --device cuda --profile "$group_profile"

uv run --no-project --python "$e002a_root/extractor-env/bin/python" python scripts/train-e002b-lidar-group.py \
  --source loki --device cuda --profile "$group_profile"
```

Default output directories are fresh and timestamped under `outputs/experiments/E002b/runs/`; never reuse an attempt directory. These commands run only the three LiDAR variants per source, so geometry/RGB training already underway need not be repeated. `scripts/run-e002b-all.py --help` exposes the combined per-dataset launcher for future complete nine-model runs; it needs both independent and shared calibration profiles. No resume or retry is added.

To recalibrate the group and repeat the bounded shared-versus-independent timing check, choose a fresh output directory:

```bash
uv run --no-project --python "$e002a_root/extractor-env/bin/python" python scripts/calibrate-e002b-lidar-group.py \
  --reference-profile /home/user20/projects/e002a-execution-optimizations-20261023/calibration-g-dditr-followup/profile.json \
  --output outputs/experiments/E002b/my-fresh-group-calibration
```

This checks one complete64-track training update per model and one validation batch on each source, after warming the same input schedule. It discards weights and logs no W&B run. Timings include CPU preparation and GPU updates; source assembly, model construction and final evidence exports are outside those timings. It does not measure a complete epoch or a worst-case workload.

### E002b interrupted-checkpoint evaluation

The [LOKI checkpoint recovery](experiments/E002b-normalization-capacity/README.md#evaluation-only-checkpoint-exports--approved2026-10-27) exports the three selected best models from the interrupted23-epoch LiDAR group. This is a separate validation-only command; it does not restart training or change the original attempts. Use the dedicated evaluation checkout and original CUDA12.6 extractor environment:

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python scripts/evaluate-e002b-loki-dditr-checkpoints.py
```

Defaults pin the verified original group and saved inference limits, then choose a fresh timestamped evaluation directory under `outputs/experiments/E002b/runs/`. `--original-run`, `--profile`, `--outputs-root` and `--output` expose their explicit paths. The command requires CUDA, validates checkpoint/frozen-input identities and reproduced validation metrics, and saves full predictions, strata and PNG/SVG plots before creating three linked W&B evaluation-only records. Checkpoints/full predictions remain local. Original training histories/statuses/W&B runs are untouched; stale training profiles are neither rewritten nor accepted as a new training calibration. Each invocation creates a new export and three new W&B records, so it is unnecessary for ordinary viewer refreshes. In the viewer choose **Validation (E002/E003)** and look for the evaluation-only labels.

### E002a/E002b saved-results comparison

The [26-model review](experiments/E002b-normalization-capacity/results-review.md) can be regenerated from the existing local run artifacts, without inference, GPU use or W&B logging:

```bash
uv run --locked --extra cpu python scripts/summarize-e002ab.py \
  outputs outputs/experiments/E002b/my-fresh-results-review
```

Run from a checkout with the canonical outputs tree attached. On `aalto`, use `--extra cu118` instead of `--extra cpu`. The command verifies the frozen eight E002a /18 E002b checkpoint matrix, reconstructs metrics from saved predictions and checks common GT/times/conditions before writing JSON, CSV and PNG/SVG comparisons. It rejects missing/duplicate models and an existing destination; use a fresh destination when rerunning. Original attempts and feature caches remain unchanged. The three recovered LOKI exports count as their original interrupted models, not new replicates.

### E002a feature diagnostics

The [DINO patch visual check](experiments/E002a-feature-feasibility/README.md#dino-patch-visual-check--2026-10-19) adds PCA/similarity panels and a corrected crop gallery from the same development sample: `scripts/check-e002a-rgb.py --help`. It reuses the completed probe and original checkpoint without a segmentation head or training.

Add `--compare-crop-scales` with a fresh output directory for the [1.5×/2×/3× side-by-side diagnostic](experiments/E002a-feature-feasibility/README.md#crop-size-visual-comparison--2026-10-19); every crop remains 256×256. These earlier diagnostics retain their original scales; the E002a pilot now uses cached CLS from3× crops.

For [ten full-track window videos](experiments/E002a-feature-feasibility/README.md#whole-track-window-videos--2026-10-19), use `scripts/video-e002a-tracks.py --help` in the same isolated GPU environment. Each combines a 3× RGB crop with nested 1.5×/2×/3× outlines and target-centered semantic LiDAR with 15/20/30 m radius rings.

For the [frozen D-DITR/Utonia PCA comparison](experiments/E002a-feature-feasibility/README.md#frozen-point-feature-pca--2026-10-20), reuse those ten tracks in the isolated extractor environment:

```bash
probe_root="$PWD/outputs/experiments/E002a"
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/check-e002a-points.py \
  --probe "$probe_root/native-probe-07" \
  --videos "$probe_root/track-window-videos" \
  --utonia-code "$probe_root/dependencies/utonia" \
  --utonia-weights "$probe_root/weights/utonia.pth" \
  --output "$probe_root/point-pca-comparison" --device cuda
```

The output directory must be fresh. PCA is fitted once per encoder on a balanced training-only sample from both datasets. RGB and both point-feature BEVs share native frame/point identities; colors are arbitrary, independently fitted per encoder and fixed across videos. No behavior training or segmentation accuracy evaluation.

For the bounded [frozen semantic-head transfer check](experiments/E002a-feature-feasibility/README.md#frozen-semantic-head-transfer-check--2026-10-20), use the same isolated GPU environment:

```bash
probe_root="$PWD/outputs/experiments/E002a"
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/check-e002a-semantics.py \
  --probe "$probe_root/native-probe-07" \
  --output "$probe_root/semantic-transfer" --device cuda
```

This scores the existing frozen nuScenes head on seven timestamp-matched Waymo development frames, with a declared common taxonomy. It saves local numerical fixtures, confusion PNG/SVG, GT/prediction BEVs and a report. Fresh output required; no training or held-out evaluation.

For the authorized [fresh linear semantic head](experiments/E002a-feature-feasibility/README.md#frozen-feature-linear-semantic-probe--2026-10-20) over the same frozen backbone, use the same isolated environment:

```bash
probe_root="$PWD/outputs/experiments/E002a"
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/probe-e002a-linear.py \
  --probe "$probe_root/native-probe-07" \
  --output "$probe_root/linear-semantic-probe" --device cuda
```

Fresh output required. This extracts a bounded 48-training/12-validation-frame sample from separate existing development clips, trains only a nine-class affine head, and compares it with the original head and a taxonomy-only control. No behavior model, backbone updates, LOKI supervision or held-out scoring.

The bounded [execution/feature-supply probe](experiments/E002a-feature-feasibility/README.md#execution-and-feature-supply-probe--2026-10-21) caches3× RGB CLS for six complete development tracks and compares native D-DITR extraction, shared cache I/O and ordinary/recomputed/offloaded spatial workloads:

```bash
probe_root="$PWD/outputs/experiments/E002a"
uv run --no-project --python "$probe_root/extractor-env/bin/python" python scripts/probe-e002a-execution.py \
  --probe "$probe_root/native-probe-07" \
  --output "$probe_root/execution-probe" --device cuda
```

Fresh output required. No additional point subsampling, temporal truncation, behavior fitting or held-out access. Larger resource microbatches repeat a real track as a shape test; they are not independent training examples.

For a metadata-only [400 GB cache simulation](experiments/E002a-feature-feasibility/README.md#bounded-cache-simulation--2026-10-21), using local frozen train/validation archives and the completed probe's size estimates:

```bash
uv run --locked --extra cpu python scripts/simulate-e002a-cache.py \
  --output outputs/experiments/E002a/cache-simulation
```

This replays six hypothetical source epochs without native reads, feature-cache construction, GPU inference or training. Sizes remain uncertain; the report separates cold/steady behavior and size sensitivities.

## E003a structured observation masking

The [agreed E003a comparison](experiments/E003a-structured-observation-masking/README.md) adds two sequential seed0 masked-training attempts against the existing E002d fusion controls. It retains one presentation per source track/epoch, natural source-validation checkpoint selection, and source normalization on opposite validation. Final source masking diagnostics compare both models using identical masks. No held-out test inference or cache preparation.

Use the existing Aalto checkout and prepared-feature environment. The current code already has a completed profile at `outputs/experiments/E003a/calibration/profile.json`, so the launcher below is ready. To recalibrate changed code, use a fresh directory; this performs bounded CUDA capacity checks, not full training or an efficiency guarantee:

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002e
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
e002a_root="$PWD/outputs/experiments/E002a"
e003a_profile_dir="$PWD/outputs/experiments/E003a/calibration-$(date -u +%Y%m%d-%H%M%S)"
uv run --no-project --python "$e002a_root/extractor-env/bin/python" python scripts/calibrate-e003a.py \
  --reference-profile outputs/experiments/E002d/calibration-20261030-sequential-ready/profile.json \
  --output "$e003a_profile_dir"
export E003A_PROFILE="$e003a_profile_dir/profile.json"
```

After successful calibration and bounded acceptance, launch ROAD-Waymo then LOKI:

```bash
bash scripts/run-e003a-sequential.sh
```

The launcher stops on failure and uses fresh timestamped directories under `outputs/experiments/E003a/runs/`. It fixes the agreed model, seed0 and masking recipe; the existing prepared RGB cache and both indexed point caches are read-only. Each attempt saves masks/history/checkpoints, natural source/opposite validation predictions/strata, final source diagnostics and its own W&B record. Checkpoints and full predictions remain local.

`E003A_PROFILE` selects a separately completed exact-code profile if recalibration uses another directory. `scripts/train-e003a.py --help` exposes explicit paths for a single attempt. An explicit `--smoke --smoke-selection <json>` restricts training and both validation datasets to declared development tracks; smoke outputs are integration evidence, never comparison results.

## E003b target-head adaptation

The [E003b protocol](experiments/E003b-target-head-adaptation/README.md) freezes the complete E002d/E003a fusion networks and trains only a new516-parameter linear classifier on the opposite dataset. Original source normalization applies to target training and validation. Test sets remain closed for this diagnostic.

The implementation is synced to Aalto; the259-test CPU suite and all four bounded CUDA/W&B checks pass. Run:

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002e
bash scripts/run-e003b-sequential.sh
```

The launcher runs four seed0 adaptations sequentially: ROAD→LOKI E002d/E003a, then LOKI→ROAD E002d/E003a. For each source checkpoint it first caches frozen128-dimensional target train/validation representations using the existing RGB/indexed-point inputs. Subsequent head-training epochs read only those compact representations. The original classifier and adapted classifier are compared on identical target-validation tracks.

Fresh outputs, local head checkpoints/predictions, curves and one W&B run per adaptation live under `outputs/experiments/E003b/`. The original model checkpoints, normalization and feature caches remain read-only. A head checkpoint references its original frozen source model. The launcher stops on failure without retry/resume; full runs remain user-launched. Bounded acceptance and exact runnable revision are recorded in the experiment owner.

## E003b frozen validation embeddings

After the two own-source E002d validation extractions and the existing opposite-source caches are in `outputs/experiments/E003b/embedding-diagnostic-20261105/input/`, fit and save the pooled PCA/UMAP coordinates and figures locally:

```bash
uv run --locked --extra cpu --extra embedding-diagnostic python scripts/analyze-e003b-embeddings.py
```

The [E003b diagnostic protocol](experiments/E003b-target-head-adaptation/README.md#frozen-validation-embedding-diagnostic-2026-11-05) records the CUDA extraction commands, sampled population and projection settings. The optional dependency extra does not change the CUDA extraction environment.

## E003c head versus temporal adaptation

Fine-tune the **original E002d ROAD network and original source head** on LOKI: head only, then temporal blocks + final LayerNorm + head. Both start at46.50% target-validation F1. Source branches/fusion and input normalization remain frozen; dropout is off. No E003b target-trained head is loaded. The [E003c protocol](experiments/E003c-temporal-adaptation/README.md) fixes the comparison.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation
bash scripts/run-e003c-sequential.sh
```

The command reuses the completed original-source fusion cache, then runs the two target fits sequentially. Fresh outputs live under `outputs/experiments/E003c/runs/source-adaptation-<timestamp>/`. All LOKI training/validation tracks are retained; held-out tests remain closed. Parent checkpoints, statistics and caches stay read-only. The script stops on failure without automatic retry or resume.

## E002f temporal architecture comparison

The [E002f protocol](experiments/E002f-temporal-architecture/README.md) compares ROAD-trained one-layer Transformer and BiLSTM fusion models, followed by source-head-only and temporal-head adaptation for each on LOKI. On Aalto, run the sequential launcher after pulling the reviewed revision:

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation
bash scripts/run-e002f-sequential.sh
```

It first checks both backbones at the inherited64×102 temporal bound, then runs two full ROAD source trainings, architecture-specific LOKI feature caches and four full target fits. For bounded GPU/W&B integration checks, use `E002F_SMOKE=1 bash scripts/run-e002f-sequential.sh`; this uses the explicit three-train/two-validation selection. Output roots are fresh and ignored under `outputs/experiments/E002f/`; failures stop without retry or resume.

## E004a head-only label budgets

The [E004a protocol](experiments/E004a-head-label-budget/README.md) fine-tunes only the original ROAD-trained E002f BiLSTM classifier on nested LOKI training-track subsets. All source statistics and representations remain frozen.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked --extra cu118 python scripts/train-e004a.py --device cuda
```

The command reuses existing E002f fusion features, caches post-BiLSTM/final-LayerNorm representations once, and runs45 reduced-budget fits (nine budgets × five draws) plus one all-data fit and a zero-fitting-label evaluation. The fixed development/calibration pool has930 tracks; assessment has931. Each attempt writes local checkpoints/predictions, label-access counts and two PNG/SVG budget figures under `outputs/experiments/E004a/runs/<timestamp>/`. W&B receives losses, metrics, summary tables and plots; checkpoints/full predictions remain local. Failures stop without retry/resume. Append `--smoke` only for the bounded200-update, two-fit offline-W&B check; full training stays user-launched.

The [E004a early-check diagnostic](experiments/E004a-head-label-budget/README.md#early-check-rerun-2026-11-13) keeps the exact same draws/settings and adds development checks before update 100. Run it with:

```bash
uv run --locked --extra cu118 python scripts/train-e004a.py --device cuda --early-checks
```

It uses fresh outputs, labels W&B runs `early-checks`, and retains approximately 1,500-update patience. The original command without the flag preserves the original schedule.

## E004b class-covered head budgets

[E004b](experiments/E004b-class-covered-head-budget/README.md) seeds each draw with four tracks supporting all four classes, then fills budgets using E004a's ordinary ordering. It keeps the early-check recipe and reuses the existing compact cache.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked --extra cu118 python scripts/train-e004b.py --device cuda
```

This runs40 reduced-budget fits plus one all-data fit and a zero anchor in fresh E004b outputs. Class-support metadata from the full training pool is privileged sampling access, separately disclosed from dense fitting/development labels. `--smoke` runs only two200-update offline-W&B checks. Full training stays user-launched.


## E005 spatial feature preparation

[E005](experiments/E005-spatial-representations/README.md) prepares DINO patch and Tiny-Utonia stage3/stage5 features for LOKI training/validation. It does not launch behavior training. Use Aalto's existing extractor environment from `/home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation`:

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
e005_python="$PWD/outputs/experiments/E002a/extractor-env/bin/python"
uv run --no-project --python "$e005_python" python scripts/cache-e005.py \
  --device cuda --scope bounded \
  --loki-root /run/media/user20/T9/pedestrian-datasets/loki_data \
  --utonia-code outputs/experiments/E002a/dependencies/utonia \
  --tiny-checkpoint outputs/experiments/E005/online-probe-20261117/utonia_tiny.pth \
  --output outputs/experiments/E005/loki-check
```

After the bounded build and its size estimate pass, the full build uses the same arguments with `--scope full --estimate outputs/experiments/E005/loki-check/manifest.json --output outputs/experiments/E005/loki-spatial`. Outputs must be fresh directories; the builder preserves at least20 GB free. Existing E002 caches remain untouched. The experiment owner records the actual preparation path and verification status.

### E005 LOKI training

From the Aalto experiment checkout, load the completed LOKI cache and fit the geometry + spatial RGB + Tiny-Utonia pilot:

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation
git pull --ff-only
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python scripts/train-e005.py --device cuda --arm g-rgb-utonia \
  --output "outputs/experiments/E005/runs/loki-g-rgb-utonia-s0-$(date +%Y%m%d-%H%M%S)"
```

The default cache is `outputs/experiments/E005/loki-cache-full-20261117`. `g-rgb-utonia` uses the calibrated profile by default on Aalto's idle RTX 4080 Laptop GPU. It keeps the 64-track optimizer batch and FP32 model precision. Use `--no-aalto-fast` to select the original execution profile. The run selects a checkpoint on LOKI validation. Use `--arm g-rgb` and a fresh output name for geometry plus spatial RGB. [Recipe and access](experiments/E005-spatial-representations/README.md#loki-training-pilot) · [Throughput measurements](experiments/E005-spatial-representations/implementation.md#training-throughput-benchmark-2026-11-19).

### E005 final BiLSTM modality ablation

Run these three blocks in order in the same Aalto shell. The first trains the six new single-source models. `g` uses track features, `g-rgb` adds spatial DINOv3, and `g-utonia` adds Tiny-Utonia. The full single-source and joint models are reused.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e007a
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
e005="$PWD/outputs/experiments/E005"
loki_cache="$e005/loki-cache-full-20261117"
road_cache=/run/media/user20/F47C60057C5FC152/projects/e005-road-cache-full-20261119-224937
stamp="$(date +%Y%m%d-%H%M%S)"
ablation="$e005/runs/modality-ablation-$stamp"
loki_e8="$e005/runs/loki-ce-e8-s0-$stamp"
py=(uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" python -u)

for source in road-waymo loki; do
  if [[ "$source" == road-waymo ]]; then
    cache="$road_cache"
    profile=--aalto-fast
  else
    cache="$loki_cache"
    profile=--no-aalto-fast
  fi
  for arm in g g-rgb g-utonia; do
    "${py[@]}" scripts/train-e005.py --source "$source" --arm "$arm" --device cuda \
      --cache "$cache" "$profile" --output "$ablation/$source-$arm-s0" || break 2
  done
done
```

Replay the full LOKI model through epoch 8 using its original execution profile.

```bash
"${py[@]}" scripts/train-e005.py --source loki --arm g-rgb-utonia --device cuda \
  --cache "$loki_cache" --no-aalto-fast --epochs 8 --output "$loki_e8"
```

Evaluate both source checkpoint rules with the same Euro-PVI head fitting and coverage protocol.

```bash
"${py[@]}" scripts/evaluate-e005-modality-ablation-euro-pvi.py \
  --training-root "$ablation" --loki-epoch8-run "$loki_e8" \
  --output "$e005/modality-ablation/euro-pvi-$stamp"
```

Read `comparison.csv` in the evaluation output directory for both selection rules and both fitting budgets. Scores and coverage in this file are fractions.

[Ablation protocol](experiments/E005-spatial-representations/README.md#final-bilstm-modality-ablation).

### E005d multimodal temporal context

On Aalto, use the E005d checkout and a fresh output directory. The script waits for an idle GPU, trains the seed-0 ROAD and LOKI framewise models in order, and runs the matched evaluation.

```bash
cd "$HOME/projects/pedestrian-behavior-labeling-e005d"
out="outputs/experiments/E005/runs/e005d-temporal-$(date +%Y%m%d-%H%M%S)"
bash scripts/queue-e005d-temporal.sh "$out"
```

[E005d protocol and active run paths](experiments/E005-spatial-representations/README.md#e005d--multimodal-temporal-context).

### E005 auxiliary branch supervision

On Aalto, after the current training sequence is complete, run the single ROAD pilot in the existing experiment checkout.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e007a
git fetch origin e007a-cross-source-contrastive && git switch --detach c61bcc4
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python -u scripts/train-e005.py --source road-waymo --arm g-rgb-utonia \
  --device cuda --aalto-fast --branch-supervision \
  --cache /run/media/user20/F47C60057C5FC152/projects/e005-road-cache-full-20261119-224937 \
  --output "outputs/experiments/E005/runs/road-waymo-branch-supervision-s0-$(date +%Y%m%d-%H%M%S)"
```

[Pilot protocol](experiments/E005-spatial-representations/README.md#auxiliary-branch-supervision-pilot).

### E005 ROAD-Waymo cache and training check

On Aalto, use the T9 for raw Waymo and the internal SSD for the feature cache:

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
extractor="$PWD/outputs/experiments/E002a/extractor-env/bin/python"
cache="/run/media/user20/F47C60057C5FC152/projects/e005-road-cache-bounded-$(date +%Y%m%d-%H%M%S)"
benchmark="outputs/experiments/E005/benchmarks/road-bounded-$(date +%Y%m%d-%H%M%S)"

uv run --no-project --python "$extractor" python scripts/cache-e005-road.py \
  --waymo-root /run/media/user20/T9/pedestrian-datasets/waymo_v2 --output "$cache" &&
uv run --no-project --python "$extractor" python scripts/benchmark-e005-training.py \
  --road --cache "$cache" --output "$benchmark"
```

This checks a six-clip cache and times matched CUDA updates. `train-e005.py --source road-waymo` requires a complete ROAD cache supplied by `--cache`. Aalto uses the measured eight-frame layout with frames ordered by token count for `g-rgb-utonia`. [Protocol and measurements](experiments/E005-spatial-representations/implementation.md#road-waymo-cache-and-training-check).

### E005 ROAD-Waymo transfer

After the LOKI training attempt completes, run this in the same Aalto checkout with the native ROAD-Waymo volume mounted:

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation
git pull --ff-only
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python scripts/evaluate-e005-transfer.py --device cuda \
  --source-run outputs/experiments/E005/runs/loki-g-rgb-utonia-s0-20261118-074440 \
  --waymo-root /run/media/user20/T9/pedestrian-datasets/waymo_v2 \
  --output "outputs/experiments/E005/transfer/loki-to-road-$(date +%Y%m%d-%H%M%S)"
```

Use the actual completed LOKI attempt path if it differs. The command uses its selected checkpoint and normalization, encodes ROAD observations online and writes ROAD validation predictions and metrics. [Transfer protocol](experiments/E005-spatial-representations/README.md#loki-to-road-waymo-validation).

### E005 direct ROAD-Waymo to LOKI evaluation

From the same Aalto checkout, use the selected ROAD checkpoint and the existing LOKI cache:

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python scripts/evaluate-e005-road-to-loki.py --device cuda \
  --source-run outputs/experiments/E005/runs/road-waymo-g-rgb-utonia-s0-20261120-030721 \
  --cache outputs/experiments/E005/loki-cache-full-20261117 \
  --reference outputs/experiments/E004a/runs/20261113-082847-737608Z \
  --output "outputs/experiments/E005/transfer/road-to-loki-direct-$(date +%Y%m%d-%H%M%S)"
```

This applies ROAD normalization and evaluates all 1,861 LOKI validation tracks with the original source head. It also reports the same development and assessment partitions as E004a. [Protocol](experiments/E005-spatial-representations/README.md#direct-road-waymo-to-loki-validation).

### E005 matched LOKI head budgets

From the same Aalto checkout, run the matched head fits after direct evaluation:

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python scripts/train-e005-road-to-loki-head.py --device cuda \
  --source-run outputs/experiments/E005/runs/road-waymo-g-rgb-utonia-s0-20261120-030721 \
  --cache outputs/experiments/E005/loki-cache-full-20261117 \
  --reference outputs/experiments/E004a/runs/20261113-082847-737608Z \
  --direct outputs/experiments/E005/transfer/road-to-loki-direct-20261120 \
  --output "outputs/experiments/E005/head-budgets/runs/road-to-loki-$(date +%Y%m%d-%H%M%S)"
```

The run uses the exact E004a LOKI track IDs for 30 fits and keeps its validation partitions. [Protocol](experiments/E005-spatial-representations/head-adaptation.md#matched-loki-head-budgets).

### E005 ROAD-Waymo head budgets

From the same Aalto checkout and mounted ROAD volume, run:

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python scripts/train-e005-road-head.py \
  --waymo-root /run/media/user20/T9/pedestrian-datasets/waymo_v2
```

The first launch extracts and checks frozen embeddings using CUDA, then fits the heads on CPU. Later launches reuse the completed cache. Results are local under `outputs/experiments/E005/head-budgets/runs/`. [Budgets and reporting](experiments/E005-spatial-representations/head-adaptation.md#road-waymo-head-budgets).

### E006a joint training

From the Aalto experiment checkout, calibrate the mixed CUDA workload, then launch one seed-0 joint run using the selected execution profile:

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation
git pull --ff-only
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
extractor="$PWD/outputs/experiments/E002a/extractor-env/bin/python"
e005="$PWD/outputs/experiments/E005"
loki="$e005/loki-cache-full-20261117"
road="/run/media/user20/F47C60057C5FC152/projects/e005-road-cache-full-20261119-224937"
stamp="$(date +%Y%m%d-%H%M%S)"
calibration="$e005/benchmarks/joint-$stamp"

uv run --no-project --python "$extractor" python scripts/benchmark-e005-training.py \
  --joint --loki-cache "$loki" --road-cache "$road" --output "$calibration" &&
uv run --no-project --python "$extractor" python scripts/train-e005.py \
  --source joint --device cuda --loki-cache "$loki" --road-cache "$road" \
  --joint-profile "$calibration/benchmark.json" --output "$e005/runs/joint-g-rgb-utonia-s0-$stamp"
```

[Joint protocol and results](experiments/E006a-joint-road-loki/README.md). The launcher retains the E005 cache and output paths.

### E006b Euro-PVI smoke

From the Aalto experiment checkout, run all three checkpoints on the fixed calibration smoke sequences:

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python scripts/smoke-e006b.py --output "outputs/experiments/E006b/smoke-$(date +%Y%m%d-%H%M%S)"
```

[Adapter protocol and smoke evidence](experiments/E006b-euro-pvi-direct-transfer/README.md#adapter-smoke).

### E006b Euro-PVI assessment

From the same Aalto checkout, run all three frozen checkpoints on the 469 assessment tracks. The audit file pins the split and release hashes.

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python -u scripts/evaluate-e006b.py \
  --audit outputs/experiments/E006b/dataset-readiness-20261123/audit.json \
  --output "outputs/experiments/E006b/runs/euro-pvi-assessment-$(date +%Y%m%d-%H%M%S)"
```

The run shares DINO and Tiny-Utonia features across checkpoints and saves predictions, metrics and plots locally. [Assessment results](experiments/E006b-euro-pvi-direct-transfer/README.md#results).

### E006c Euro-PVI head adaptation

From the Aalto experiment checkout, fit the ROAD-only and joint heads on matched Euro-PVI track draws.

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python -u scripts/run-e006c.py \
  --dataset /run/media/user20/T9/ped_intention_1000 \
  --audit outputs/experiments/E006b/dataset-readiness-20261123/audit.json \
  --e006b-run outputs/experiments/E006b/runs/euro-pvi-assessment-20261123-113400 \
  --outputs-root outputs --device cuda --fit-device cpu \
  --output "outputs/experiments/E006c/runs/euro-pvi-head-adaptation-$(date +%Y%m%d-%H%M%S)"
```

The run shares feature extraction on CUDA and fits the two models' linear heads on CPU. It saves local predictions, metrics and figures. [Protocol](experiments/E006c-euro-pvi-head-adaptation/README.md).

To add LOKI-only to the completed comparison, use the exact saved draw plan from that run.

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python -u scripts/run-e006c.py --source loki \
  --subset-plan outputs/experiments/E006c/runs/euro-pvi-head-adaptation-20261123-133549/subset-plans.json \
  --output "outputs/experiments/E006c/runs/euro-pvi-loki-head-adaptation-$(date +%Y%m%d-%H%M%S)"
```

### E006c Euro-PVI LiDAR readout adaptation

From the same Aalto checkout on the `e006c-lidar-adaptation` branch, run the LOKI checkpoint on the 20 saved E006c draws.

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python -u scripts/run-e006c-lidar-adaptation.py \
  --max-updates 300 \
  --output "outputs/experiments/E006c/runs/euro-pvi-lidar-adaptation-$(date +%Y%m%d-%H%M%S)"
```

To time one draw, add `--budget 100 --draw 0` and replace the update cap with 20. The runner extracts inputs once per attempt, then saves selected checkpoints, predictions and matched coverage/error summaries locally. [Protocol](experiments/E006c-euro-pvi-head-adaptation/README.md#lidar-spatial-readout-adaptation).

### E006d LiDAR spatial sensitivity

From the separate Aalto E006d worktree, with `outputs` pointing to the existing experiment outputs:

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python -u scripts/run-e006d-lidar-sensitivity.py \
  --loki-root /run/media/user20/T9/pedestrian-datasets/loki_data \
  --output "outputs/experiments/E006d/loki-validation-$(date +%Y%m%d-%H%M%S)"
```

Add `--panel-size 1` for the integration smoke. [Five-condition protocol](experiments/E006d-lidar-spatial-sensitivity/README.md).

### E006e Euro-PVI adaptation depth

On Aalto, reproduce the 15 LOKI fits on the five saved E006c 100-track draws. Use `--source road-waymo` in a separate attempt to reproduce the ROAD fits.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e007a
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python -u scripts/run-e006e-adaptation.py --source loki \
  --output "outputs/experiments/E006e/runs/euro-pvi-depth-loki-$(date +%Y%m%d-%H%M%S)"
```

[E006e protocol](experiments/E006e-euro-pvi-adaptation-depth/README.md).

### E007a cross-source contrastive training

On Aalto, reuse the E005 feature caches and the E006a joint profile for one seed-0 run.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e007a
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
e005="$PWD/outputs/experiments/E005"
uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python -u scripts/train-e007a.py --device cuda \
  --loki-cache "$e005/loki-cache-full-20261117" \
  --road-cache /run/media/user20/F47C60057C5FC152/projects/e005-road-cache-full-20261119-224937 \
  --joint-profile "$e005/benchmarks/joint-20261121-174411/benchmark.json" \
  --output "$PWD/outputs/experiments/E007a/runs/joint-s0-$(date +%Y%m%d-%H%M%S)"
```

[E007a protocol](experiments/E007a-cross-source-contrastive/README.md).

### E007a Euro-PVI head adaptation

On Aalto, evaluate both E007a checkpoints and fit their heads on the five saved E006c 100-track draws.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e007a
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python -u scripts/run-e007a-head.py \
  --output "outputs/experiments/E007a/runs/euro-pvi-head-$(date +%Y%m%d-%H%M%S)"
```

[Matched comparison](experiments/E007a-cross-source-contrastive/README.md#euro-pvi-head-adaptation).

### E007 domain-adversarial pilot

On Aalto, start the fixed six-epoch joint run with `λ=0.3`. CUDA must be available.
If the internal ROAD cache partition is unmounted after a reboot, run
`udisksctl mount --block-device /dev/nvme0n1p3 --options ro` in your Aalto terminal.
The launcher below uses the partition's current mount path.

```bash
(
set -e
cd "$HOME/projects/pedestrian-behavior-labeling-e007a"
nvidia-smi -L
road_cache="$(findmnt -nr -S /dev/nvme0n1p3 -o TARGET)/projects/e005-road-cache-full-20261119-224937"
test -r "$road_cache/manifest.json"
git switch --detach e007-domain-adversarial-pilot
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
e005="$PWD/outputs/experiments/E005"
uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python -u scripts/train-e007-domain-adversarial.py --device cuda \
  --loki-cache "$e005/loki-cache-full-20261117" \
  --road-cache "$road_cache" \
  --joint-profile "$e005/benchmarks/joint-20261121-174411/benchmark.json" \
  --output "$PWD/outputs/experiments/E007/runs/domain-adversarial-lambda03-e6-$(date +%Y%m%d-%H%M%S)"
)
```

Use the run's epoch-6 `last.pt` for the matched comparison. [Pilot protocol](experiments/E007-cross-dataset-representation-learning/README.md#class-conditional-domain-adversarial-pilot).

### E006a epoch-6 comparison

On Aalto, replay the first six epochs of the original E006a joint run. After verifying the replay against the saved source-validation history, the head runner evaluates epoch 6 on the original Euro-PVI splits and the five E006c 100-track draws.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e007a
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
extractor="$PWD/outputs/experiments/E002a/extractor-env/bin/python"
e005="$PWD/outputs/experiments/E005"
stamp="$(date +%Y%m%d-%H%M%S)"
control="$e005/runs/joint-plain-ce-e6-s0-$stamp"

uv run --no-project --python "$extractor" python -u scripts/train-e005.py \
  --source joint --device cuda --epochs 6 \
  --loki-cache "$e005/loki-cache-full-20261117" \
  --road-cache /run/media/user20/F47C60057C5FC152/projects/e005-road-cache-full-20261119-224937 \
  --joint-profile "$e005/benchmarks/joint-20261121-174411/benchmark.json" \
  --output "$control" && \
uv run --no-project --python "$extractor" python -u scripts/run-e007a-head.py \
  --e006a-epoch6-run "$control" \
  --output "outputs/experiments/E007a/runs/euro-pvi-plain-ce-e6-$stamp"
```

### ROAD epoch-11 comparison

Replay the original ROAD-only E005 recipe through its minimum validation CE at epoch 11. The Euro-PVI launcher checks the replay against the archived source history and evaluates the original head and the five saved E006c 100-track draws.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e007a
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
extractor="$PWD/outputs/experiments/E002a/extractor-env/bin/python"
stamp="$(date +%Y%m%d-%H%M%S)"
control="$PWD/outputs/experiments/E005/runs/road-ce-e11-s0-$stamp"

uv run --no-project --python "$extractor" python -u scripts/train-e005.py \
  --source road-waymo --arm g-rgb-utonia --device cuda --epochs 11 \
  --cache /run/media/user20/F47C60057C5FC152/projects/e005-road-cache-full-20261119-224937 \
  --output "$control" && \
uv run --no-project --python "$extractor" python -u scripts/run-e007a-head.py \
  --road-epoch11-run "$control" \
  --output "outputs/experiments/E006c/runs/euro-pvi-road-ce-e11-$stamp"
```

### E006c two-output binary head

On Aalto, extract the frozen ROAD epoch-11 features once. Then train a two-output head on ROAD and fit copies on the five saved Euro-PVI 100-track draws.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e007a
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
extractor="$PWD/outputs/experiments/E002a/extractor-env/bin/python"
source_features="outputs/experiments/E006c/binary-head-source-20261129"
target_features="outputs/experiments/E006c/runs/euro-pvi-road-ce-e11-20261127-144813/features/road-ce-epoch11"
subset_plan="outputs/experiments/E006c/runs/euro-pvi-head-adaptation-20261123-133549/subset-plans.json"

uv run --no-project --python "$extractor" python -u scripts/extract-e006c-binary-road-features.py \
  --output "$source_features"

uv run --no-project --python "$extractor" python -u scripts/run-e006c-binary-head.py \
  --source-features "$source_features" --target-features "$target_features" --subset-plan "$subset_plan" \
  --output "outputs/experiments/E006c/runs/euro-pvi-binary-head-$(date +%Y%m%d-%H%M%S)"
```

Run feature extraction only when the two source archives need to be created. [Binary head comparison](experiments/E006c-euro-pvi-head-adaptation/README.md#two-output-binary-head).

## E004c adaptation-depth label budgets

[E004c](experiments/E004c-adaptation-depth-budgets/README.md) compares source-initialized temporal+head adaptation with target-only task-model training at 25, 100 and 1,000 LOKI tracks, using the same five E004a draws. Existing head-only and unadapted-source results are reused.

```bash
cd /home/user20/projects/pedestrian-behavior-labeling-e002b-evaluation
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --no-project --python "$PWD/outputs/experiments/E002a/extractor-env/bin/python" \
  python scripts/train-e004c.py --device cuda
```

The launcher runs 30 new fits sequentially in fresh `outputs/experiments/E004c/runs/<timestamp>/` outputs. Each stops after 1,500 optimizer updates without a strict development F1 improvement, with no update ceiling. Temporal adaptation reuses the frozen source fusion cache; target-only training uses the existing RGB/point feature supply and fits geometry normalization only on its selected training tracks. Both externally pretrained encoders remain frozen. No test preparation or encoder-feature rebuild is included. Selected predictions, confidence analyses and three comparison figures stay local; W&B receives per-fit metrics and plots. Full training remains user-launched.

This reader uses the existing E002a isolated environment because the frozen feature identity was produced with its CUDA 12.6 backend; the standard cu118 environment does not reproduce that identity. No encoder inference is performed by this command.
