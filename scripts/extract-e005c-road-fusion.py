#!/usr/bin/env python3
"""Extract frozen ROAD E005 RGB and Utonia features for E005c late fusion."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import prediction_metrics
from pedestrian_behavior.experiments import e003b_run, e005_run, e005_transfer
from pedestrian_behavior.training import seed_run


ARMS = {"g-rgb": 10, "g-utonia": 19}
SPLITS = {"training": (4380, 332940, 167280), "validation": (1110, 87824, 45388)}
EXPERIMENT = "E005c-road-trained-late-fusion"
REPRESENTATION = "post-temporal-final-layernorm-128d"
DEFAULT_TRAINING_ROOT = Path("outputs/experiments/E005/runs/modality-ablation-20261130-170414")


def _load_script(name, filename):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


e005 = _load_script("e005_modality_ablation_helpers", "evaluate-e005-modality-ablation-euro-pvi.py")


def _write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _cache_encoders(config):
    provenance = config.get("cache", {}).get("provenance", {})
    encoders = {"dino": provenance.get("DINO", {}).get("checkpoint_sha256"),
                "tiny_utonia": provenance.get("Tiny-Utonia", {}).get("checkpoint_sha256")}
    if not all(isinstance(value, str) and value for value in encoders.values()):
        raise ValueError("ROAD E005 run lacks pinned spatial-encoder cache provenance")
    return encoders


def _head(checkpoint):
    state = checkpoint["model_state"]
    weight, bias = state["head.weight"].detach().cpu().numpy(), state["head.bias"].detach().cpu().numpy()
    if weight.shape != (4, 128) or bias.shape != (4,) or not np.isfinite(weight).all() or not np.isfinite(bias).all():
        raise ValueError("Expected a finite four-class 128-D source head")
    return {"weight": weight.astype(np.float32, copy=True), "bias": bias.astype(np.float32, copy=True)}


def _probabilities(rows, head):
    chunks = []
    for row in rows:
        features, logits = row["features"], row["source_logits"]
        if (features.ndim != 2 or features.shape[1] != 128 or logits.shape != (len(features), 4)
                or not np.isfinite(features).all() or not np.isfinite(logits).all()):
            raise ValueError("Invalid unpadded ROAD E005 feature/logit row")
        reconstructed = features @ head["weight"].T + head["bias"]
        if not np.allclose(reconstructed, logits, rtol=2e-5, atol=2e-5):
            raise ValueError("Saved source logits differ from the final-LayerNorm features and source head")
        shifted = logits - logits.max(axis=1, keepdims=True)
        values = np.exp(shifted)
        chunks.append((values / values.sum(axis=1, keepdims=True)).astype(np.float32))
    result = np.concatenate(chunks)
    if result.ndim != 2 or result.shape[1] != 4 or not np.isfinite(result).all():
        raise ValueError("Invalid flattened four-class probability array")
    return result


def extract(args):
    if not torch.cuda.is_available():
        raise RuntimeError("E005c ROAD extraction requires CUDA")
    outputs_root, training_root, output = (args.outputs_root.resolve(), args.training_root.resolve(), args.output.resolve())
    initial_config = json.loads((training_root / "road-waymo-g-rgb-s0" / "config.json").read_text())
    encoders = _cache_encoders(initial_config)
    records = {}
    for arm, epoch in ARMS.items():
        run = training_root / f"road-waymo-{arm}-s0"
        record = e005._validate_checkpoint(run / "best.pt", run, "road-waymo", arm, "best-f1", encoders)
        if record["checkpoint"]["epoch"] != epoch:
            raise ValueError(f"Unexpected ROAD {arm} best-F1 epoch: {record['checkpoint']['epoch']}")
        config = record["config"]
        if (config.get("execution_profile") != "aalto-fast"
                or config.get("profile") != e005_run.AALTO_ROAD_FAST_PROFILE):
            raise ValueError(f"Expected the pinned Aalto ROAD profile for {arm}")
        records[arm] = record

    cache_configs = [records[arm]["config"].get("cache", {}) for arm in ARMS]
    if (cache_configs[0].get("manifest_sha256") != cache_configs[1].get("manifest_sha256")
            or cache_configs[0].get("provenance") != cache_configs[1].get("provenance")):
        raise ValueError("The ROAD RGB and Utonia runs used different prepared sensor caches")
    recorded_cache = Path(cache_configs[0]["path"])
    cache_path = args.cache.resolve() if args.cache else recorded_cache

    output.mkdir(parents=True, exist_ok=False)
    _write(output / "status.json", {"status": "incomplete", "experiment": EXPERIMENT,
        "held_out_tests": False})
    torch.set_num_threads(2)
    seed_run(0)
    try:
        manifest_arms = {}
        for arm, record in records.items():
            checkpoint = record["checkpoint"]
            prepared = e005_run.assembly(SimpleNamespace(outputs_root=outputs_root, source="road-waymo",
                arm=arm, cache=cache_path, aalto_fast=True, device="cuda"))
            try:
                if (prepared["normalization"] != checkpoint["normalization"]
                        or prepared["config"]["cache"]["manifest_sha256"] != cache_configs[0]["manifest_sha256"]
                        or prepared["config"]["profile"] != record["config"]["profile"]):
                    raise ValueError(f"{arm} extraction cache, source normalization or model profile changed")
                model = prepared["build_model"]().to("cuda").eval()
                model.load_state_dict(checkpoint["model_state"], strict=True)
                model.requires_grad_(False)
                head = _head(checkpoint)
                head_path = output / f"{arm}-head.npz"
                np.savez_compressed(head_path, weight=head["weight"], bias=head["bias"], metadata=np.asarray(
                    json.dumps({"checkpoint_sha256": record["sha256"], "epoch": checkpoint["epoch"],
                                "selection": "best-f1"})))
                split_entries = {}
                for split in ("validation", "training"):
                    expected_tracks, expected_slots, expected_gt = SPLITS[split]
                    dataset = prepared["dataset"]("road-waymo", split)
                    if len(dataset) != expected_tracks:
                        raise ValueError(f"Expected {expected_tracks} ROAD {split} tracks; found {len(dataset)}")
                    rows = e005_transfer._extract_embedding_records(
                        model, prepared["batches"](dataset, seed=0), "cuda", mode=None)
                    population = (len(rows), len({row["locator"] for row in rows}),
                                  sum(len(row["features"]) for row in rows),
                                  sum(int(row["gt_valid"].sum()) for row in rows))
                    if population != (expected_tracks, expected_tracks, expected_slots, expected_gt):
                        raise ValueError(f"Unexpected ROAD {split} track/slot/mask population: {population}")
                    if split == "validation":
                        metrics = prediction_metrics([row | {"logits": row["source_logits"]} for row in rows], 4)
                        expected = record["source_validation"]
                        if not np.allclose([metrics["track_ce"], metrics["track_weighted"]["macro_f1"]],
                                [expected["track_ce"], expected["macro_f1"]], rtol=1e-7, atol=1e-7):
                            raise ValueError(f"{arm} ROAD source-validation predictions did not replay")

                    identity = {"experiment": EXPERIMENT, "source": "road-waymo", "arm": arm,
                        "split": split, "checkpoint_sha256": record["sha256"], "selected_epoch": checkpoint["epoch"],
                        "selection": "best-f1", "representation": REPRESENTATION,
                        "normalization": checkpoint["normalization"],
                        "prepared_cache_manifest_sha256": cache_configs[0]["manifest_sha256"],
                        "tracks": expected_tracks, "context_slots": expected_slots, "gt_timesteps": expected_gt,
                        "dtype": "float32", "held_out_tests": False}
                    feature_path = output / f"{arm}-{split}.npz"
                    probability_path = output / f"{arm}-{split}-probabilities.npy"
                    e003b_run._save_cache(feature_path, rows, identity)
                    np.save(probability_path, _probabilities(rows, head), allow_pickle=False)
                    split_entries[split] = {"features": feature_path.name,
                        "features_sha256": checksum(feature_path), "cache_identity": identity,
                        "probabilities": probability_path.name,
                        "probabilities_sha256": checksum(probability_path)}
                    print(f"Saved {arm} {split}: {expected_tracks} tracks, {expected_slots} timesteps", flush=True)
                    del rows

                manifest_arms[arm] = {"checkpoint": record["path"], "checkpoint_sha256": record["sha256"],
                    "epoch": checkpoint["epoch"], "head": head_path.name,
                    "head_sha256": checksum(head_path), "splits": split_entries}
            finally:
                prepared["close"]()
        manifest = {"status": "complete", "experiment": EXPERIMENT,
            "kind": "shared frozen-encoder ROAD extraction", "source": "road-waymo",
            "arms": manifest_arms, "held_out_tests": False}
        _write(output / "manifest.json", manifest)
        _write(output / "status.json", {"status": "complete", "experiment": EXPERIMENT,
            "tracks": {split: values[0] for split, values in SPLITS.items()}, "held_out_tests": False})
        return manifest
    except BaseException as error:
        _write(output / "status.json", {"status": "failed", "experiment": EXPERIMENT,
            "failure": {"type": type(error).__name__, "message": str(error)}, "held_out_tests": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--cache", type=Path, help="Prepared ROAD sensor cache (defaults to the path recorded by both runs)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extract(args)


if __name__ == "__main__":
    main()
