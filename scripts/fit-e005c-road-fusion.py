#!/usr/bin/env python3
"""Fit E005c late and gated fusion heads on cached ROAD features."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import predict, prediction_metrics
from pedestrian_behavior.experiments import e003b_run, e004a_run
from pedestrian_behavior.training import fit, reload_checkpoint, seed_run


CLASSES = 4
SETTINGS = {"seed": 0, "batch_size": 64, "epochs": 30, "patience": 5,
    "clip_norm": 1., "optimizer": {"lr": .0003, "weight_decay": .0001,
        "betas": [.9, .999], "eps": 1e-8}}
VARIANTS = ("linear-concat", "gated-probability")


def probabilities_from_logits(logits):
    """Convert saved source logits without re-running either source model."""
    values = np.asarray(logits, dtype=np.float64)
    shifted = values - values.max(axis=-1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    return probabilities.astype(np.float32)


def pack_rows(rgb_rows, lidar_rows):
    """Pair feature tracks into 264-D inputs: embeddings followed by source probabilities."""
    by_locator = {row["locator"]: row for row in lidar_rows}
    if len(by_locator) != len(lidar_rows) or set(by_locator) != {row["locator"] for row in rgb_rows}:
        raise ValueError("RGB and LiDAR caches do not contain the same unique tracks")
    packed = []
    for rgb in rgb_rows:
        lidar = by_locator[rgb["locator"]]
        for key in ("group", "archive"):
            if rgb[key] != lidar[key]:
                raise ValueError(f"RGB and LiDAR {key} differ for {rgb['locator']}")
        if (not np.array_equal(rgb["targets"], lidar["targets"])
                or not np.array_equal(rgb["gt_valid"], lidar["gt_valid"])):
            raise ValueError(f"RGB and LiDAR labels/masks differ for {rgb['locator']}")
        features = (rgb["features"], lidar["features"])
        logits = (rgb["source_logits"], lidar["source_logits"])
        if any(value.shape != (len(rgb["targets"]), 128) for value in features):
            raise ValueError(f"Expected paired 128-D features for {rgb['locator']}")
        if any(value.shape != (len(rgb["targets"]), CLASSES) for value in logits):
            raise ValueError(f"Expected paired four-class logits for {rgb['locator']}")
        if any(not np.isfinite(value).all() for value in (*features, *logits)):
            raise ValueError(f"Nonfinite RGB/LiDAR data for {rgb['locator']}")
        probs = tuple(row.get("probabilities", probabilities_from_logits(row["source_logits"]))
                      for row in (rgb, lidar))
        if any(prob.shape != logits[i].shape or not np.isfinite(prob).all()
                or (prob < 0).any() or not np.allclose(prob.sum(axis=1), 1., rtol=1e-5, atol=1e-6)
                for i, prob in enumerate(probs)):
            raise ValueError(f"Invalid source probabilities for {rgb['locator']}")
        packed.append(rgb | {"features": np.concatenate((*features, *probs), axis=1).astype(np.float32),
            "source_logits": np.stack(logits, axis=1).astype(np.float32),
            "source_probabilities": np.stack(probs, axis=1).astype(np.float32),
            "source_flags": rgb.get("source_flags", {}) | lidar.get("source_flags", {})})
    return packed


class LinearConcat(nn.Module):
    def __init__(self, rgb_head):
        super().__init__()
        self.head = nn.Linear(256, CLASSES)
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(np.concatenate((rgb_head["weight"],
                np.zeros((CLASSES, 128), dtype=np.float32)), axis=1)))
            self.head.bias.copy_(torch.from_numpy(rgb_head["bias"]))

    def forward(self, inputs, lengths):
        if inputs.ndim != 3 or inputs.shape[-1] != 264:
            raise ValueError("E005c fusion inputs must have shape (batch, time, 264)")
        logits = self.head(inputs[..., :256])
        valid = torch.arange(inputs.shape[1], device=inputs.device)[None, :] < lengths.to(inputs.device)[:, None]
        return logits.masked_fill(~valid[..., None], 0.)


class GatedProbability(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(256, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, inputs, lengths):
        if inputs.ndim != 3 or inputs.shape[-1] != 264:
            raise ValueError("E005c fusion inputs must have shape (batch, time, 264)")
        features = inputs[..., :256]
        probabilities = inputs[..., 256:].reshape(*inputs.shape[:2], 2, CLASSES)
        rgb_weight = torch.sigmoid(self.gate(features))
        mixed = rgb_weight * probabilities[..., 0, :] + (1. - rgb_weight) * probabilities[..., 1, :]
        logits = torch.log(mixed.clamp_min(torch.finfo(mixed.dtype).tiny))
        valid = torch.arange(inputs.shape[1], device=inputs.device)[None, :] < lengths.to(inputs.device)[:, None]
        return logits.masked_fill(~valid[..., None], 0.)


def build_model(variant, rgb_head=None):
    if variant == "linear-concat":
        if rgb_head is None or rgb_head["weight"].shape != (CLASSES, 128) or rgb_head["bias"].shape != (CLASSES,):
            raise ValueError("Linear concat initialization requires a four-class 128-D RGB head")
        model = LinearConcat(rgb_head)
    elif variant == "gated-probability":
        model = GatedProbability()
    else:
        raise ValueError(f"Unknown E005c ROAD fusion variant: {variant}")
    expected = 1028 if variant == "linear-concat" else 257
    if sum(parameter.numel() for parameter in model.parameters()) != expected:
        raise ValueError(f"{variant} has an unexpected trainable parameter count")
    return model


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _manifest_file(root, entry, field):
    value = entry[field]
    relative = value["path"] if isinstance(value, dict) else value
    expected = (value.get("sha256") if isinstance(value, dict) else
        entry.get(field + "_sha256"))
    if not isinstance(relative, str) or not expected:
        raise ValueError(f"Manifest is missing {field} path/checksum")
    path = root / relative
    if checksum(path) != expected:
        raise ValueError(f"E005c {field} checksum mismatch: {path}")
    return path


def _load_head(root, entry):
    path = _manifest_file(root, entry, "head")
    with np.load(path, allow_pickle=False) as archive:
        head = {key: archive[key].copy() for key in ("weight", "bias")}
        metadata = json.loads(str(archive["metadata"])) if "metadata" in archive else {}
    if (head["weight"].shape != (CLASSES, 128) or head["bias"].shape != (CLASSES,)
            or not np.isfinite(head["weight"]).all() or not np.isfinite(head["bias"]).all()
            or metadata.get("checkpoint_sha256", entry["checkpoint_sha256"]) != entry["checkpoint_sha256"]
            or metadata.get("epoch", entry["epoch"]) != entry["epoch"]):
        raise ValueError("E005c source-head lineage or shape mismatch")
    return head


def _load_split(root, arm, entry, split, head):
    split_entry = entry["splits"][split]
    features_path = _manifest_file(root, split_entry, "features")
    probabilities_path = _manifest_file(root, split_entry, "probabilities")
    rows = e003b_run._load_cache(features_path, split_entry["cache_identity"])
    probabilities = np.load(probabilities_path, allow_pickle=False)
    with np.load(features_path, allow_pickle=False) as archive:
        offsets = archive["offsets"].copy()
    if (probabilities.dtype != np.float32 or probabilities.shape != (int(offsets[-1]), CLASSES)
            or len(offsets) != len(rows) + 1 or not np.isfinite(probabilities).all()):
        raise ValueError(f"E005c {arm} {split} probabilities do not align with the cached feature rows")
    for i, row in enumerate(rows):
        row["probabilities"] = probabilities[offsets[i]:offsets[i+1]].copy()
        reconstructed_logits = row["features"] @ head["weight"].T + head["bias"]
        if not np.allclose(reconstructed_logits, row["source_logits"], rtol=2e-5, atol=2e-5):
            raise ValueError(f"{arm} saved source logits do not match cached features/head")
        if not np.allclose(probabilities[offsets[i]:offsets[i+1]],
                probabilities_from_logits(row["source_logits"]), rtol=2e-5, atol=2e-6):
            raise ValueError(f"{arm} saved probabilities do not match saved source logits")
    return rows


def _load_data(features_dir):
    root = Path(features_dir).resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    arms = manifest.get("arms", {})
    if manifest.get("status") != "complete" or set(arms) != {"g-rgb", "g-utonia"}:
        raise ValueError("E005c ROAD feature manifest is incomplete or has unexpected arms")
    heads, splits = {}, {split: {} for split in ("training", "validation")}
    for arm, entry in arms.items():
        if (not isinstance(entry.get("checkpoint_sha256"), str) or len(entry["checkpoint_sha256"]) != 64
                or type(entry.get("epoch")) is not int):
            raise ValueError(f"Invalid E005c {arm} checkpoint identity")
        heads[arm] = _load_head(root, entry)
        for split in splits:
            splits[split][arm] = _load_split(root, arm, entry, split, heads[arm])
    packed = {split: pack_rows(splits[split]["g-rgb"], splits[split]["g-utonia"])
        for split in splits}
    return root, manifest, checksum(manifest_path), heads, packed


def _step_zero_check(model, variant, rows, device):
    predictions = predict(model, e003b_run._batches(e003b_run.CachedTracks(rows), seed=0), device)
    expected = {row["locator"]: row for row in rows}
    max_abs = 0.
    probability_error = 0.
    matches = total = 0
    for prediction in predictions:
        row = expected[prediction["locator"]]
        if variant == "linear-concat":
            reference = row["source_logits"][:, 0]
            if reference.shape != prediction["logits"].shape:
                raise ValueError("E005c zero-update RGB logits changed shape")
            max_abs = max(max_abs, float(np.max(np.abs(prediction["logits"] - reference))))
            matches += int(np.count_nonzero(prediction["logits"].argmax(1) == reference.argmax(1)))
            total += len(reference)
        else:
            reference = row["source_probabilities"].mean(axis=1)
            actual = np.exp(prediction["logits"].astype(np.float64))
            probability_error = max(probability_error, float(np.max(np.abs(actual - reference))))
            matches += int(np.count_nonzero(prediction["logits"].argmax(1) == reference.argmax(1)))
            total += len(reference)
    if len(predictions) != len(rows) or matches != total:
        raise ValueError(f"E005c {variant} update-zero class/prediction check failed")
    tolerance = 2e-5 if variant == "linear-concat" else 2e-6
    error = max_abs if variant == "linear-concat" else probability_error
    if error > tolerance:
        raise ValueError(f"E005c {variant} update-zero mismatch: {error} > {tolerance}")
    return {"tracks": len(predictions), "context_timesteps": total, "class_matches": matches,
        "class_total": total, "max_absolute_logit_difference": max_abs,
        "max_absolute_probability_difference": probability_error, "tolerance": tolerance}


def _fit_variant(variant, output, train_rows, validation_rows, rgb_head, manifest, manifest_sha):
    device = torch.device("cpu")
    seed_info = seed_run(SETTINGS["seed"])
    model = build_model(variant, rgb_head).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    output.mkdir()
    train_batches = e003b_run._batches(e003b_run.CachedTracks(train_rows), training=True, seed=SETTINGS["seed"])
    validation_batches = e003b_run._batches(e003b_run.CachedTracks(validation_rows), seed=SETTINGS["seed"])
    source_hashes = {arm: manifest["arms"][arm]["checkpoint_sha256"] for arm in ("g-rgb", "g-utonia")}
    config = {"experiment": "E005c-road-trained-late-fusion", "source": "road-waymo",
        "variants": list(VARIANTS), "variant": variant, "input_order": ["g-rgb 128-D", "g-utonia 128-D",
            "g-rgb probabilities 4-D", "g-utonia probabilities 4-D"],
        "trainable_parameters": parameter_count, "source_checkpoint_sha256": source_hashes,
        "source_epochs": {arm: manifest["arms"][arm]["epoch"] for arm in source_hashes},
        "training_seed": SETTINGS["seed"], "batch_size": SETTINGS["batch_size"],
        "max_epochs": SETTINGS["epochs"], "patience_epochs": SETTINGS["patience"],
        "optimizer": SETTINGS["optimizer"], "clip_norm": SETTINGS["clip_norm"],
        "selection": "full ROAD validation track-weighted four-class macro-F1; CE breaks ties; epoch 0 eligible",
        "device": "cpu", "held_out_tests": False}
    _write(output / "config.json", config)
    _write(output / "provenance.json", {"feature_manifest": str(manifest["_path"]),
        "feature_manifest_sha256": manifest_sha, "feature_cache_sha256": {
            arm: {split: manifest["arms"][arm]["splits"][split]["features_sha256"]
                for split in ("training", "validation")} for arm in source_hashes},
        "probabilities_sha256": {arm: {split: manifest["arms"][arm]["splits"][split]["probabilities_sha256"]
            for split in ("training", "validation")} for arm in source_hashes},
        "training_code_sha256": checksum(__file__), "determinism": seed_info, "held_out_tests": False})
    _write(output / "step-zero-check.json", _step_zero_check(model, variant, validation_rows, device))

    def validate(current):
        return prediction_metrics(predict(current, validation_batches, device), CLASSES)

    def on_check(_row, history):
        _write(output / "history.json", history)

    result = fit(model, train_batches, validate,
        torch.optim.AdamW(model.parameters(), **SETTINGS["optimizer"]), device, output,
        {"config": config, "feature_manifest_sha256": manifest_sha}, on_check,
        epochs=SETTINGS["epochs"], patience=SETTINGS["patience"], clip_norm=SETTINGS["clip_norm"],
        initial_candidate=True)
    selected = reload_checkpoint(output / "best.pt", model, device)
    validation_predictions = predict(model, validation_batches, device)
    metrics = prediction_metrics(validation_predictions, CLASSES)
    e004a_run._save_predictions(output / "validation-predictions.npz", validation_predictions)
    selection = {"selected_epoch": int(selected["epoch"]), "selection": selected["selection"],
        "validation": metrics, "actual_optimizer_updates": sum(row["optimizer_steps"] for row in result["history"]),
        "stopping_reason": result["stopping_reason"], "trainable_parameters": parameter_count,
        "held_out_tests": False}
    _write(output / "selection.json", selection)
    _write(output / "status.json", {"status": "complete", "variant": variant,
        "selected_epoch": selection["selected_epoch"], "held_out_tests": False})
    return selection


def run(features_dir, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh E005c ROAD fusion output directory: {output}")
    root, manifest, manifest_sha, heads, rows = _load_data(features_dir)
    manifest = manifest | {"_path": str(root / "manifest.json")}
    torch.set_num_threads(2)
    output.mkdir(parents=True)
    _write(output / "status.json", {"status": "incomplete", "held_out_tests": False})
    results = {}
    try:
        for variant in VARIANTS:
            result = _fit_variant(variant, output / variant, rows["training"], rows["validation"],
                heads["g-rgb"], manifest, manifest_sha)
            results[variant] = {"output": str((output / variant).resolve()), **result}
            print(f"E005c ROAD {variant}: selected epoch {result['selected_epoch']}", flush=True)
        _write(output / "summary.json", {"experiment": "E005c-road-trained-late-fusion",
            "training_tracks": len(rows["training"]), "validation_tracks": len(rows["validation"]),
            "fits": results, "held_out_tests": False})
        _write(output / "status.json", {"status": "complete", "held_out_tests": False})
    except BaseException as error:
        _write(output / "status.json", {"status": "failed", "failure": {
            "type": type(error).__name__, "message": str(error)}, "held_out_tests": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.features_dir, args.output)


if __name__ == "__main__":
    main()
