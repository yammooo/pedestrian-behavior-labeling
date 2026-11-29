#!/usr/bin/env python3
"""Train and replay a two-class Crossing head on frozen E006c embeddings."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import nn

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import predict, prediction_metrics, save_predictions
from pedestrian_behavior.experiments import e003b_run, e004a_analysis, e004a_run, e006c_head
from pedestrian_behavior.training import fit, reload_checkpoint, seed_run


SOURCE_FEATURES = Path("outputs/experiments/E006c/binary-head-source-20261129")
TARGET_FEATURES = Path(
    "outputs/experiments/E006c/runs/euro-pvi-road-ce-e11-20261127-144813/features/road-ce-epoch11")
SUBSET_PLAN = e006c_head.DEFAULT_SUBSET_PLAN
SOURCE_SHA256 = "ea6ca8f191063a6674ba03d526a6543e4aaeebf0620fa0ea89d593b7e5b42531"
PLAN_SHA256 = "556d549ea3fa45692974078e8a14ab8b922d553f45339d30bd31105aaa0f2de1"
AUDIT_SHA256 = "6661e8c148b1db2a4ddbdbeff3929fac2693dcd2f318e8148e99f04dc9b7a85c"
CLASSES = ("NOT_CROSSING", "CROSSING")
ERROR_TARGET = .05
SOURCE_EXPECTED_TRACKS = {"training": 4380, "validation": 1110}
TARGET_EXPECTED = {
    "training": {"tracks": 337, "groups": 79, "gt_timesteps": 5306,
                  "class_gt_counts": [2716, 696, 264, 1630], "nominal_gt_duration_seconds": 1061.2},
    "development": {"tracks": 194, "groups": 40, "gt_timesteps": 3110,
                    "class_gt_counts": [1805, 267, 169, 869], "nominal_gt_duration_seconds": 622.0},
    "assessment": {"tracks": 469, "groups": 120, "gt_timesteps": 7190,
                   "class_gt_counts": [3864, 1114, 388, 1824], "nominal_gt_duration_seconds": 1438.0},
}
SOURCE_SETTINGS = {"seed": 0, "batch_size": 64, "epochs": 30, "patience": 5, "clip_norm": 1.,
                   "optimizer": {"lr": 3e-4, "weight_decay": 1e-4,
                                 "betas": (.9, .999), "eps": 1e-8}}


class BinaryHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(128, 2)

    def forward(self, inputs, lengths):
        logits = self.linear(inputs)
        valid = torch.arange(inputs.shape[1], device=inputs.device)[None, :] < lengths.to(inputs.device)[:, None]
        return logits.masked_fill(~valid[..., None], 0.)


def _binary_rows(rows):
    return [row | {"targets": (row["targets"] == 3).astype(np.int64)} for row in rows]


def _load_cache(path, identity):
    rows = e003b_run._load_cache(path, identity)
    if not rows or len({row["locator"] for row in rows}) != len(rows):
        raise ValueError(f"Empty or duplicate feature tracks in {path}")
    for row in rows:
        n = len(row["targets"])
        if (row["features"].shape != (n, 128) or row["gt_valid"].shape != (n,)
                or not np.isfinite(row["features"]).all() or not row["gt_valid"].any()
                or ((row["targets"][row["gt_valid"]] < 0)
                    | (row["targets"][row["gt_valid"]] > 3)).any()):
            raise ValueError(f"Invalid frozen feature/label row in {path}")
    return rows


def _load_source_features(root):
    splits = {}
    files = {}
    for split in ("training", "validation"):
        path = root / f"{split}.npz"
        identity = {"experiment": "E006c-binary-head", "checkpoint_sha256": SOURCE_SHA256,
                    "split": split}
        splits[split] = _load_cache(path, identity)
        files[split] = {"path": str(path.resolve()), "sha256": checksum(path), "tracks": len(splits[split])}
        if len(splits[split]) != SOURCE_EXPECTED_TRACKS[split]:
            raise ValueError(f"Unexpected ROAD {split} population: {len(splits[split])}")
    if ({row["locator"] for row in splits["training"]}
            & {row["locator"] for row in splits["validation"]}):
        raise ValueError("ROAD training and validation tracks overlap")
    return {key: _binary_rows(value) for key, value in splits.items()}, files


def _load_target_features(root):
    splits, files = {}, {}
    for split in ("training", "development", "assessment"):
        path = root / f"{split}.npz"
        with np.load(path, allow_pickle=False) as archive:
            identity = json.loads(str(archive["metadata"]))
        expected = {"experiment": "E007a", "checkpoint": "road-ce-epoch11", "split": split,
            "checkpoint_sha256": SOURCE_SHA256, "audit_sha256": AUDIT_SHA256,
            "subset_plan_sha256": PLAN_SHA256,
            "representation": "post-temporal-final-layernorm-128d",
            "normalization": "checkpoint source statistics", "dtype": "float32"}
        if identity != expected:
            raise ValueError(f"Euro-PVI feature-cache identity mismatch: {path}")
        rows = _load_cache(path, identity)
        actual = e004a_run._population_summary(rows)
        if actual != TARGET_EXPECTED[split]:
            raise ValueError(f"Unexpected Euro-PVI {split} population: {actual}")
        splits[split] = rows
        files[split] = {"path": str(path.resolve()), "sha256": checksum(path), "tracks": len(rows)}
    return splits, files


def _verify_plan(path, training_rows, splits):
    if checksum(path) != PLAN_SHA256:
        raise ValueError("E006c must use the pinned saved 100-track draw plan")
    raw = json.loads(path.read_text())
    group_keys = {"training": "fit_groups", "development": "development_groups",
                  "assessment": "assessment_groups"}
    for split, key in group_keys.items():
        saved = {tuple(group) for group in raw[key]}
        observed = {tuple(json.loads(row["group"])) for row in splits[split]}
        if saved != observed or len(saved) != len(raw[key]):
            raise ValueError(f"Euro-PVI {split} groups differ from the pinned E006c split")
    plan = e006c_head._load_saved_subset_plan(path, training_rows,
        [tuple(group) for group in raw["fit_groups"]],
        [tuple(group) for group in raw["development_groups"]],
        [tuple(group) for group in raw["assessment_groups"]])
    by_key = {(int(row["budget"]), int(row["draw"])): row for row in plan["runs"]}
    return plan, by_key


def _predict(model, rows, device):
    return predict(model, e003b_run._batches(e003b_run.CachedTracks(rows), seed=0), device)


def _save_predictions(path, rows):
    for row in rows:
        row.setdefault("conditions", {})
        row.setdefault("source_flags", {})
    save_predictions(path, rows)


def _binary_population(rows):
    values = {key: [] for key in ("scores", "predicted", "targets", "weights", "track", "group_ids")}
    groups = {}
    for index, row in enumerate(rows):
        logits = np.asarray(row["logits"], dtype=np.float64)
        targets = np.asarray(row["targets"])
        gt = np.asarray(row["gt_valid"], dtype=bool)
        if (logits.shape != (len(targets), 2) or gt.shape != targets.shape or not gt.any()
                or not np.isfinite(logits).all()):
            raise ValueError("Invalid binary predictions")
        selected = logits[gt]
        shifted = selected - selected.max(axis=1, keepdims=True)
        probs = np.exp(shifted)
        probs /= probs.sum(axis=1, keepdims=True)
        labels = targets[gt].astype(np.int64)
        count = len(labels)
        values["scores"].append(probs.max(axis=1))
        values["predicted"].append(selected.argmax(axis=1))
        values["targets"].append(labels)
        values["weights"].append(np.full(count, 1. / count))
        values["track"].append(np.full(count, index, dtype=np.int64))
        group_id = groups.setdefault(row["group"], len(groups))
        values["group_ids"].append(np.full(count, group_id, dtype=np.int64))
    population = {key: np.concatenate(value) for key, value in values.items()}
    population.update(track_count=len(rows), group_count=len(groups), frame_count=len(population["scores"]))
    return population


def _accepted_metrics(population, accepted):
    accepted = np.asarray(accepted, dtype=bool)
    if accepted.shape != population["targets"].shape:
        raise ValueError("Binary acceptance mask has the wrong shape")
    y, pred, weights = population["targets"], population["predicted"], population["weights"]
    wrong = y != pred
    total = float(weights.sum())
    accepted_mass = float(weights[accepted].sum())
    classes = {}
    error_by_prediction, error_by_truth = {}, {}
    for class_id, name in enumerate(CLASSES):
        truth = y == class_id
        prediction = pred == class_id
        correct = truth & prediction & accepted
        truth_mass = float(weights[truth].sum())
        accepted_truth_mass = float(weights[accepted & truth].sum())
        predicted_mass = float(weights[accepted & prediction].sum())
        correct_mass = float(weights[correct].sum())
        classes[name.lower()] = {"ground_truth_mass": truth_mass,
            "accepted_ground_truth_mass": accepted_truth_mass,
            "ground_truth_retention": accepted_truth_mass / truth_mass if truth_mass else None,
            "correctly_accepted_mass": correct_mass,
            "ground_truth_correctly_accepted_fraction": correct_mass / truth_mass if truth_mass else None,
            "accepted_precision": correct_mass / predicted_mass if predicted_mass else None}
        error_by_prediction[name.lower()] = 1. - correct_mass / predicted_mass if predicted_mass else None
        truth_errors = float(weights[accepted & truth & wrong].sum())
        error_by_truth[name.lower()] = truth_errors / accepted_truth_mass if accepted_truth_mass else None
    error_mass = float(weights[accepted & wrong].sum())
    return {"coverage": accepted_mass / total if total else None,
        "error": error_mass / accepted_mass if accepted_mass else None,
        "accepted_mass": accepted_mass, "error_mass": error_mass,
        "accepted_label_error_by_predicted_class": error_by_prediction,
        "accepted_label_error_by_ground_truth_class": error_by_truth,
        "classes": classes}


def _selective_metrics(development, assessment):
    dev_curve = e004a_analysis._curve(development)
    assessment_curve = e004a_analysis._curve(assessment)
    threshold, reject_all = e004a_analysis._choose_threshold(dev_curve, ERROR_TARGET)
    dev_accepted = np.zeros_like(development["scores"], dtype=bool) if reject_all else development["scores"] >= threshold
    assessment_accepted = np.zeros_like(assessment["scores"], dtype=bool) if reject_all else assessment["scores"] >= threshold
    fixed_index = min(int(np.searchsorted(assessment_curve["coverage"], .60)), len(assessment_curve["coverage"]) - 1)
    retrospective, reject_all_assessment = e004a_analysis._choose_threshold(assessment_curve, ERROR_TARGET)
    retrospective_accepted = (np.zeros_like(assessment["scores"], dtype=bool) if reject_all_assessment
                              else assessment["scores"] >= retrospective)
    return {"development_threshold": threshold, "development_reject_all": reject_all,
        "development_at_cutoff": _accepted_metrics(development, dev_accepted),
        "assessment_at_development_cutoff": _accepted_metrics(assessment, assessment_accepted),
        "assessment_error_at_60pct_coverage": {"coverage": float(assessment_curve["coverage"][fixed_index]),
            "error": float(assessment_curve["error"][fixed_index])},
        "retrospective_assessment_coverage_at_5pct_error": {
            "threshold": retrospective, "reject_all": reject_all_assessment,
            **_accepted_metrics(assessment, retrospective_accepted)}}


def _evaluate(model, development_rows, assessment_rows, device):
    development_predictions = _predict(model, development_rows, device)
    assessment_predictions = _predict(model, assessment_rows, device)
    dev_metrics = prediction_metrics(development_predictions, 2)
    assessment_metrics = prediction_metrics(assessment_predictions, 2)
    selective = _selective_metrics(_binary_population(development_predictions),
                                   _binary_population(assessment_predictions))
    crossing = {"precision": assessment_metrics["track_weighted"]["precision"][1],
        "recall": assessment_metrics["track_weighted"]["recall"][1],
        "f1": assessment_metrics["track_weighted"]["f1"][1]}
    return {"predictions": {"development": development_predictions, "assessment": assessment_predictions},
        "metrics": {"assessment_binary_macro_f1": assessment_metrics["track_weighted"]["macro_f1"],
            "assessment_crossing": crossing, "assessment_track_ce": assessment_metrics["track_ce"],
            **selective}, "development_metrics": dev_metrics}


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _fit_source(source_rows, output, device):
    fit_dir = output / "source"
    fit_dir.mkdir()
    seed_info = seed_run(0)
    model = BinaryHead().to(device)
    train_batches = e003b_run._batches(e003b_run.CachedTracks(source_rows["training"]), training=True, seed=0)
    validation_rows = source_rows["validation"]

    def validate(current):
        return prediction_metrics(_predict(current, validation_rows, device), 2)

    optimizer = torch.optim.AdamW(model.parameters(), **SOURCE_SETTINGS["optimizer"])
    result = fit(model, train_batches, validate, optimizer, device, fit_dir,
        {"experiment": "E006c-binary-head", "source_checkpoint_sha256": SOURCE_SHA256,
         "settings": SOURCE_SETTINGS}, lambda _row, _history: None,
        epochs=SOURCE_SETTINGS["epochs"], patience=SOURCE_SETTINGS["patience"],
        clip_norm=1., initial_candidate=True)
    checkpoint = reload_checkpoint(fit_dir / "best.pt", model, device)
    validation_predictions = _predict(model, validation_rows, device)
    _save_predictions(fit_dir / "validation-predictions.npz", validation_predictions)
    _write_json(fit_dir / "history.json", result["history"])
    _write_json(fit_dir / "metrics.json", {"selection": result["selection"],
        "stopping_reason": result["stopping_reason"], "validation": prediction_metrics(validation_predictions, 2),
        "settings": SOURCE_SETTINGS, "determinism": seed_info})
    return model, checkpoint


def _fit_target(model_state, source_head_sha256, target_splits, plan_rows, output, device):
    training_rows = target_splits["training"]
    by_locator = {row["locator"]: row for row in training_rows}
    results = []
    for draw in range(5):
        plan_row = plan_rows[(100, draw)]
        selected = plan_row["selected_tracks"]
        if len(selected) != 100 or len({row["locator"] for row in selected}) != 100:
            raise ValueError(f"E006c 100-track selection is malformed for draw {draw}")
        for entry in selected:
            if entry != e004a_run._track_label_record(by_locator[entry["locator"]]):
                raise ValueError(f"E006c selected-track labels differ in draw {draw}: {entry['locator']}")
        fit_rows = _binary_rows(sorted((by_locator[row["locator"]] for row in selected),
                                       key=lambda row: row["locator"]))
        fit_dir = output / f"budget-0100-draw-{draw:02d}"
        fit_dir.mkdir()
        seed_info = seed_run(0)
        model = BinaryHead().to(device)
        model.load_state_dict(model_state, strict=True)
        train_batches = e003b_run._batches(e003b_run.CachedTracks(fit_rows), training=True, seed=0)
        development_rows = _binary_rows(target_splits["development"])
        assessment_rows = _binary_rows(target_splits["assessment"])

        def validate(current):
            return prediction_metrics(_predict(current, development_rows, device), 2)

        optimizer = torch.optim.AdamW(model.parameters(), **e004a_run.SETTINGS["optimizer"])
        checks = e004a_run._check_schedule(True, e004a_run.SETTINGS["max_updates"])
        result = fit(model, train_batches, validate, optimizer, device, fit_dir,
            {"experiment": "E006c-binary-head", "budget": 100, "draw": draw,
             "source_checkpoint_sha256": SOURCE_SHA256, "training_seed": 0,
             "source_binary_head_checkpoint_sha256": source_head_sha256,
             "settings": {"optimizer": e004a_run.SETTINGS["optimizer"],
                 "max_updates": e004a_run.SETTINGS["max_updates"],
                 "check_updates": [0, *checks],
                 "patience_updates": e004a_run.EARLY_PATIENCE_UPDATES,
                 "clip_norm": e004a_run.SETTINGS["clip_norm"]}},
            lambda _row, _history: None, epochs=len(checks), patience=1,
            clip_norm=e004a_run.SETTINGS["clip_norm"], initial_candidate=True,
            epoch_operation=e004a_run._fixed_update_epoch(e004a_run.SETTINGS["updates_per_check"]),
            check_updates=checks, patience_updates=e004a_run.EARLY_PATIENCE_UPDATES)
        selected_checkpoint = reload_checkpoint(fit_dir / "best.pt", model, device)
        evaluation = _evaluate(model, development_rows, assessment_rows, device)
        for split in ("development", "assessment"):
            _save_predictions(fit_dir / f"{split}-predictions.npz", evaluation["predictions"][split])
        _write_json(fit_dir / "history.json", result["history"])
        row = {"budget": 100, "draw": draw, "fit_tracks": len(fit_rows),
            "selected_update": selected_checkpoint["selection"]["optimizer_step"],
            "actual_optimizer_updates": sum(item["optimizer_steps"] for item in result["history"]),
            "stopping_reason": result["stopping_reason"], "selection": result["selection"],
            "development_metrics": evaluation["development_metrics"],
            "assessment": evaluation["metrics"], "fit_dir": str(fit_dir.resolve()),
            "determinism": seed_info}
        _write_json(fit_dir / "metrics.json", row)
        results.append(row)
        print(f"binary head n=100 draw={draw}: assessment macro-F1="
              f"{row['assessment']['assessment_binary_macro_f1']:.4f}, "
              f"Crossing F1={row['assessment']['assessment_crossing']['f1']:.4f}", flush=True)
    return results


def run(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    if args.fit_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.fit_device)
    torch.set_num_threads(2)

    source_rows, source_files = _load_source_features(args.source_features.resolve())
    target_rows, target_files = _load_target_features(args.target_features.resolve())
    _, plan_rows = _verify_plan(args.subset_plan.resolve(), target_rows["training"], target_rows)

    output.mkdir(parents=True)
    started = datetime.now(timezone.utc).isoformat()
    _write_json(output / "status.json", {"status": "incomplete", "experiment": "E006c-binary-head"})
    model, source_checkpoint = _fit_source(source_rows, output, device)
    source_state = source_checkpoint["model_state"]
    source_head_sha256 = checksum(output / "source" / "best.pt")
    zero_dir = output / "budget-0000"
    zero_dir.mkdir()
    zero = _evaluate(model, _binary_rows(target_rows["development"]),
                     _binary_rows(target_rows["assessment"]), device)
    for split in ("development", "assessment"):
        _save_predictions(zero_dir / f"{split}-predictions.npz", zero["predictions"][split])
    zero_result = {"budget": 0, "draw": None, "fit_tracks": 0,
        "selection": json.loads((output / "source" / "metrics.json").read_text())["selection"],
        "development_metrics": zero["development_metrics"], "assessment": zero["metrics"],
        "fit_dir": str(zero_dir.resolve())}
    _write_json(zero_dir / "metrics.json", zero_result)

    adapted = _fit_target(source_state, source_head_sha256, target_rows, plan_rows, output, device)
    summary = {"status": "complete", "experiment": "E006c-binary-head",
        "source": {"checkpoint_sha256": SOURCE_SHA256, "feature_cache": source_files,
            "training_tracks": len(source_rows["training"]),
            "validation_tracks": len(source_rows["validation"]),
            "selected_binary_head_checkpoint_sha256": source_head_sha256,
            "settings": SOURCE_SETTINGS,
            "validation_metrics": json.loads((output / "source" / "metrics.json").read_text())["validation"]},
        "target": {"feature_cache": target_files,
            "labeled_access": {"fitting_tracks_per_draw": 100, "draws": 5, "fit_pool_tracks": 337,
                "development_calibration_tracks": 194, "development_calibration_frames": 3110,
                "assessment_audit_tracks": 469, "assessment_audit_frames": 7190,
                "assessment_used_for_model_selection": False,
                "assessment_used_for_retrospective_coverage_and_matched_coverage_diagnostics": True}},
        "protocol": {"classes": list(CLASSES), "fit_budget_tracks": 100, "draws": list(range(5)),
            "target_error": ERROR_TARGET, "target_optimizer": e004a_run.SETTINGS["optimizer"],
            "target_max_updates": e004a_run.SETTINGS["max_updates"],
            "target_check_updates": [0, *e004a_run._check_schedule(True, e004a_run.SETTINGS["max_updates"])],
            "target_patience_updates": e004a_run.EARLY_PATIENCE_UPDATES,
            "checkpoint_selection": "development track-weighted binary macro-F1, then CE; update 0 eligible"},
        "subset_plan": {"path": str(args.subset_plan.resolve()), "sha256": checksum(args.subset_plan)},
        "results": [zero_result, *adapted]}
    _write_json(output / "summary.json", summary)
    _write_json(output / "provenance.json", {"command": getattr(sys, "orig_argv", sys.argv),
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_features": str(args.source_features.resolve()),
        "target_features": str(args.target_features.resolve()),
        "subset_plan_sha256": checksum(args.subset_plan), "fit_device": str(device),
        "held_out_tests": False})
    _write_json(output / "status.json", {"status": "complete", "results": len(summary["results"]),
        "report": str((output / "summary.json").resolve())})
    print(f"E006c binary head complete: {output}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-features", type=Path, default=SOURCE_FEATURES)
    parser.add_argument("--target-features", type=Path, default=TARGET_FEATURES)
    parser.add_argument("--subset-plan", type=Path, default=SUBSET_PLAN)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fit-device", choices=("cpu", "cuda"), default="cpu")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
