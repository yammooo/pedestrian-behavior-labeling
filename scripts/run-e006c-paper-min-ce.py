#!/usr/bin/env python3
"""Run the E006c paper-fold minimum-development-CE head comparison on CPU."""

import argparse
import csv
import json
from pathlib import Path
import runpy

import numpy as np
import torch
from torch import nn

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import load_predictions, predict, prediction_metrics
from pedestrian_behavior.experiments import e003b_run, e004a_analysis, e004a_run
from pedestrian_behavior.training import save_checkpoint, seed_run


ROOT = Path("outputs/experiments/E006c/paper-min-ce-inputs-20261208")
OUTPUT = Path("outputs/experiments/E006c/paper-min-ce-20261208")
BUDGETS = (25, 50, 100, 250)
MAIN = ("road-full-e11", "loki-full-e8", "joint-plain-e6")
ZERO_ONLY = ("joint-domain-best-ce",)
MODALITIES = ("road-g-rgb-min-ce", "road-g-utonia-min-ce")
MODEL_IDENTITY = {
    "road-full-e11": ("road-waymo", 11),
    "loki-full-e8": ("loki", 8),
    "joint-plain-e6": ("joint", 6),
}
CLASSES = ("MOVING", "STOPPED", "WAITING_TO_CROSS", "CROSSING")
ERROR_TARGET = 0.05
COUNT_FIELDS = ("total_weight", "accepted_weight", "incorrect_weight", "labeled_frames", "accepted_frames")
SPLIT = runpy.run_path(str(Path(__file__).with_name("run-e006c-split-sensitivity.py")))
REPORT = runpy.run_path(str(Path(__file__).with_name("report-e006c-fold-budgets.py")))
ENSEMBLE = runpy.run_path(str(Path(__file__).with_name("report-e006c-ensemble.py")))
PLOT = runpy.run_path(str(Path(__file__).with_name("plot-euro-pvi-paper.py")))


class LinearHead(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.linear = nn.Linear(features, 4)

    def forward(self, inputs, lengths):
        logits = self.linear(inputs)
        valid = torch.arange(inputs.shape[1], device=inputs.device)[None, :] < lengths.to(inputs.device)[:, None]
        return logits.masked_fill(~valid[..., None], 0.)


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _resolve(base, value):
    path = Path(value)
    return path if path.is_absolute() else base / path


def _read_manifest(path):
    manifest = json.loads(path.read_text())
    models = manifest.get("models")
    if not isinstance(models, dict):
        raise ValueError("Feature manifest must contain a models mapping")
    return manifest, models


def _load_model_rows(manifest_path, entry):
    rows = []
    for split in ("training", "development", "assessment"):
        record = entry.get("features", {}).get(split)
        if not isinstance(record, dict) or not record.get("path"):
            raise ValueError(f"Missing {split} cache for {entry.get('key', entry.get('source'))}")
        path = _resolve(manifest_path.parent, record["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        expected_hash = record.get("sha256")
        if expected_hash and checksum(path) != expected_hash:
            raise ValueError(f"Feature-cache SHA256 mismatch: {path}")
        identity = record.get("identity")
        if identity is None:
            with np.load(path, allow_pickle=False) as archive:
                identity = json.loads(str(archive["metadata"]))
        if identity.get("split") != split:
            raise ValueError(f"Unexpected cache split identity in {path}")
        if identity.get("audit_sha256") != SPLIT["AUDIT_SHA256"]:
            raise ValueError(f"Feature cache does not use the frozen E006c audit: {path}")
        model_sha = entry.get("checkpoint_sha256", entry.get("sha256"))
        if model_sha and identity.get("checkpoint_sha256") != model_sha:
            raise ValueError(f"Checkpoint lineage differs in {path}")
        rows.extend(e003b_run._load_cache(path, identity))

    by_locator = {row["locator"]: row for row in rows}
    if len(by_locator) != len(rows) or len(rows) != 1000:
        raise ValueError(f"Expected 1,000 unique cached tracks, found {len(rows)}")
    return sorted(rows, key=lambda row: row["locator"])


def _load_prediction_rows(manifest_path, entry):
    record = entry.get("predictions")
    if isinstance(record, str):
        record = {"path": record, "sha256": entry.get("predictions_sha256")}
    if not isinstance(record, dict) or not record.get("path"):
        raise ValueError("A zero-only model must provide its aligned predictions archive")
    path = _resolve(manifest_path.parent, record["path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    if record.get("sha256") and checksum(path) != record["sha256"]:
        raise ValueError(f"Prediction archive SHA256 mismatch: {path}")
    provenance = record.get("provenance", entry.get("provenance"))
    if isinstance(provenance, str):
        provenance = {"path": provenance, "sha256": entry.get("provenance_sha256")}
    if not isinstance(provenance, dict) or not provenance.get("path") or not provenance.get("sha256"):
        raise ValueError("Zero-only prediction archive must include checksummed provenance")
    provenance_path = _resolve(manifest_path.parent, provenance["path"])
    if checksum(provenance_path) != provenance["sha256"]:
        raise ValueError(f"Prediction provenance SHA256 mismatch: {provenance_path}")
    json.loads(provenance_path.read_text())
    rows = load_predictions(path)
    if len(rows) != 1000 or len({row["locator"] for row in rows}) != 1000:
        raise ValueError(f"Expected 1,000 unique zero-only predictions, found {len(rows)}")
    return sorted(rows, key=lambda row: row["locator"])


def _same_population(reference, candidate, context):
    try:
        SPLIT["_same_population"](reference, candidate)
    except ValueError as error:
        raise ValueError(f"{context}: {error}") from error
    for left, right in zip(reference, candidate, strict=True):
        if left["features"].shape[0] != right["features"].shape[0]:
            raise ValueError(f"Feature lengths differ at {left['locator']}: {context}")


def _same_prediction_population(reference, candidate, context):
    left = {row["locator"]: row for row in reference}
    right = {row["locator"]: row for row in candidate}
    if len(left) != len(reference) or left.keys() != right.keys():
        raise ValueError(f"Prediction population differs: {context}")
    for locator, row in left.items():
        other = right[locator]
        if (row["group"] != other["group"] or row["archive"] != other["archive"]
                or not np.array_equal(row["targets"], other["targets"])
                or not np.array_equal(row["gt_valid"], other["gt_valid"])):
            raise ValueError(f"Prediction labels/groups differ at {locator}: {context}")
        logits = other["logits"]
        if logits.shape != (len(other["targets"]), 4) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid zero-only logits at {locator}: {context}")


def _checkpoint_path(base, entry):
    value = entry.get("checkpoint_path", entry.get("path"))
    if isinstance(value, dict):
        value = value.get("path")
    if not value:
        raise ValueError(f"Missing checkpoint path for {entry.get('key', entry.get('source'))}")
    return _resolve(base, value)


def _checkpoint_head(base, entry, *, padding=False):
    path = _checkpoint_path(base, entry)
    checkpoint_hash = entry.get("checkpoint_sha256", entry.get("sha256"))
    if checkpoint_hash and checksum(path) != checkpoint_hash:
        raise ValueError(f"Checkpoint SHA256 mismatch: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if entry.get("epoch") is not None and checkpoint.get("epoch") != entry["epoch"]:
        raise ValueError(f"Checkpoint epoch differs from manifest: {path}")
    state = checkpoint.get("model_state", {})
    if "head.weight" not in state or "head.bias" not in state:
        raise ValueError(f"Checkpoint has no four-state linear head: {path}")
    weight, bias = state["head.weight"].numpy().copy(), state["head.bias"].numpy().copy()
    if weight.shape[0] != 4 or bias.shape != (4,):
        raise ValueError(f"Unexpected source head shape in {path}")
    if padding:
        if weight.shape[1] != 128:
            raise ValueError("RGB source head must be 128-to-4 for learned late fusion")
        weight = np.concatenate((weight, np.zeros_like(weight)), axis=1)
    return {"weight": weight, "bias": bias, "path": str(path), "sha256": checkpoint_hash,
            "normalization": checkpoint.get("normalization")}


def _expected_identity(key, entry):
    if key in MODEL_IDENTITY:
        source, epoch = MODEL_IDENTITY[key]
        if entry.get("source") != source or entry.get("epoch") != epoch:
            raise ValueError(f"Unexpected source or epoch for {key}")
    if key == "joint-domain-best-ce" and entry.get("source") != "joint":
        raise ValueError("The adversarial zero anchor must be joint-trained")


def _folds(fold_plan_path, budget_reference, rows):
    plan = json.loads(fold_plan_path.read_text())
    folds = plan.get("folds", [])
    if len(folds) != 5 or [row.get("evaluation_fold") for row in folds] != list(range(5)):
        raise ValueError("Expected the saved E006c five-fold plan in fold order")
    prepared = []
    for fold in folds:
        index = fold["evaluation_fold"]
        fit_groups = set(fold["fit_groups"])
        validation_groups = set(fold["validation_groups"])
        evaluation_groups = set(fold["evaluation_groups"])
        if fit_groups & validation_groups or fit_groups & evaluation_groups or validation_groups & evaluation_groups:
            raise ValueError(f"Fold {index}: timestamp groups overlap")
        fit_pool = [row for row in rows if row["group"] in fit_groups]
        validation = [row for row in rows if row["group"] in validation_groups]
        assessment = [row for row in rows if row["group"] in evaluation_groups]
        if (len(fit_pool), len(validation), len(assessment)) != (600, 200, 200):
            raise ValueError(f"Fold {index}: expected 600/200/200 fit/validation/assessment tracks")
        order = e004a_run.recording_round_robin(fit_pool, index)
        locators = [row["locator"] for row in order[:100]]
        if locators != fold.get("fit_track_locators"):
            raise ValueError(f"Fold {index}: reconstructed first 100 differ from the saved plan")

        saved_path = budget_reference / f"fold-{index:02d}" / "subset-plans.json"
        saved = json.loads(saved_path.read_text())
        if saved.get("protocol", {}).get("fold") != index:
            raise ValueError(f"Fold {index}: budget subset plan has wrong fold identity")
        saved_budgets = saved.get("fit_budgets", {})
        order_locators = [row["locator"] for row in order]
        for budget in (25, 50, 250):
            selected = [track["locator"] for track in saved_budgets[str(budget)]["selected_tracks"]]
            if len(selected) != budget or len(set(selected)) != budget or set(selected) != set(order_locators[:budget]):
                raise ValueError(f"Fold {index}: saved n={budget} subset differs from the E006c prefix")
        subsets = {budget: sorted(order[:budget], key=lambda row: row["locator"]) for budget in BUDGETS}
        prepared.append({"fold": fold, "fit_pool": fit_pool, "development": validation,
            "assessment": assessment, "subsets": subsets})
    return plan, prepared


def _source_predictions(rows):
    return [{"locator": row["locator"], "archive": row["archive"], "group": row["group"],
        **{key: row[key] for key in ("sequence", "frame_indices") if key in row},
        "logits": row.get("source_logits", row.get("logits")),
        "targets": row["targets"], "gt_valid": row["gt_valid"],
        "source_flags": row.get("source_flags", {}), "conditions": {}} for row in rows]


def _concat_rows(rgb, lidar):
    _same_population(rgb, lidar, "RGB/LiDAR fusion")
    return [left | {"features": np.concatenate((left["features"], right["features"]), axis=1)}
            for left, right in zip(rgb, lidar, strict=True)]


def _metric_rows(predictions, binary):
    return SPLIT["_prediction_rows"](predictions, binary=binary)


def _mass(population, accepted):
    return REPORT["counts"](population, accepted)


def _risk_values(mass):
    return REPORT["ratios"](mass)


def _fixed_coverage(population, target=.60):
    curve = e004a_analysis._curve(population)
    index = min(int(np.searchsorted(curve["coverage"], target)), len(curve["coverage"]) - 1)
    threshold = float(curve["threshold"][index])
    mass = _mass(population, population["scores"] >= threshold)
    return mass | _risk_values(mass) | {"threshold": threshold}


def _mean_sd(values):
    values = np.asarray([value for value in values if value is not None], dtype=np.float64)
    return {"mean": float(values.mean()) if len(values) else None,
            "sd": float(values.std(ddof=1)) if len(values) > 1 else None,
            "n": int(len(values))}


def _summarize(fold_records, binary=False):
    class_count = 2 if binary else 4
    fold_rows, pooled_assessment, validation_masses, cutoff_masses, fixed_masses = [], [], [], [], []
    for row in fold_records:
        development = _metric_rows(row["development"], binary)
        assessment = _metric_rows(row["assessment"], binary)
        dev_population = SPLIT["_population"](development, binary=binary)
        eval_population = SPLIT["_population"](assessment, binary=binary)
        threshold, reject_all = e004a_analysis._choose_threshold(e004a_analysis._curve(dev_population), ERROR_TARGET)
        dev_accept = np.zeros(dev_population["frame_count"], dtype=bool) if reject_all else dev_population["scores"] >= threshold
        eval_accept = np.zeros(eval_population["frame_count"], dtype=bool) if reject_all else eval_population["scores"] >= threshold
        validation_mass, evaluation_mass = _mass(dev_population, dev_accept), _mass(eval_population, eval_accept)
        validation_masses.append({key: validation_mass[key] for key in COUNT_FIELDS})
        fixed_masses.append(_fixed_coverage(eval_population))
        cutoff_masses.append({key: evaluation_mass[key] for key in COUNT_FIELDS})
        val_metrics = prediction_metrics(development, class_count)["track_weighted"]
        eval_metrics = prediction_metrics(assessment, class_count)["track_weighted"]
        fold_rows.append({"fold": row["fold"], "validation_macro_f1": val_metrics["macro_f1"],
            "assessment_macro_f1": eval_metrics["macro_f1"], "threshold": threshold,
            "reject_all": reject_all, "validation_at_5pct": validation_mass | _risk_values(validation_mass),
            "assessment_at_validation_cutoff": evaluation_mass | _risk_values(evaluation_mass),
            "assessment_error_at_60": fixed_masses[-1]})
        pooled_assessment.extend(assessment)
    fixed = REPORT["pool"]([{key: row[key] for key in COUNT_FIELDS} for row in fixed_masses])
    validation = REPORT["pool"](validation_masses)
    cutoff = REPORT["pool"](cutoff_masses)
    pooled_population = SPLIT["_population"](pooled_assessment, binary=binary)
    return {"folds": fold_rows,
        "pooled_oof": {"macro_f1": prediction_metrics(pooled_assessment, class_count)["track_weighted"]["macro_f1"],
            "error_at_60": _risk_values(fixed)["error"], "coverage_at_60": _risk_values(fixed)["coverage"],
            "validation_at_5pct": validation | _risk_values(validation),
            "assessment_at_validation_cutoff": cutoff | _risk_values(cutoff),
            "tracks": len(pooled_assessment), "labeled_frames": int(pooled_population["frame_count"])},
        "fold_mean_sd": {"assessment_macro_f1": _mean_sd([row["assessment_macro_f1"] for row in fold_rows]),
            "assessment_error_at_60": _mean_sd([row["assessment_error_at_60"]["error"] for row in fold_rows]),
            "validation_coverage_at_5pct": _mean_sd([row["validation_at_5pct"]["coverage"] for row in fold_rows]),
            "validation_error_at_5pct": _mean_sd([row["validation_at_5pct"]["error"] for row in fold_rows]),
            "assessment_coverage_at_validation_cutoff": _mean_sd(
                [row["assessment_at_validation_cutoff"]["coverage"] for row in fold_rows]),
            "assessment_error_at_validation_cutoff": _mean_sd(
                [row["assessment_at_validation_cutoff"]["error"] for row in fold_rows])}}


def _class_table(fold_records, *, binary=False):
    class_names = ("NOT CROSSING", "CROSSING") if binary else CLASSES
    result = {}
    for fold in fold_records:
        predictions = fold["assessment"]
        rows = _metric_rows(predictions, binary)
        population = SPLIT["_population"](rows, binary=binary)
        development = SPLIT["_population"](_metric_rows(fold["development"], binary), binary=binary)
        threshold, reject_all = e004a_analysis._choose_threshold(e004a_analysis._curve(development), ERROR_TARGET)
        y, pred, weights = (population[key] for key in ("targets", "predicted", "weights"))
        accept = np.zeros(len(y), dtype=bool) if reject_all else population["scores"] >= threshold
        for index, name in enumerate(class_names):
            truth, prediction = y == index, pred == index
            row = result.setdefault(name, {key: 0. for key in
                ("true_weight", "accepted_true_weight", "accepted_predicted_weight", "correctly_accepted_weight")})
            row["true_frames"] = row.get("true_frames", 0) + int(truth.sum())
            row["true_weight"] += float(weights[truth].sum())
            row["accepted_true_weight"] += float(weights[accept & truth].sum())
            row["accepted_predicted_weight"] += float(weights[accept & prediction].sum())
            row["correctly_accepted_weight"] += float(weights[accept & truth & prediction].sum())
    total_accepted = sum(row["accepted_predicted_weight"] for row in result.values())
    for row in result.values():
        row["coverage"] = row["accepted_true_weight"] / row["true_weight"] if row["true_weight"] else None
        row["precision"] = (row["correctly_accepted_weight"] / row["accepted_predicted_weight"]
                            if row["accepted_predicted_weight"] else None)
        row["correctly_accepted"] = row["correctly_accepted_weight"] / row["true_weight"] if row["true_weight"] else None
        row["accepted_prediction_share"] = row["accepted_predicted_weight"] / total_accepted if total_accepted else None
    return result


def _select_min_ce(history):
    if not history:
        raise ValueError("Cannot select minimum CE from an empty history")
    return min(history, key=lambda row: (row["validation_ce"], row["optimizer_step"]))


def _fit_one(output, key, checkpoint, development, assessment, fit_rows, fold, budget):
    fit_dir = output / key / f"fold-{fold:02d}" / f"budget-{budget:04d}-draw-{fold:02d}"
    fit_dir.mkdir(parents=True)
    state = {"status": "incomplete", "model": key, "fold": fold, "budget": budget,
             "selection_metric": "four-state development track-averaged CE", "held_out_tests": False}
    _write(fit_dir / "status.json", state)
    try:
        seed_info = seed_run(0)
        model = LinearHead(fit_rows[0]["features"].shape[1]).to(torch.device("cpu")).eval()
        if checkpoint["weight"].shape != tuple(model.linear.weight.shape):
            raise ValueError(f"Checkpoint head width does not match {key} features")
        with torch.no_grad():
            model.linear.weight.copy_(torch.from_numpy(checkpoint["weight"]))
            model.linear.bias.copy_(torch.from_numpy(checkpoint["bias"]))
        training = e003b_run.CachedTracks(fit_rows)
        validation = e003b_run.CachedTracks(development)
        training_batches = e003b_run._batches(training, training=True, seed=0)
        validation_batches = e003b_run._batches(validation, seed=0)
        optimizer = torch.optim.AdamW(model.parameters(), **e004a_run.SETTINGS["optimizer"])
        schedule = e004a_run._check_schedule(True, e004a_run.SETTINGS["max_updates"])
        best, last_improvement, history, completed_updates = None, 0, [], 0

        def check(step):
            nonlocal best, last_improvement
            predictions = predict(model, validation_batches, torch.device("cpu"))
            metrics = prediction_metrics(predictions, 4)
            ce = metrics["track_ce"]
            if not np.isfinite(ce):
                raise ValueError("Nonfinite development CE")
            selected = best is None or ce < best["validation_ce"]
            if selected:
                last_improvement = step
                best = {"validation_ce": ce, "validation_f1": metrics["track_weighted"]["macro_f1"],
                        "optimizer_step": step}
                save_checkpoint(fit_dir / "best.pt", model, {"selection": best,
                    "source_checkpoint_sha256": checkpoint["sha256"], "model": key,
                    "budget": budget, "fold": fold})
            history.append({"optimizer_step": step, "validation_ce": ce,
                "validation_f1": metrics["track_weighted"]["macro_f1"], "selected": selected})
            _write(fit_dir / "history.json", history)
            print(f"{key} fold={fold} n={budget} update={step} dev_ce={ce:.6f}", flush=True)

        check(0)
        train_updates = e004a_run._fixed_update_epoch(1)
        stopping_reason = "update_cap"
        for step in schedule:
            train_updates(model, training_batches, optimizer, torch.device("cpu"),
                e004a_run.SETTINGS["clip_norm"], step_offset=completed_updates, updates=step - completed_updates)
            completed_updates = step
            check(step)
            if step - last_improvement >= e004a_run.EARLY_PATIENCE_UPDATES:
                stopping_reason = "patience"
                break

        selected_row = _select_min_ce(history)
        best_checkpoint = torch.load(fit_dir / "best.pt", map_location="cpu", weights_only=True)
        if best_checkpoint["selection"] != {key: best[key] for key in best}:
            raise ValueError("Saved minimum-CE checkpoint does not match its validation history")
        model.load_state_dict(best_checkpoint["model_state"], strict=True)
        development_predictions = predict(model, validation_batches, torch.device("cpu"))
        assessment_predictions = predict(model, e003b_run._batches(
            e003b_run.CachedTracks(assessment), seed=0), torch.device("cpu"))
        e004a_run._save_predictions(fit_dir / "development-predictions.npz", development_predictions)
        e004a_run._save_predictions(fit_dir / "assessment-predictions.npz", assessment_predictions)
        result = {"status": "complete", "model": key, "fold": fold, "budget": budget,
            "selected_update": selected_row["optimizer_step"], "actual_optimizer_updates": completed_updates,
            "stopping_reason": stopping_reason, "selection": best,
            "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "source_checkpoint_sha256": checkpoint["sha256"], "determinism": seed_info,
            "development_predictions": str(fit_dir / "development-predictions.npz"),
            "assessment_predictions": str(fit_dir / "assessment-predictions.npz"),
            "held_out_tests": False}
        _write(fit_dir / "selected-metrics.json", result)
        state["status"] = "complete"
        _write(fit_dir / "status.json", state)
        return {"fold": fold, "budget": budget, "development": development_predictions,
                "assessment": assessment_predictions, "selected_update": selected_row["optimizer_step"],
                "fit_dir": str(fit_dir)}
    except BaseException as error:
        _write(fit_dir / "status.json", state | {"status": "failed",
            "failure": {"type": type(error).__name__, "message": str(error)}})
        raise


def _zero_anchor(output, key, model_rows, fold_rows, head=None):
    result = []
    for item in fold_rows:
        index = item["fold"]
        dev_groups = set(item["fold_record"]["validation_groups"])
        eval_groups = set(item["fold_record"]["evaluation_groups"])
        development = [row for row in model_rows if row["group"] in dev_groups]
        assessment = [row for row in model_rows if row["group"] in eval_groups]
        if head is None:
            dev_predictions, eval_predictions = _source_predictions(development), _source_predictions(assessment)
        else:
            model = LinearHead(assessment[0]["features"].shape[1]).to(torch.device("cpu")).eval()
            with torch.no_grad():
                model.linear.weight.copy_(torch.from_numpy(head["weight"]))
                model.linear.bias.copy_(torch.from_numpy(head["bias"]))
            dev_predictions = predict(model, e003b_run._batches(e003b_run.CachedTracks(development)), torch.device("cpu"))
            eval_predictions = predict(model, e003b_run._batches(e003b_run.CachedTracks(assessment)), torch.device("cpu"))
            source = {row["locator"]: row["source_logits"] for row in development + assessment}
            maximum = max(float(np.max(np.abs(row["logits"] - source[row["locator"]])))
                          for row in dev_predictions + eval_predictions)
            if maximum > 2e-5:
                raise ValueError(f"{key} zero-head replay differs from saved source logits: {maximum}")
            dev_predictions, eval_predictions = _source_predictions(development), _source_predictions(assessment)
        fit_dir = output / key / f"fold-{index:02d}" / f"budget-0000-draw-{index:02d}"
        fit_dir.mkdir(parents=True, exist_ok=True)
        e004a_run._save_predictions(fit_dir / "development-predictions.npz", dev_predictions)
        e004a_run._save_predictions(fit_dir / "assessment-predictions.npz", eval_predictions)
        result.append({"fold": index, "budget": 0, "development": dev_predictions,
                       "assessment": eval_predictions, "fit_dir": str(fit_dir)})
    return result


def _load_outputs(path):
    return {"development": load_predictions(path / "development-predictions.npz"),
            "assessment": load_predictions(path / "assessment-predictions.npz")}


def _model_fold_rows(rows, item, budget):
    fold = item["fold"]
    by_id = {row["locator"]: row for row in rows}
    fit_ids = {row["locator"] for row in item["subsets"][budget]}
    if not fit_ids <= by_id.keys():
        raise ValueError(f"Fold {fold['evaluation_fold']}: model cache is missing selected fit tracks")
    fit_rows = sorted((by_id[locator] for locator in fit_ids), key=lambda row: row["locator"])
    development = [row for row in rows if row["group"] in set(fold["validation_groups"])]
    assessment = [row for row in rows if row["group"] in set(fold["evaluation_groups"])]
    if len(fit_rows) != budget or len(development) != 200 or len(assessment) != 200:
        raise ValueError(f"Fold {fold['evaluation_fold']}: model-specific split counts differ")
    return fit_rows, development, assessment


def _average_results(output, key, left, right, budgets):
    records = []
    for budget in budgets:
        folds = []
        for index in range(5):
            left_dir = output / left / f"fold-{index:02d}" / f"budget-{budget:04d}-draw-{index:02d}"
            right_dir = output / right / f"fold-{index:02d}" / f"budget-{budget:04d}-draw-{index:02d}"
            lrows, rrows = load_predictions(left_dir / "assessment-predictions.npz"), load_predictions(right_dir / "assessment-predictions.npz")
            dleft, dright = load_predictions(left_dir / "development-predictions.npz"), load_predictions(right_dir / "development-predictions.npz")
            dev = ENSEMBLE["ensemble_tracks"](dleft, dright, f"{key} fold {index} budget {budget} development")
            assessment = ENSEMBLE["ensemble_tracks"](lrows, rrows, f"{key} fold {index} budget {budget} assessment")
            directory = output / key / f"fold-{index:02d}" / f"budget-{budget:04d}-draw-{index:02d}"
            directory.mkdir(parents=True, exist_ok=True)
            e004a_run._save_predictions(directory / "development-predictions.npz", dev)
            e004a_run._save_predictions(directory / "assessment-predictions.npz", assessment)
            folds.append({"fold": index, "budget": budget, "development": dev,
                          "assessment": assessment, "fit_dir": str(directory)})
        records.extend(folds)
    return records


def _tsiakas(road_zero, rule_path):
    saved = json.loads(rule_path.read_text()).get("folds", [])
    if len(saved) != 5:
        raise ValueError("Expected five saved Tsiakas weighted-count folds")
    rows = []
    for index, reference in enumerate(saved):
        fold = next(row for row in road_zero if row["fold"] == index)
        assessment = _metric_rows(fold["assessment"], True)
        population = SPLIT["_population"](assessment, binary=True)
        rule = reference["counts"]["rule"]
        coverage = rule["accepted"] / rule["total"]
        curve = e004a_analysis._curve(population)
        position = min(int(np.searchsorted(curve["coverage"], coverage)), len(curve["coverage"]) - 1)
        threshold = float(curve["threshold"][position])
        accepted = population["scores"] >= threshold
        road_counts = {"total": float(population["weights"].sum()),
            "accepted": float(population["weights"][accepted].sum()),
            "error": float(population["weights"][accepted & (population["targets"] != population["predicted"])].sum()),
            "true_crossing": float(population["weights"][population["targets"] == 1].sum()),
            "predicted_crossing": float(population["weights"][accepted & (population["predicted"] == 1)].sum()),
            "correct_crossing": float(population["weights"][accepted & (population["targets"] == 1)
                & (population["predicted"] == 1)].sum())}
        def metrics(counts):
            div = lambda numerator, denominator: numerator / denominator if denominator else None
            return {"coverage": div(counts["accepted"], counts["total"]),
                "error": div(counts["error"], counts["accepted"]),
                "crossing_precision": div(counts["correct_crossing"], counts["predicted_crossing"]),
                "crossing_correctly_accepted": div(counts["correct_crossing"], counts["true_crossing"])}
        rows.append({"fold": index, "threshold": threshold, "rule": rule,
            "rule_metrics": reference["rule"], "road_counts": road_counts, "road_metrics": metrics(road_counts)})
    pooled = {}
    for method, counts_key in (("rule", "counts"), ("road", "road_counts")):
        if method == "rule":
            counts = {key: sum(row["rule"][key] for row in rows) for key in
                ("total", "accepted", "error", "true_crossing", "predicted_crossing", "correct_crossing")}
        else:
            counts = {key: sum(row["road_counts"][key] for row in rows) for key in
                ("total", "accepted", "error", "true_crossing", "predicted_crossing", "correct_crossing")}
        accepted, total = counts["accepted"], counts["total"]
        pooled[method] = {"coverage": accepted / total if total else None,
            "error": counts["error"] / accepted if accepted else None,
            "crossing_precision": counts["correct_crossing"] / counts["predicted_crossing"]
                if counts["predicted_crossing"] else None,
            "crossing_correctly_accepted": counts["correct_crossing"] / counts["true_crossing"]
                if counts["true_crossing"] else None, "counts": counts}
    return {"folds": rows, "pooled": pooled, "reference": str(rule_path)}


def _format_tsiakas_table(output, comparison):
    path = output / "table-tsiakas-matched-coverage.csv"
    metrics = ("coverage", "error", "crossing_precision", "crossing_correctly_accepted")
    fields = ("method", *(f"{name}_{stat}_pct" for name in metrics for stat in ("pooled", "fold_mean", "fold_sd")))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for method in ("rule", "road"):
            row = {"method": "Adapted Tsiakas" if method == "rule" else "ROAD epoch 11"}
            for name in metrics:
                values = [fold["rule_metrics"][name] if method == "rule" else fold["road_metrics"][name]
                          for fold in comparison["folds"]]
                row[f"{name}_pooled_pct"] = 100 * comparison["pooled"][method][name]
                row[f"{name}_fold_mean_pct"] = 100 * float(np.mean(values))
                row[f"{name}_fold_sd_pct"] = 100 * float(np.std(values, ddof=1))
            writer.writerow(row)
    return str(path)


def _format_tables(output, results, classes):
    pct = lambda value: 100 * value if value is not None else None
    table_path = output / "table-main.csv"
    fields = ("model", "budget", "label_set", "macro_f1_pct", "error_at_60_pct",
        "validation_coverage_at_5pct_pct", "validation_error_at_5pct_pct",
        "assessment_coverage_at_validation_cutoff_pct", "assessment_error_at_validation_cutoff_pct",
        "fold_macro_f1_mean_pct", "fold_macro_f1_sd_pct", "fold_error_at_60_mean_pct", "fold_error_at_60_sd_pct",
        "fold_validation_coverage_mean_pct", "fold_validation_coverage_sd_pct",
        "fold_validation_error_mean_pct", "fold_validation_error_sd_pct")
    with table_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for key, budgets in results.items():
            for budget, labels in budgets.items():
                for label, summary in labels.items():
                    pooled = summary["pooled_oof"]
                    fold = summary["fold_mean_sd"]
                    writer.writerow({"model": key, "budget": budget, "label_set": label,
                        "macro_f1_pct": 100 * pooled["macro_f1"],
                        "error_at_60_pct": 100 * pooled["error_at_60"],
                        "validation_coverage_at_5pct_pct": pct(pooled["validation_at_5pct"]["coverage"]),
                        "validation_error_at_5pct_pct": pct(pooled["validation_at_5pct"]["error"]),
                        "assessment_coverage_at_validation_cutoff_pct": pct(pooled["assessment_at_validation_cutoff"]["coverage"]),
                        "assessment_error_at_validation_cutoff_pct": pct(pooled["assessment_at_validation_cutoff"]["error"]),
                        "fold_macro_f1_mean_pct": 100 * fold["assessment_macro_f1"]["mean"],
                        "fold_macro_f1_sd_pct": 100 * fold["assessment_macro_f1"]["sd"] if fold["assessment_macro_f1"]["sd"] is not None else None,
                        "fold_error_at_60_mean_pct": 100 * fold["assessment_error_at_60"]["mean"],
                        "fold_error_at_60_sd_pct": 100 * fold["assessment_error_at_60"]["sd"] if fold["assessment_error_at_60"]["sd"] is not None else None,
                        "fold_validation_coverage_mean_pct": 100 * fold["validation_coverage_at_5pct"]["mean"],
                        "fold_validation_coverage_sd_pct": 100 * fold["validation_coverage_at_5pct"]["sd"] if fold["validation_coverage_at_5pct"]["sd"] is not None else None,
                        "fold_validation_error_mean_pct": 100 * fold["validation_error_at_5pct"]["mean"] if fold["validation_error_at_5pct"]["mean"] is not None else None,
                        "fold_validation_error_sd_pct": 100 * fold["validation_error_at_5pct"]["sd"] if fold["validation_error_at_5pct"]["sd"] is not None else None})
    class_path = output / "road-e11-100-per-class.csv"
    with class_path.open("w", newline="") as stream:
        columns = ("label_set", "class", "true_frames", "true_weight", "accepted_true_weight", "accepted_predicted_weight",
                   "correctly_accepted_weight", "coverage_pct", "precision_pct", "correctly_accepted_pct",
                   "accepted_prediction_share_pct")
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for label_set, rows in classes.items():
            for name, row in rows.items():
                writer.writerow({"label_set": label_set, "class": name, "true_frames": row["true_frames"],
                "true_weight": row["true_weight"], "accepted_true_weight": row["accepted_true_weight"],
                "accepted_predicted_weight": row["accepted_predicted_weight"],
                "correctly_accepted_weight": row["correctly_accepted_weight"],
                "coverage_pct": pct(row["coverage"]), "precision_pct": pct(row["precision"]),
                "correctly_accepted_pct": pct(row["correctly_accepted"]),
                "accepted_prediction_share_pct": pct(row["accepted_prediction_share"])})
    return str(table_path), str(class_path)


def run(args):
    manifest_path = args.features_manifest.resolve()
    manifest, models = _read_manifest(manifest_path)
    required = (*MAIN, *ZERO_ONLY, *MODALITIES)
    absent = [key for key in required if key not in models]
    if absent:
        raise ValueError(f"Feature manifest is missing required models: {absent}")
    if args.output.exists():
        raise FileExistsError(f"Preserving existing outputs; choose a fresh root: {args.output}")
    args.output.mkdir(parents=True)
    status_path = args.output / "status.json"
    expected_fits = 3 * 5 * len(BUDGETS) + 2 * 5 + 5
    status = {"status": "incomplete", "experiment": "E006c", "kind": "paper minimum-CE five-fold comparison",
        "fits_expected": expected_fits, "fits_completed": 0, "zero_anchors_expected": (len(required) + 3) * 5,
        "held_out_tests": False}
    _write(status_path, status)

    loaded = {}
    for key in required:
        entry = models[key] | {"key": key}
        _expected_identity(key, entry)
        if key in ZERO_ONLY:
            loaded[key] = (_source_predictions(_load_model_rows(manifest_path, entry))
                           if "features" in entry else _load_prediction_rows(manifest_path, entry))
        else:
            loaded[key] = _load_model_rows(manifest_path, entry)
    reference = loaded[MAIN[0]]
    for key in required[1:]:
        if key in ZERO_ONLY:
            _same_prediction_population(reference, loaded[key], key)
        else:
            _same_population(reference, loaded[key], key)
    plan, prepared = _folds(args.fold_plan, args.budget_reference, reference)
    _write(args.output / "fold-plan.json", plan)
    # Check fold-local modality inputs share the full model's exact population before concatenating.
    fusion_rows = _concat_rows(loaded[MODALITIES[0]], loaded[MODALITIES[1]])
    fusion_head = _checkpoint_head(manifest_path.parent, models[MODALITIES[0]] | {"key": MODALITIES[0]}, padding=True)
    main_heads = {key: _checkpoint_head(manifest_path.parent, models[key] | {"key": key}) for key in MAIN}
    modality_heads = {key: _checkpoint_head(manifest_path.parent, models[key] | {"key": key}) for key in MODALITIES}
    loaded["road-rgb-lidar-learned"] = fusion_rows

    fold_rows = []
    for item in prepared:
        fold_rows.append({"fold": item["fold"]["evaluation_fold"], "fold_record": item["fold"]})
    # Write every zero-fitting anchor before starting any optimizer updates.
    anchors = {}
    for key in required:
        head = None if key in ZERO_ONLY else (main_heads.get(key) or modality_heads.get(key))
        anchors[key] = _zero_anchor(args.output, key, loaded[key], fold_rows, head=head)
        _write(args.output / key / "zero-summary.json", _summarize(anchors[key], binary=False))

    anchors["road-rgb-lidar-learned"] = _zero_anchor(args.output, "road-rgb-lidar-learned",
        fusion_rows, fold_rows, head=fusion_head)
    _write(args.output / "road-rgb-lidar-learned" / "zero-summary.json",
        _summarize(anchors["road-rgb-lidar-learned"], binary=False))

    anchors["road-loki-mean"] = _average_results(args.output, "road-loki-mean",
        MAIN[0], MAIN[1], (0,))
    anchors["road-rgb-lidar-mean"] = _average_results(args.output, "road-rgb-lidar-mean",
        MODALITIES[0], MODALITIES[1], (0,))
    zero_summaries = {key: {"four_state": _summarize(rows, binary=False),
                             "binary": _summarize(rows, binary=True)} for key, rows in anchors.items()}
    _write(args.output / "zero-anchors.json", zero_summaries)
    status.update(status="zero-anchors-complete", zero_anchors_completed=len(anchors) * 5,
        completed_zero_models=list(anchors), fits_completed=0)
    _write(status_path, status)

    fit_results, completed = {ZERO_ONLY[0]: {"0": anchors[ZERO_ONLY[0]]}}, []
    training_models = [(key, key, BUDGETS, main_heads[key]) for key in MAIN]
    training_models.extend((key, key, (100,), modality_heads[key]) for key in MODALITIES)
    training_models.append(("road-rgb-lidar-learned", "road-rgb-lidar-learned", (100,), fusion_head))
    for key, row_key, budgets, head in training_models:
        fit_results[key] = {"0": anchors[key]}
        model_rows = loaded[row_key]
        for budget in budgets:
            fit_results[key][str(budget)] = []
            for item in prepared:
                index = item["fold"]["evaluation_fold"]
                fit_rows, development, assessment = _model_fold_rows(model_rows, item, budget)
                result = _fit_one(args.output, key, head, development, assessment,
                    fit_rows, index, budget)
                fit_results[key][str(budget)].append(result)
                completed.append({"model": key, "fold": index, "budget": budget,
                                  "fit_dir": result["fit_dir"]})
                status.update(status="incomplete", fits_completed=len(completed), completed=completed)
                _write(status_path, status)

    # Replay probability averages from the original/fitted arms.
    fit_results["road-loki-mean"] = {"0": anchors["road-loki-mean"]}
    fit_results["road-rgb-lidar-mean"] = {"0": anchors["road-rgb-lidar-mean"]}
    for key, left, right in (("road-loki-mean", MAIN[0], MAIN[1]),
                             ("road-rgb-lidar-mean", MODALITIES[0], MODALITIES[1])):
        budgets = (25, 50, 100, 250) if key == "road-loki-mean" else (100,)
        for budget in budgets:
            fit_results[key][str(budget)] = _average_results(args.output, key, left, right, (budget,))

    summaries = {}
    for key, budgets in fit_results.items():
        summaries[key] = {}
        for budget, rows in budgets.items():
            summaries[key][budget] = {"four_state": _summarize(rows, binary=False),
                                      "binary": _summarize(rows, binary=True)}
    classes = {"four_state": _class_table(fit_results[MAIN[0]]["100"]),
               "binary": _class_table(fit_results[MAIN[0]]["100"], binary=True)}
    tsiakas = _tsiakas(fit_results[MAIN[0]]["0"], args.rule_reference)
    table_paths = _format_tables(args.output, summaries, classes)
    table_paths = (*table_paths, _format_tsiakas_table(args.output, tsiakas))
    figure_rows = []
    figure_models = (*MAIN, "road-loki-mean")
    for key in figure_models:
        for budget in (0, *BUDGETS):
            labels = summaries[key][str(budget)]
            figure_rows.append({"source": key, "budget": budget,
                "four_state_error_at_60": {"pooled": {
                    "error": labels["four_state"]["pooled_oof"]["error_at_60"],
                    "coverage": labels["four_state"]["pooled_oof"]["coverage_at_60"]},
                    "fold_range": [min(row["assessment_error_at_60"]["error"] for row in labels["four_state"]["folds"]),
                                   max(row["assessment_error_at_60"]["error"] for row in labels["four_state"]["folds"])]},
                "binary_error_at_60": {"pooled": {
                    "error": labels["binary"]["pooled_oof"]["error_at_60"],
                    "coverage": labels["binary"]["pooled_oof"]["coverage_at_60"]},
                    "fold_range": [min(row["assessment_error_at_60"]["error"] for row in labels["binary"]["folds"]),
                                   max(row["assessment_error_at_60"]["error"] for row in labels["binary"]["folds"])]}})
    _write(args.output / "figure-2-summary.json", figure_rows)
    PLOT["plot"](figure_rows, fold_figure=args.output / "figure-2",
        sources=((MAIN[0], "ROAD-Waymo", "o", "-", "#18688c"),
                 (MAIN[1], "LOKI", "s", "--", "#a45019"),
                 (MAIN[2], "Joint", "^", ":", "#76549b"),
                 ("road-loki-mean", "ROAD + LOKI mean", "D", "-.", "#34834a")))
    _write(args.output / "road-e11-100-per-class.json", classes)
    _write(args.output / "tsiakas-matched-coverage.json", tsiakas)
    report = {"status": "complete", "experiment": "E006c", "kind": "paper minimum-CE five-fold comparison",
        "inputs": {"feature_manifest": str(manifest_path), "fold_plan": str(args.fold_plan.resolve()),
            "budget_reference": str(args.budget_reference.resolve()), "rule_reference": str(args.rule_reference.resolve()),
            "manifest": manifest},
        "protocol": {"folds": 5, "budgets": [0, *BUDGETS],
            "selection": "earliest minimum four-state development track-averaged CE; update 0 eligible",
            "selection_checkpoints": [0, *e004a_run._check_schedule(True, e004a_run.SETTINGS["max_updates"])],
            "max_updates": e004a_run.SETTINGS["max_updates"], "patience_updates": e004a_run.EARLY_PATIENCE_UPDATES,
            "patience_rule": "1500 updates since strict CE improvement", "fit_seed": 0,
            "cutoff": "per-fold, per-model, per-label validation cutoff targeting at most 5% observed error",
            "error_at_60": "rank within each evaluation fold; keep score ties; pool accepted/error track-weighted masses",
            "ensemble": "average four-state softmax probabilities 50/50; collapse to binary after averaging",
            "held_out_tests": False},
        "summary": summaries, "figure_2_summary": str(args.output / "figure-2-summary.json"),
        "road_e11_100_per_class": classes, "tsiakas_matched_coverage": tsiakas,
        "paper_tables": table_paths}
    _write(args.output / "summary.json", report)
    status.update(status="complete", fits_completed=len(completed), completed=completed,
        zero_anchors_completed=len(anchors) * 5, summary=str(args.output / "summary.json"))
    _write(status_path, status)
    print(f"E006c paper min-CE run complete: {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-manifest", type=Path, default=ROOT / "manifest.json")
    parser.add_argument("--fold-plan", type=Path, default=ROOT / "fold-plan.json")
    parser.add_argument("--budget-reference", type=Path, default=ROOT / "budget-reference")
    parser.add_argument("--rule-reference", type=Path, default=ROOT / "tsiakas-five-folds.json")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args)


if __name__ == "__main__":
    main()
