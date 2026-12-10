#!/usr/bin/env python3
"""Fit and evaluate E005c's jointly learned late-fusion head on saved features."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import load_predictions, predict, prediction_metrics
from pedestrian_behavior.experiments import e003b_run, e004a_run
from pedestrian_behavior.training import reload_checkpoint, seed_run


FEATURES_DIR = Path("outputs/experiments/E005/modality-ablation/e005c-euro-pvi-late-fusion-20261207-182528/features")
FOLD_REFERENCE = Path("outputs/experiments/E006c/split-sensitivity-20261205")
REFERENCE_SUMMARY = FEATURES_DIR.parent / "evaluation/summary.json"
OUTPUT = Path("outputs/experiments/E005/modality-ablation/e005c-learned-fusion-20261207")
ERROR_TARGET = .05
CLASSES = 4


def _load_script(name, filename):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


late = _load_script("e005c_late_fusion_helpers", "run-e005c-euro-pvi-late-fusion.py")
e006c = late.e006c


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class LinearHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(256, CLASSES)

    def forward(self, inputs, lengths):
        logits = self.linear(inputs)
        valid = torch.arange(inputs.shape[1], device=inputs.device)[None, :] < lengths.to(inputs.device)[:, None]
        return logits.masked_fill(~valid[..., None], 0.)


def _combined_rows(rgb_rows, lidar_rows):
    by_locator = {row["locator"]: row for row in lidar_rows}
    if len(by_locator) != len(lidar_rows) or set(by_locator) != {row["locator"] for row in rgb_rows}:
        raise ValueError("RGB and LiDAR feature caches do not contain the same tracks")
    rows = []
    for rgb in rgb_rows:
        lidar = by_locator[rgb["locator"]]
        if (rgb["group"] != lidar["group"] or rgb["archive"] != lidar["archive"]
                or not np.array_equal(rgb["targets"], lidar["targets"])
                or not np.array_equal(rgb["gt_valid"], lidar["gt_valid"])):
            raise ValueError(f"RGB and LiDAR labels/groups differ for {rgb['locator']}")
        if (rgb["features"].shape != lidar["features"].shape
                or rgb["features"].ndim != 2 or rgb["features"].shape[1] != 128
                or not np.isfinite(rgb["features"]).all() or not np.isfinite(lidar["features"]).all()):
            raise ValueError(f"Invalid paired 128-D features for {rgb['locator']}")
        rows.append(rgb | {"features": np.concatenate((rgb["features"], lidar["features"]), axis=1),
            "source_flags": rgb["source_flags"] | lidar["source_flags"]})
    return rows


def _new_head(rgb_head, device):
    model = LinearHead().to(device)
    with torch.no_grad():
        model.linear.weight.copy_(torch.from_numpy(np.concatenate((
            rgb_head["weight"], np.zeros((CLASSES, 128), dtype=np.float32)), axis=1)).to(device))
        model.linear.bias.copy_(torch.from_numpy(rgb_head["bias"]).to(device))
    if sum(parameter.numel() for parameter in model.parameters()) != 1028:
        raise ValueError("Learned E005c fusion must train exactly 1,028 linear-head parameters")
    return model.eval()


def _step_zero_check(rows, rgb_head, device):
    model = _new_head(rgb_head, device)
    actual = predict(model, e003b_run._batches(e003b_run.CachedTracks(rows), seed=0), device)
    expected = {row["locator"]: row for row in rows}
    max_abs = 0.
    matches = 0
    total = 0
    for row in actual:
        reference = expected[row["locator"]]["source_logits"]
        if row["logits"].shape != reference.shape:
            raise ValueError(f"Step-zero shape mismatch for {row['locator']}")
        max_abs = max(max_abs, float(np.max(np.abs(row["logits"] - reference))))
        matches += int(np.count_nonzero(row["logits"].argmax(axis=1) == reference.argmax(axis=1)))
        total += len(reference)
    if len(actual) != 1000 or matches != total or max_abs > 2e-5:
        raise ValueError(f"Zero-LiDAR initialization failed: {matches}/{total} argmax matches, max abs {max_abs}")
    return {"tracks": len(actual), "context_timesteps": total,
        "gt_timesteps": int(sum(row["gt_valid"].sum() for row in rows)),
        "argmax_matches": matches, "argmax_total": total, "max_absolute_logit_difference": max_abs,
        "tolerance": 2e-5}


def _fit_fold(output, fold, rows, rgb_head, feature_manifest):
    index = fold["evaluation_fold"]
    dev_groups, eval_groups = set(fold["validation_groups"]), set(fold["evaluation_groups"])
    selected = set(fold["fit_track_locators"])
    training = sorted((row for row in rows if row["locator"] in selected), key=lambda row: row["locator"])
    development = e006c._fold_rows(rows, dev_groups)
    assessment = e006c._fold_rows(rows, eval_groups)
    if len(training) != 100 or len(development) != 200 or len(assessment) != 200:
        raise ValueError(f"Learned fusion fold {index} has an unexpected fitting/validation/evaluation population")

    attempt = output / f"fold-{index:02d}"
    attempt.mkdir()
    device = torch.device("cpu")
    seed_info = seed_run(0)
    model = _new_head(rgb_head, device)
    train_batches = e003b_run._batches(e003b_run.CachedTracks(training), training=True, seed=0)
    development_batches = e003b_run._batches(e003b_run.CachedTracks(development), seed=0)
    settings = e004a_run.SETTINGS
    check_updates = e004a_run._check_schedule(True, settings["max_updates"])
    config = {"experiment": "E005c-learned-late-fusion", "source": "road-waymo",
        "target": "euro-pvi", "architecture": "joint-linear-256-to-4",
        "input_order": ["g-rgb 128-D", "g-utonia 128-D"], "trainable_parameters": 1028,
        "initialization": "original g-rgb head in first 128 columns; remaining 128 columns zero",
        "source_checkpoint_sha256": feature_manifest["arms"]["g-rgb"]["checkpoint_sha256"],
        "source_head_sha256": e004a_run._head_digest(rgb_head["weight"], rgb_head["bias"]),
        "feature_sha256": {arm: feature_manifest["arms"][arm]["features_sha256"] for arm in ("g-rgb", "g-utonia")},
        "fit_budget_tracks": 100, "draw": index, "training_seed": 0,
        "fit_track_locators": fold["fit_track_locators"], "development_groups": sorted(dev_groups),
        "assessment_groups": sorted(eval_groups), "normalization": "each frozen embedding uses its source checkpoint statistics",
        "optimizer": settings["optimizer"], "max_optimizer_updates": settings["max_updates"],
        "early_check_updates": [0, *check_updates], "patience_updates": e004a_run.EARLY_PATIENCE_UPDATES,
        "clip_norm": settings["clip_norm"], "batch_size": settings["batch_size"],
        "selection": "four-state track-weighted validation macro-F1; CE breaks ties; update 0 eligible",
        "device": "cpu", "wandb": False, "held_out_tests": False}
    _write(attempt / "config.json", config)
    _write(attempt / "fit-plan.json", {"budget": 100, "draw": index,
        "selected_tracks": fold["fit_track_locators"]})
    _write(attempt / "provenance.json", {"determinism": seed_info,
        "feature_manifest": str(feature_manifest["_path"]),
        "feature_manifest_sha256": feature_manifest["_sha256"],
        "fold_plan_sha256": feature_manifest["_fold_plan_sha256"],
        "training_code_sha256": checksum(e004a_run.shared_training.__file__),
        "fit_helper_sha256": checksum(e004a_run.__file__), "held_out_tests": False})
    _write(attempt / "status.json", {"status": "incomplete", "fold": index, "held_out_tests": False})
    history_path = attempt / "history.json"

    def validate(current):
        tracks = predict(current, development_batches, device)
        return prediction_metrics(tracks, CLASSES)

    def on_step(step, loss):
        with (attempt / "steps.jsonl").open("a") as stream:
            stream.write(json.dumps({"optimizer_step": step, "training_ce": loss}, allow_nan=False) + "\n")

    def on_check(_row, history):
        _write(history_path, history)

    fit_result = e004a_run.fit(model, train_batches, validate,
        torch.optim.AdamW(model.parameters(), **settings["optimizer"]), device, attempt,
        {"config": config, "normalization": "source-specific frozen feature normalization",
         "fit_plan": {"budget": 100, "draw": index}}, on_check,
        epochs=len(check_updates), patience=settings["patience_checks"], clip_norm=settings["clip_norm"],
        on_step=on_step, epoch_operation=e004a_run._fixed_update_epoch(settings["updates_per_check"]),
        initial_candidate=True, check_updates=check_updates,
        patience_updates=e004a_run.EARLY_PATIENCE_UPDATES)
    selected_checkpoint = reload_checkpoint(attempt / "best.pt", model, device)
    selected_development = predict(model, development_batches, device)
    selected_assessment = predict(model,
        e003b_run._batches(e003b_run.CachedTracks(assessment), seed=0), device)
    late._check_predictions(selected_development, development, fold, "development", "learned late fusion")
    late._check_predictions(selected_assessment, assessment, fold, "assessment", "learned late fusion")
    e004a_run._save_predictions(attempt / "development-predictions.npz", selected_development)
    e004a_run._save_predictions(attempt / "assessment-predictions.npz", selected_assessment)
    selected_update = int(selected_checkpoint["selection"]["optimizer_step"])
    metrics = {"development": prediction_metrics(selected_development, CLASSES),
        "assessment": prediction_metrics(selected_assessment, CLASSES),
        "selected_update": selected_update, "actual_optimizer_updates": sum(
            row["optimizer_steps"] for row in fit_result["history"]),
        "stopping_reason": fit_result["stopping_reason"], "selection": fit_result["selection"],
        "held_out_tests": False}
    _write(attempt / "selected-metrics.json", metrics)
    _write(attempt / "status.json", {"status": "complete", "fold": index,
        "selected_update": selected_update, "held_out_tests": False})
    return {"fold": index, "budget": 100, "development": load_predictions(attempt / "development-predictions.npz"),
        "assessment": load_predictions(attempt / "assessment-predictions.npz"),
        "selected_update": selected_update, "actual_optimizer_updates": metrics["actual_optimizer_updates"],
        "stopping_reason": fit_result["stopping_reason"]}


def _summaries(fold_rows):
    four = e006c._fold_summary([row | {
        "development": e006c._prediction_rows(row["development"]),
        "assessment": e006c._prediction_rows(row["assessment"])} for row in fold_rows])
    four["error_at_60pct_fold_matched"] = late._fold_matched_coverage(fold_rows)
    binary = e006c._fold_summary([row | {
        "development": e006c._prediction_rows(row["development"], binary=True),
        "assessment": e006c._prediction_rows(row["assessment"], binary=True)} for row in fold_rows], binary=True)
    binary["error_at_60pct_fold_matched"] = late._fold_matched_coverage(fold_rows, binary=True)
    return {"four_state": four, "binary": binary}


def _paired_differences(learned, reference):
    deltas = []
    for candidate, baseline in zip(learned["folds"], reference["folds"], strict=True):
        if candidate["fold"] != baseline["fold"]:
            raise ValueError("Paired E005c baseline folds are not aligned")
        deltas.append({"fold": candidate["fold"], "learned_macro_f1": candidate["macro_f1"],
            "baseline_macro_f1": baseline["macro_f1"],
            "difference_percentage_points": 100 * (candidate["macro_f1"] - baseline["macro_f1"])})
    values = np.asarray([row["difference_percentage_points"] for row in deltas])
    return {"folds": deltas, "mean_difference_percentage_points": float(values.mean()),
        "sd_difference_percentage_points": float(values.std(ddof=1))}


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Use a fresh E005c learned-fusion output directory: {args.output}")
    manifest, arm_rows, heads = late._load_features(args.features_dir.resolve())
    plan_path = args.fold_reference / "fold-plan.json"
    plan, folds = late._folds(plan_path, arm_rows["g-rgb"])
    prior = json.loads(args.reference_summary.read_text())
    if (prior.get("status") != "complete" or prior.get("experiment") != "E005c-euro-pvi-late-fusion"
            or prior.get("fold_plan_sha256") != checksum(plan_path)):
        raise ValueError("E005c baseline summary does not match the saved feature/fold-plan lineage")
    for baseline in ("g-rgb", "equal-probability-late-fusion"):
        if baseline not in prior.get("conditions", {}) or "100" not in prior["conditions"][baseline]:
            raise ValueError(f"E005c baseline summary lacks {baseline} 100-track results")

    rows = _combined_rows(arm_rows["g-rgb"], arm_rows["g-utonia"])
    output = args.output.resolve()
    output.mkdir(parents=True)
    manifest = manifest | {"_path": str(args.features_dir.resolve() / "manifest.json"),
        "_sha256": checksum(args.features_dir / "manifest.json"),
        "_fold_plan_sha256": checksum(plan_path)}
    _write(output / "status.json", {"status": "incomplete", "experiment": "E005c-learned-late-fusion",
        "held_out_tests": False})
    _write(output / "fold-plan.json", plan)
    try:
        _write(output / "step-zero-check.json", _step_zero_check(rows, heads["g-rgb"], torch.device("cpu")))
        fold_rows = []
        for fold in folds:
            fold_rows.append(_fit_fold(output, fold, rows, heads["g-rgb"], manifest))
            print(f"E005c learned late fusion fold {fold['evaluation_fold']}: fit complete", flush=True)
        learned = _summaries(fold_rows)
        comparisons = {}
        for baseline in ("g-rgb", "equal-probability-late-fusion"):
            comparisons[baseline] = {}
            for label_set in ("four_state", "binary"):
                existing = prior["conditions"][baseline]["100"][label_set]
                comparisons[baseline][label_set] = {
                    "baseline_pooled_macro_f1": existing["pooled_oof"]["macro_f1"],
                    "baseline_fold_mean_sd": existing["fold_mean_sd"]["macro_f1"],
                    "paired_macro_f1_difference": _paired_differences(learned[label_set], existing)}
        report = {"status": "complete", "experiment": "E005c-learned-late-fusion",
            "kind": "jointly learned linear late fusion on saved E005c embeddings",
            "source": "road-waymo", "target": "euro-pvi", "feature_manifest": manifest,
            "fold_plan": str(plan_path.resolve()), "fold_plan_sha256": checksum(plan_path),
            "reference_summary": str(args.reference_summary.resolve()),
            "reference_summary_sha256": checksum(args.reference_summary),
            "fit_budget_tracks": 100, "folds": 5, "validation_tracks_per_fold": 200,
            "assessment_tracks_per_fold": 200, "error_target": ERROR_TARGET,
            "architecture": "Linear(256, 4), RGB features first and LiDAR second",
            "initialization": "g-rgb head weights and bias, with zero weights for LiDAR features",
            "step_zero_check": json.loads((output / "step-zero-check.json").read_text()),
            "protocol": {"selection": "four-state track-weighted validation macro-F1, CE tie-break; update 0 eligible",
                "cutoff": "5% observed error selected per fold on validation, separately for four-state and binary labels",
                "error_at_60pct": "retrospective fold-specific 60% coverage thresholds; pooled by accepted track weight",
                "held_out_tests": False},
            "conditions": {"learned-late-fusion": {"100": learned}},
            "comparisons": comparisons,
            "fits": [{key: value for key, value in row.items() if key not in ("development", "assessment")}
                     for row in fold_rows],
            "output": str(output), "held_out_tests": False}
        _write(output / "summary.json", report)
        _write(output / "status.json", {"status": "complete", "experiment": report["experiment"],
            "fits": 5, "summary": str((output / "summary.json").resolve()), "held_out_tests": False})
        return report
    except BaseException as error:
        _write(output / "status.json", {"status": "failed", "experiment": "E005c-learned-late-fusion",
            "failure": {"type": type(error).__name__, "message": str(error)}, "held_out_tests": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--fold-reference", type=Path, default=FOLD_REFERENCE)
    parser.add_argument("--reference-summary", type=Path, default=REFERENCE_SUMMARY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
