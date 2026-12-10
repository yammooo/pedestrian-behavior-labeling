#!/usr/bin/env python3
"""Compare E005 framewise MLP runs with saved BiLSTM controls."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import load_predictions, prediction_metrics
from pedestrian_behavior.experiments import e004a_analysis, e004a_run, e005_cache, e006c_head
from pedestrian_behavior.models.e005 import build_model
from pedestrian_behavior.training import seed_run


ROAD_CONTROL = Path("outputs/experiments/E005/runs/road-ce-e11-s0-20261127-144813")
LOKI_CONTROL = Path("outputs/experiments/E005/runs/loki-ce-e8-s0-paper-min-ce-20261208")
FOLD_PLAN = Path("outputs/experiments/E006c/paper-min-ce-inputs-20261208/fold-plan.json")
ROAD_REFERENCE = Path("outputs/experiments/E006c/paper-min-ce-20261208/euro-pvi")
E005D_EXPERIMENT = "E005d-framewise-mlp"


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _resolve(path, base):
    value = Path(path)
    if value.is_file():
        return value
    candidate = base / value
    if candidate.is_file():
        return candidate
    # Aalto manifests commonly hold absolute paths from the other checkout.
    parts = value.parts
    if "outputs" in parts:
        candidate = base / Path(*parts[parts.index("outputs"):])
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(value)


def _paper_paths(reference):
    reference = Path(reference).resolve()
    if reference.name == "euro-pvi":
        euro_dir, paper_root = reference, reference.parent
    elif (reference / "euro-pvi").is_dir():
        paper_root, euro_dir = reference, reference / "euro-pvi"
    else:
        raise FileNotFoundError(f"Expected the E006c paper-min-CE root or euro-pvi directory: {reference}")
    manifest_path = paper_root / "extraction" / "manifest.json"
    summary_path = euro_dir / "summary.json"
    if not manifest_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("E006c reference is missing its extraction manifest or summary")
    return paper_root, euro_dir, manifest_path, summary_path


def _read_reference(args):
    paper_root, euro_dir, manifest_path, summary_path = _paper_paths(args.road_euro_reference)
    manifest = json.loads(manifest_path.read_text())
    summary = json.loads(summary_path.read_text())
    if (manifest.get("status") != "complete"
            or manifest.get("experiment") != "E006c-paper-min-ce"
            or manifest.get("audit_sha256") != e006c_head.AUDIT_SHA256
            or manifest.get("held_out_tests") is not False
            or summary.get("status") != "complete"
            or summary.get("kind") != "paper minimum-CE five-fold comparison"):
        raise ValueError("E006c paper-min-CE reference is incomplete or has different lineage")
    recorded_plan = _resolve(summary["inputs"]["fold_plan"], paper_root.parent)
    if checksum(recorded_plan) != checksum(args.fold_plan):
        raise ValueError("Requested fold plan differs from the E006c paper-min-CE run")
    return paper_root, euro_dir, manifest, summary


def _same_population(reference, candidate, context):
    left = {row["locator"]: row for row in reference}
    right = {row["locator"]: row for row in candidate}
    if len(left) != len(reference) or left.keys() != right.keys():
        raise ValueError(f"Prediction populations differ: {context}")
    for locator, row in left.items():
        other = right[locator]
        for field in ("group", "archive", "sequence"):
            if field in row and field in other and row[field] != other[field]:
                raise ValueError(f"{field} differs at {locator}: {context}")
        if (row.get("frame_indices") is not None and other.get("frame_indices") is not None
                and row["frame_indices"] != other["frame_indices"]):
            raise ValueError(f"Frame indices differ at {locator}: {context}")
        if (not np.array_equal(row["targets"], other["targets"])
                or not np.array_equal(row["gt_valid"], other["gt_valid"])):
            raise ValueError(f"Frame population or labels differ at {locator}: {context}")


def _load_predictions(path):
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        if {"offsets", "locators", "logits", "targets", "gt_valid"} <= set(archive.files):
            offsets = archive["offsets"].astype(np.int64, copy=True)
            locators = archive["locators"].astype(str, copy=True)
            logits = archive["logits"].copy()
            targets = archive["targets"].copy()
            gt_valid = archive["gt_valid"].astype(bool, copy=True)
            if (offsets.shape != (len(locators) + 1,) or offsets[0] != 0
                    or offsets[-1] != len(logits) or len(targets) != len(logits)
                    or len(gt_valid) != len(logits) or (np.diff(offsets) <= 0).any()):
                raise ValueError(f"Invalid compact prediction archive: {path}")
            rows = []
            for i, locator in enumerate(locators):
                try:
                    identity = json.loads(locator)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Compact prediction locator is not JSON: {locator}") from error
                group = identity.get("clip", identity.get("scenario"))
                if not isinstance(group, str) or not group:
                    raise ValueError(f"Compact prediction locator lacks a group identity: {locator}")
                rows.append({"locator": locator, "group": group,
                "logits": logits[offsets[i]:offsets[i + 1]],
                "targets": targets[offsets[i]:offsets[i + 1]],
                "gt_valid": gt_valid[offsets[i]:offsets[i + 1]]})
            return rows
    return load_predictions(path)


def _validate_run(run_dir, source, *, framewise):
    run_dir = Path(run_dir).resolve()
    status = json.loads((run_dir / "status.json").read_text())
    config = json.loads((run_dir / "config.json").read_text())
    provenance = json.loads((run_dir / "provenance.json").read_text())
    expected_temporal = "framewise-mlp" if framewise else None
    architecture = config.get("architecture", config.get("variant"))
    expected_architecture = "framewise-mlp" if framewise else "bilstm-96"
    if (status.get("status") != "complete" or status.get("kind") == "gpu-smoke"
            or config.get("experiment") != "E005" or config.get("source") != source
            or config.get("arm") != "g-rgb-utonia" or architecture != expected_architecture
            or config.get("kind") != "exploratory-source-validation"
            or config.get("settings", {}).get("seed") != 0
            or config.get("held_out_tests") is not False or config.get("smoke_limits") is not None
            or (framewise and config.get("post_training_evaluation_checkpoint") != "best-ce.pt")
            or (config.get("profile", {}).get("temporal") if isinstance(config.get("profile"), dict) else None)
            != expected_temporal):
        raise ValueError(f"Unexpected or incomplete E005 run: {run_dir}")
    checkpoint_path = run_dir / "best-ce.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    selection = checkpoint.get("selection", {})
    validation = checkpoint.get("validation", {})
    if (checkpoint.get("checkpoint") != "best-ce"
            or checkpoint.get("epoch") != selection.get("epoch")
            or not isinstance(checkpoint.get("model_state"), dict)
            or json.loads(json.dumps(checkpoint.get("config"))) != config
            or json.loads(json.dumps(checkpoint.get("normalization")))
            != json.loads(json.dumps(provenance.get("source_statistics")))
            or "track_weighted" not in validation or "track_ce" not in validation):
        raise ValueError(f"E005 best-CE checkpoint metadata differs from its run: {run_dir}")
    history = json.loads((run_dir / "history.json").read_text())
    history_row = next((row for row in history if row.get("epoch") == checkpoint["epoch"]), None)
    if (history_row is None
            or not np.allclose([history_row["validation_f1"], history_row["validation_ce"]],
                               [validation["track_weighted"]["macro_f1"], validation["track_ce"]],
                               rtol=1e-7, atol=1e-7)):
        raise ValueError(f"E005 best-CE selection differs from run history: {run_dir}")
    prediction_dir = run_dir / "best-ce-validation"
    predictions_path = prediction_dir / "predictions.npz"
    metrics_path = prediction_dir / "metrics.json"
    if not predictions_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(f"Missing best-CE validation predictions in {prediction_dir}")
    predictions = _load_predictions(predictions_path)
    saved_metrics = json.loads(metrics_path.read_text())
    return {"run": str(run_dir), "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checksum(checkpoint_path), "checkpoint": checkpoint,
        "source": source, "temporal": expected_temporal or "bilstm-96",
        "predictions_path": str(predictions_path), "predictions_sha256": checksum(predictions_path),
        "predictions": predictions, "saved_metrics": saved_metrics}


def _control_from_manifest(run_dir, source, key, manifest, manifest_path, outputs_root):
    entry = manifest.get("source_validation", {}).get(key)
    if not isinstance(entry, dict) or entry.get("source") != source or entry.get("selection") not in (
            "minimum-source-validation-ce", "epoch8-min-ce-replay"):
        raise ValueError(f"E006c manifest is missing its selected {source} CE control: {key}")
    checkpoint_path = _resolve(entry["checkpoint_path"], outputs_root)
    run_dir = Path(run_dir).resolve()
    if (checkpoint_path.parent.resolve() != run_dir
            or checksum(checkpoint_path) != entry.get("checkpoint_sha256")):
        raise ValueError(f"Pinned E005 control checkpoint differs from E006c evidence: {key}")
    config = json.loads((run_dir / "config.json").read_text())
    status = json.loads((run_dir / "status.json").read_text())
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    architecture = config.get("architecture", config.get("variant"))
    if (status.get("status") != "complete" or config.get("source") != source
            or config.get("arm") != "g-rgb-utonia"
            or architecture != "bilstm-96"
            or config.get("held_out_tests") is not False
            or checkpoint.get("epoch") != entry.get("epoch")
            or json.loads(json.dumps(checkpoint.get("config"))) != config
            or checksum(checkpoint_path) != entry.get("checkpoint_sha256")):
        raise ValueError(f"Unexpected BiLSTM control lineage: {key}")
    prediction_path = _resolve(entry["predictions"], manifest_path.parent.parent)
    if checksum(prediction_path) != entry.get("predictions_sha256"):
        raise ValueError(f"Saved control validation predictions changed: {key}")
    predictions = _load_predictions(prediction_path)
    return {"run": str(run_dir), "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": entry["checkpoint_sha256"], "checkpoint": checkpoint,
        "source": source, "temporal": "bilstm-96", "predictions_path": str(prediction_path),
        "predictions_sha256": entry["predictions_sha256"], "predictions": predictions,
        "manifest_entry": entry}


def _binary_rows(rows):
    result = []
    for row in rows:
        logits = np.asarray(row["logits"], dtype=np.float64)
        shifted = logits - logits.max(axis=1, keepdims=True)
        probability = np.exp(shifted)
        probability /= probability.sum(axis=1, keepdims=True)
        not_crossing, crossing = probability[:, :3].sum(axis=1), probability[:, 3]
        binary_logits = np.column_stack((np.log(np.maximum(not_crossing, np.finfo(float).tiny)),
                                         np.log(np.maximum(crossing, np.finfo(float).tiny))))
        result.append(row | {"logits": binary_logits.astype(np.float32),
                             "targets": (np.asarray(row["targets"]) == 3).astype(np.int64)})
    return result


def _curve_rows(rows, *, binary):
    if not binary:
        return rows
    result = []
    for row in _binary_rows(rows):
        logits = np.full((len(row["targets"]), 4), -1000., dtype=np.float64)
        logits[:, :2] = row["logits"]
        result.append(row | {"logits": logits})
    return result


def _metric_summary(rows, *, binary):
    scored = _binary_rows(rows) if binary else rows
    metrics = prediction_metrics(scored, 2 if binary else 4)
    return {"macro_f1": float(metrics["track_weighted"]["macro_f1"]),
            "track_ce": float(metrics["track_ce"]),
            "tracks": metrics["denominators"]["tracks"],
            "gt_timesteps": metrics["denominators"]["gt_frames"]}


def _check_run_metrics(record):
    rows = record["predictions"]
    if not rows or len({row["locator"] for row in rows}) != len(rows):
        raise ValueError(f"Validation predictions are empty or duplicate in {record['run']}")
    four = _metric_summary(rows, binary=False)
    binary = _metric_summary(rows, binary=True)
    checkpoint = record["checkpoint"]
    expected = checkpoint["validation"]
    if (not np.isclose(four["macro_f1"], expected["track_weighted"]["macro_f1"], rtol=2e-6, atol=2e-6)
            or not np.isclose(four["track_ce"], expected["track_ce"], rtol=2e-6, atol=2e-6)):
        raise ValueError(f"Best-CE validation predictions do not match checkpoint metrics: {record['run']}")
    record["source_validation"] = {"four_state": four, "binary": binary}
    if "saved_metrics" in record:
        saved = record["saved_metrics"]
        primary = saved.get("primary", saved)
        track = primary.get("track_weighted", {})
        if track and not np.isclose(track.get("macro_f1", np.nan), four["macro_f1"], rtol=2e-6, atol=2e-6):
            raise ValueError(f"Saved source validation metrics differ from predictions: {record['run']}")
    return record


def _validate_plan(path, rows):
    plan = json.loads(Path(path).read_text())
    folds = plan.get("folds", [])
    groups = {row["group"] for row in rows}
    locators = {row["locator"] for row in rows}
    if (plan.get("experiment") != "E006c" or plan.get("fit_seed") != 0
            or plan.get("timestamp_grouped") is not True or len(folds) != 5
            or [row.get("evaluation_fold") for row in folds] != list(range(5))):
        raise ValueError("Expected the saved E006c five-fold plan")
    eval_group_sets = []
    for index, fold in enumerate(folds):
        fit_groups = set(fold["fit_groups"])
        validation_groups = set(fold["validation_groups"])
        evaluation_groups = set(fold["evaluation_groups"])
        if (fit_groups & validation_groups or fit_groups & evaluation_groups
                or validation_groups & evaluation_groups
                or fit_groups | validation_groups | evaluation_groups != groups
                or len(fold.get("fit_track_locators", [])) != 100
                or not set(fold["fit_track_locators"]) <= locators):
            raise ValueError(f"Invalid group partition or fit sample in E006c fold {index}")
        evaluation = [row for row in rows if row["group"] in evaluation_groups]
        validation = [row for row in rows if row["group"] in validation_groups]
        fitting = [row for row in rows if row["group"] in fit_groups]
        if (len(evaluation), len(validation), len(fitting)) != (200, 200, 600):
            raise ValueError(f"Unexpected 600/200/200 populations in E006c fold {index}")
        eval_group_sets.append(evaluation_groups)
    if (set.union(*eval_group_sets) != groups
            or any(left & right for i, left in enumerate(eval_group_sets)
                   for right in eval_group_sets[i + 1:])):
        raise ValueError("E006c evaluation folds do not partition the 1,000-track population")
    return plan, folds


def _fixed_coverage(rows, *, binary, target=0.60):
    population = e004a_analysis._population(_curve_rows(rows, binary=binary))
    curve = e004a_analysis._curve(population)
    index = min(int(np.searchsorted(curve["coverage"], target)), len(curve["coverage"]) - 1)
    threshold = float(curve["threshold"][index])
    mass = e004a_analysis._metrics(population, population["scores"] >= threshold)
    return {"target_coverage": target, "actual_coverage": mass["coverage"], "error": mass["error"],
            "total_weight": mass["total_mass"], "accepted_weight": mass["accepted_mass"],
            "incorrect_weight": mass["error_mass"], "threshold": threshold,
            "labeled_frames": mass["total_frames"], "accepted_frames": mass["accepted_frames"]}


def _aggregate_folds(folds):
    total = sum(row["total_weight"] for row in folds)
    accepted = sum(row["accepted_weight"] for row in folds)
    errors = sum(row["incorrect_weight"] for row in folds)
    fold_errors = [row["error"] for row in folds if row["error"] is not None]
    return {"folds": folds, "pooled": {"total_weight": total, "accepted_weight": accepted,
            "incorrect_weight": errors, "coverage": accepted / total if total else None,
            "error": errors / accepted if accepted else None,
            "fold_error_mean": float(np.mean(fold_errors)) if fold_errors else None,
            "fold_error_sd": float(np.std(fold_errors, ddof=1)) if len(fold_errors) > 1 else None}}


def _load_road_reference(euro_dir, summary, mlp_rows, folds):
    control = {"four_state": [], "binary": []}
    all_rows = []
    for index in range(5):
        fit_dir = euro_dir / "road-full-e11" / f"fold-{index:02d}" / f"budget-0000-draw-{index:02d}"
        path = fit_dir / "assessment-predictions.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        rows = _load_predictions(path)
        if len(rows) != 200 or len({row["locator"] for row in rows}) != 200:
            raise ValueError(f"Saved ROAD fold {index} must have 200 unique assessment tracks")
        expected_groups = set(folds[index]["evaluation_groups"])
        candidate = [row for row in mlp_rows if row["group"] in expected_groups]
        if {row["group"] for row in rows} != expected_groups:
            raise ValueError(f"Saved ROAD fold {index} groups differ from the E006c plan")
        _same_population(candidate, rows, f"ROAD fold {index}")
        all_rows.extend(rows)
        for label, binary in (("four_state", False), ("binary", True)):
            item = _fixed_coverage(rows, binary=binary)
            expected = summary["summary"]["road-full-e11"]["0"][label]["folds"][index]["assessment_error_at_60"]
            if (not np.isclose(item["error"], expected["error"], rtol=2e-6, atol=2e-6)
                    or not np.isclose(item["actual_coverage"], expected["coverage"], rtol=2e-6, atol=2e-6)):
                raise ValueError(f"Saved ROAD fold {index} predictions differ from the E006c metric summary")
            control[label].append({"fold": index, **item})
    if len(all_rows) != 1000 or len({row["locator"] for row in all_rows}) != 1000:
        raise ValueError("Saved ROAD zero-fit assessment predictions must cover 1,000 unique tracks")
    _same_population(mlp_rows, all_rows, "ROAD MLP versus saved ROAD BiLSTM Euro population")
    return {label: _aggregate_folds(rows) for label, rows in control.items()}, all_rows


def _run(args):
    if args.output.exists():
        raise FileExistsError(f"Use a fresh E005d evaluation directory: {args.output}")
    if args.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("E005d ROAD Euro-PVI inference requires CUDA")
    if not torch.cuda.is_available():
        raise RuntimeError("E005d encoder extraction requires CUDA")
    paper_root, euro_dir, manifest, summary = _read_reference(args)
    output = args.output.resolve()
    output.mkdir(parents=True)
    _write(output / "status.json", {"status": "incomplete", "experiment": E005D_EXPERIMENT,
        "held_out_tests": False})
    torch.set_num_threads(2)
    seed_run(0)
    _, calibration_groups, _, _, assessment_groups = e006c_head._check_audit(args.audit, args.dataset)
    _, _, probe, tiny_path, _ = e006c_head._load_models(
        args.outputs_root, args.e006b_run, args.device, sources=())

    road_mlp = _check_run_metrics(_validate_run(args.road_mlp_run, "road-waymo", framewise=True))
    loki_mlp = _check_run_metrics(_validate_run(args.loki_mlp_run, "loki", framewise=True))
    road_control = _check_run_metrics(_control_from_manifest(args.road_bilstm_run, "road-waymo",
        "road-full-e11", manifest, paper_root / "extraction" / "manifest.json", args.outputs_root))
    loki_control = _check_run_metrics(_control_from_manifest(args.loki_bilstm_run, "loki",
        "loki-full-e8", manifest, paper_root / "extraction" / "manifest.json", args.outputs_root))
    _same_population(road_mlp["predictions"], road_control["predictions"], "ROAD source validation")
    _same_population(loki_mlp["predictions"], loki_control["predictions"], "LOKI source validation")

    model = build_model(road_mlp["checkpoint"]["config"]["arm"],
                        road_mlp["checkpoint"]["config"]["profile"]).to(args.device).eval()
    model.load_state_dict(road_mlp["checkpoint"]["model_state"], strict=True)
    model_rows = {"road-mlp": {"model": model, "normalization": road_mlp["checkpoint"]["normalization"]}}
    extracted, tiny_sweeps = e006c_head._extract(args, calibration_groups, assessment_groups,
        model_rows, probe, tiny_path, capture=_capture_logits)
    euro_rows = extracted["road-mlp"]["calibration"] + extracted["road-mlp"]["assessment"]
    euro_rows.sort(key=lambda row: row["locator"])
    if len(euro_rows) != 1000 or len({row["locator"] for row in euro_rows}) != 1000:
        raise ValueError(f"ROAD framewise MLP must cover all 1,000 Euro-PVI tracks, got {len(euro_rows)}")

    plan, plan_folds = _validate_plan(args.fold_plan, euro_rows)
    road_reference, road_rows = _load_road_reference(euro_dir, summary, euro_rows, plan_folds)
    _same_population(euro_rows, road_rows, "ROAD MLP and ROAD BiLSTM assessment")
    euro_prediction_path = output / "road-framewise-mlp-euro-predictions.npz"
    e004a_run._save_predictions(euro_prediction_path, euro_rows)
    mlp_euro = {label: [] for label in ("four_state", "binary")}
    for index, fold in enumerate(plan_folds):
        groups = set(fold["evaluation_groups"])
        fold_rows = [row for row in euro_rows if row["group"] in groups]
        if len(fold_rows) != 200:
            raise ValueError(f"ROAD MLP fold {index} has {len(fold_rows)} assessment tracks")
        for label, binary in (("four_state", False), ("binary", True)):
            mlp_euro[label].append({"fold": index, **_fixed_coverage(fold_rows, binary=binary)})

    try:
        for label, binary in (("four_state", False), ("binary", True)):
            mlp_euro[label] = _aggregate_folds(mlp_euro[label])
        source_rows = []
        for record in (road_mlp, road_control, loki_mlp, loki_control):
            for label in ("four_state", "binary"):
                metrics = record["source_validation"][label]
                source_rows.append({"source": record["source"], "temporal": record["temporal"],
                    "label_set": label, **metrics, "checkpoint_sha256": record["checkpoint_sha256"]})
        with (output / "source-validation.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("source", "temporal", "label_set", "macro_f1",
                "track_ce", "tracks", "gt_timesteps", "checkpoint_sha256"))
            writer.writeheader()
            writer.writerows(source_rows)
        euro_rows_out = []
        for label in ("four_state", "binary"):
            for model_name, result in (("ROAD-framewise-MLP", mlp_euro[label]),
                                       ("ROAD-BiLSTM-e11", road_reference[label])):
                pooled = result["pooled"]
                for fold in result["folds"]:
                    euro_rows_out.append({"model": model_name, "label_set": label,
                        "fold": fold["fold"], "target_coverage": fold["target_coverage"],
                        "actual_coverage": fold["actual_coverage"], "error": fold["error"],
                        "total_weight": fold["total_weight"], "accepted_weight": fold["accepted_weight"],
                        "incorrect_weight": fold["incorrect_weight"], "threshold": fold["threshold"],
                        "pooled_error": pooled["error"], "pooled_coverage": pooled["coverage"]})
        with (output / "road-euro-pvi-zero-fit.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(euro_rows_out[0]))
            writer.writeheader()
            writer.writerows(euro_rows_out)
        report = {"status": "complete", "experiment": E005D_EXPERIMENT,
            "kind": "framewise MLP versus full BiLSTM minimum-CE replay",
            "held_out_tests": False,
            "protocol": {"source_validation": "best-CE checkpoint, track-weighted macro-F1",
                "euro_pvi": "ROAD only; exact saved E006c five-fold plan; zero fitting; per-fold 60% track-weighted coverage with score ties retained; pooled accepted/error mass",
                "binary": "crossing versus non-crossing; collapse four-state probabilities before scoring",
                "target_fitting_tracks": 0},
            "inputs": {"road_mlp_run": str(road_mlp["run"]), "loki_mlp_run": str(loki_mlp["run"]),
                "road_bilstm_run": str(road_control["run"]), "loki_bilstm_run": str(loki_control["run"]),
                "fold_plan": str(Path(args.fold_plan).resolve()),
                "road_euro_reference": str(euro_dir.resolve()), "audit_sha256": checksum(args.audit),
                "source_validation_predictions": {
                    record["source"] + "-" + record["temporal"]: {
                        "path": record["predictions_path"], "sha256": record["predictions_sha256"],
                        "checkpoint_sha256": record["checkpoint_sha256"]}
                    for record in (road_mlp, road_control, loki_mlp, loki_control)}},
            "source_validation": {"rows": source_rows},
            "road_euro_pvi": {"four_state": {"framewise_mlp": mlp_euro["four_state"],
                    "bilstm_e11": road_reference["four_state"]},
                "binary": {"framewise_mlp": mlp_euro["binary"],
                    "bilstm_e11": road_reference["binary"]}},
            "euro_mlp_tracks": len(euro_rows), "euro_mlp_gt_timesteps": int(sum(row["gt_valid"].sum() for row in euro_rows)),
            "tiny_encoder_sweeps": int(tiny_sweeps),
            "euro_predictions": {"path": str(euro_prediction_path.resolve()),
                "sha256": checksum(euro_prediction_path)},
            "summary_csv": str((output / "source-validation.csv").resolve()),
            "euro_csv": str((output / "road-euro-pvi-zero-fit.csv").resolve())}
        _write(output / "summary.json", report)
        _write(output / "status.json", {"status": "complete", "experiment": E005D_EXPERIMENT,
            "held_out_tests": False, "summary": str((output / "summary.json").resolve())})
    except BaseException as error:
        _write(output / "status.json", {"status": "failed", "experiment": E005D_EXPERIMENT,
            "held_out_tests": False, "failure": {"type": type(error).__name__, "message": str(error)}})
        raise


def _capture_logits(model, samples):
    batch = e005_cache.collate_e005(samples)
    with torch.inference_mode():
        logits = model(batch)
    rows = []
    for index, sample in enumerate(samples):
        length = len(sample["targets"])
        metadata = sample["prediction_metadata"]
        rows.append({"logits": logits[index, :length].detach().cpu().numpy().astype(np.float32, copy=True),
            "targets": sample["targets"].numpy().astype(np.int64, copy=True),
            "gt_valid": sample["gt_valid"].numpy().astype(bool, copy=True),
            "locator": sample["locator"], "archive": sample["archive"],
            "group": metadata["capture_group"], "sequence": metadata["sequence"],
            "frame_indices": list(metadata["frame_indices"]),
            "source_flags": {key: value.copy() for key, value in metadata["source_flags"].items()}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--road-mlp-run", type=Path, required=True)
    parser.add_argument("--loki-mlp-run", type=Path, required=True)
    parser.add_argument("--road-bilstm-run", type=Path, default=ROAD_CONTROL)
    parser.add_argument("--loki-bilstm-run", type=Path, default=LOKI_CONTROL)
    parser.add_argument("--road-euro-reference", type=Path, default=ROAD_REFERENCE)
    parser.add_argument("--fold-plan", type=Path, default=FOLD_PLAN)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--dataset", type=Path, default=e006c_head.DATASET)
    parser.add_argument("--audit", type=Path, default=e006c_head.AUDIT)
    parser.add_argument("--e006b-run", type=Path, default=e006c_head.E006B_RUN)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    try:
        _run(args)
    except BaseException as error:
        output = args.output.resolve()
        status_path = output / "status.json"
        if status_path.is_file():
            try:
                status = json.loads(status_path.read_text())
            except json.JSONDecodeError:
                status = {}
            if status.get("status") == "incomplete":
                _write(status_path, {"status": "failed", "experiment": E005D_EXPERIMENT,
                    "held_out_tests": False,
                    "failure": {"type": type(error).__name__, "message": str(error)}})
        raise


if __name__ == "__main__":
    main()
