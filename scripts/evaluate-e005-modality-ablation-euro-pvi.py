#!/usr/bin/env python3
"""Evaluate E005 modality checkpoints on the frozen Euro-PVI comparison."""

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import load_predictions, prediction_metrics
from pedestrian_behavior.experiments import e003b_run, e004a_analysis, e004a_run, e005_run, e006c_head
from pedestrian_behavior.models.e005 import build_model
from pedestrian_behavior.training import seed_run


PLAN_SHA256 = "556d549ea3fa45692974078e8a14ab8b922d553f45339d30bd31105aaa0f2de1"
SOURCES = ("road-waymo", "loki")
ARMS = ("g", "g-rgb", "g-utonia")
FIT_BUDGET, DRAWS, ERROR_TARGET = 100, tuple(range(5)), .05
REFERENCE_RUN = Path("outputs/experiments/E006c/runs/euro-pvi-head-adaptation-20261123-133549")
LOKI_RUN = Path("outputs/experiments/E006c/runs/euro-pvi-loki-head-adaptation-20261123-143333")
ROAD_CE_RUN = Path("outputs/experiments/E006c/runs/euro-pvi-road-ce-e11-20261127-144813")
JOINT_CE_RUN = Path("outputs/experiments/E007a/runs/euro-pvi-plain-ce-e6-20261127-093120")
LOKI_FULL_RUN = "loki-g-rgb-utonia-s0-20261118-074440"


def _load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


e007a_head = _load_script("e007a_head_helpers", "run-e007a-head.py")


def _canonical(value):
    return json.loads(json.dumps(value))


def _lineage(config, encoders):
    caches = config.get("caches") if config.get("source") == "joint" else {
        config.get("source"): config.get("cache", {})}
    expected_sources = {"road-waymo", "loki"} if config.get("source") == "joint" else {config.get("source")}
    if set(caches) != expected_sources:
        raise ValueError("E005 source cache lineage does not match the training source")
    for cache in caches.values():
        provenance = cache.get("provenance", {})
        if (provenance.get("DINO", {}).get("checkpoint_sha256") != encoders["dino"]
                or provenance.get("Tiny-Utonia", {}).get("checkpoint_sha256") != encoders["tiny_utonia"]):
            raise ValueError("E005 source cache used different frozen spatial encoders")


def _validation(checkpoint):
    metrics = checkpoint.get("validation")
    if not isinstance(metrics, dict) or "track_weighted" not in metrics or "track_ce" not in metrics:
        raise ValueError("Source checkpoint lacks its own validation metrics")
    result = {"macro_f1": float(metrics["track_weighted"]["macro_f1"]),
              "track_ce": float(metrics["track_ce"])}
    result["per_source_macro_f1"] = {key.removeprefix("val/").removesuffix("/macro_f1"): float(value)
        for key, value in metrics.items() if key.startswith("val/") and key.endswith("/macro_f1")}
    if not np.isfinite([result["macro_f1"], result["track_ce"]]).all():
        raise ValueError("Nonfinite source-validation metrics")
    return result


def _validate_checkpoint(path, run_dir, source, arm, selection, encoders):
    status = json.loads((run_dir / "status.json").read_text())
    config = json.loads((run_dir / "config.json").read_text())
    provenance = json.loads((run_dir / "provenance.json").read_text())
    if (status.get("status") != "complete" or status.get("kind") == "gpu-smoke"
            or config.get("experiment") != "E005" or config.get("source") != source
            or config.get("arm") != arm or config.get("configuration") != arm
            or config.get("variant") != "bilstm-96" or config.get("settings", {}).get("seed") != 0
            or config.get("smoke_limits") is not None or config.get("held_out_tests") is not False
            or config.get("kind") != "exploratory-source-validation"
            or _canonical(config.get("settings")) != _canonical(e005_run.SETTINGS)):
        raise ValueError(f"Incomplete or mismatched E005 source run: {run_dir}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    digest = checksum(path)
    if (_canonical(checkpoint.get("config")) != config
            or _canonical(checkpoint.get("normalization")) != _canonical(provenance.get("source_statistics"))
            or not isinstance(checkpoint.get("model_state"), dict)
            or checkpoint.get("epoch", 0) < 1):
        raise ValueError(f"E005 {selection} checkpoint metadata differs from its completed run")
    if selection == "best-f1":
        if checkpoint.get("epoch") != checkpoint.get("selection", {}).get("epoch"):
            raise ValueError("E005 best.pt is not the selected source-validation F1 checkpoint")
    elif (checkpoint.get("checkpoint") != "best-ce"
          or checkpoint.get("selection", {}).get("epoch") != checkpoint.get("epoch")):
        raise ValueError("E005 best-ce.pt is not the selected minimum-source-CE checkpoint")
    history = json.loads((run_dir / "history.json").read_text())
    history_row = next((row for row in history if row.get("epoch") == checkpoint["epoch"]), None)
    validation = _validation(checkpoint)
    if history_row is None or not np.allclose(
            [history_row["validation_f1"], history_row["validation_ce"]],
            [validation["macro_f1"], validation["track_ce"]], rtol=1e-7, atol=1e-7):
        raise ValueError("E005 checkpoint validation metrics differ from its saved history")
    _lineage(config, encoders)
    return {"path": str(path.resolve()), "run": str(run_dir.resolve()), "source": source,
        "arm": arm, "selection": selection, "sha256": digest,
        "source_validation": validation, "checkpoint": checkpoint, "config": config}


def _load_new_checkpoints(training_root, encoders):
    records, unique = [], {}
    for source in SOURCES:
        for arm in ARMS:
            run_dir = training_root / f"{source}-{arm}-s0"
            for selection, filename in (("best-f1", "best.pt"), ("best-ce", "best-ce.pt")):
                path = run_dir / filename
                record = _validate_checkpoint(path, run_dir, source, arm, selection, encoders)
                key = f"{source}-{arm}-{selection}"
                record["key"] = key
                records.append(record)
                unique.setdefault(record["sha256"], record)
                record["evaluation_key"] = unique[record["sha256"]].setdefault(
                    "evaluation_key", f"{source}-{arm}-{record['sha256'][:12]}")
                unique[record["sha256"]].setdefault("aliases", []).append(key)
    return records, list(unique.values())


def _load_loki_epoch8(run_root, outputs_root, encoders, device):
    original = outputs_root / "experiments/E005/runs" / LOKI_FULL_RUN
    model_info, evidence = e007a_head._load_control(run_root, original, 8, device)
    config = model_info["config"]
    _lineage(config, encoders)
    checkpoint_path = run_root / "last.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    validation = _validation(checkpoint)
    record = {"key": "loki-g-rgb-utonia-epoch8-ce", "evaluation_key": "loki-g-rgb-utonia-epoch8-ce",
        "path": str(checkpoint_path.resolve()), "run": str(run_root.resolve()), "source": "loki",
        "arm": "g-rgb-utonia", "selection": "epoch8-min-ce-replay",
        "sha256": checksum(checkpoint_path), "source_validation": validation,
        "checkpoint": checkpoint, "config": config, "replay_evidence": evidence}
    return record


def _for_arm(sample, model):
    has_rgb, has_lidar = model.rgb is not None, model.lidar is not None
    columns = [0] + ([1] if has_rgb else []) + ([2] if has_lidar else [])
    flags = {name: value for name, value in sample["prediction_metadata"]["source_flags"].items()
             if (name == "rgb_valid" and has_rgb) or (name == "lidar_valid" and has_lidar)}
    result = sample | {"flags": sample["flags"][:, columns],
        "prediction_metadata": sample["prediction_metadata"] | {"source_flags": flags}}
    if not has_rgb:
        result.pop("rgb_frames", None)
    if not has_lidar:
        result.pop("lidar_levels", None)
    return result


def _capture_arm(model, samples):
    return e006c_head._capture(model, [_for_arm(sample, model) for sample in samples])


def _fixed_coverage(rows):
    curve = e004a_analysis._curve(e004a_analysis._population(rows))
    result = {}
    for target in (.30, .60):
        index = min(int(np.searchsorted(curve["coverage"], target)), len(curve["coverage"]) - 1)
        result[str(target)] = {key: float(curve[key][index]) for key in ("coverage", "error", "threshold")}
    return result


def _assessment_record(result):
    rows = load_predictions(Path(result["fit_dir"]) / "assessment-predictions.npz")
    result["assessment_at_fixed_coverage"] = _fixed_coverage(rows)
    return result


def _save_features(output, key, rows, audit_sha, plan_sha, checkpoint_sha):
    root, summaries = output / "features" / key, {}
    for split, name in (("training", "training"), ("development", "development"),
                        ("assessment", "assessment")):
        path = root / f"{name}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        identity = {"experiment": "E005-modality-ablation", "checkpoint": key,
            "split": split, "checkpoint_sha256": checkpoint_sha, "audit_sha256": audit_sha,
            "subset_plan_sha256": plan_sha, "representation": "post-temporal-final-layernorm-128d",
            "normalization": "checkpoint source statistics", "dtype": "float32"}
        e003b_run._save_cache(path, rows[split], identity)
        loaded = e003b_run._load_cache(path, identity)
        if ([row["locator"] for row in loaded] != [row["locator"] for row in rows[split]]
                or any(not np.array_equal(a["features"], b["features"])
                       for a, b in zip(loaded, rows[split], strict=True))):
            raise ValueError("Euro-PVI feature-cache roundtrip changed target embeddings")
        summaries[split] = {"path": str(path.resolve()), "sha256": checksum(path), "tracks": len(loaded)}
    return root, summaries


def _fit_checkpoint(output, record, split_rows, plan, plan_path, fit_device, smoke):
    key = record["evaluation_key"]
    attempt = output / key
    attempt.mkdir()
    shutil.copyfile(plan_path, attempt / "subset-plans.json")
    if checksum(plan_path) != checksum(attempt / "subset-plans.json"):
        raise ValueError("Copied E006c subset plan changed")
    feature_root = output / "features" / key
    checkpoint = record["checkpoint"]
    head = {"weight": checkpoint["model_state"]["head.weight"].numpy().copy(),
            "bias": checkpoint["model_state"]["head.bias"].numpy().copy()}
    source_rows = split_rows[key]
    manifest = {"source_checkpoint_sha256": record["sha256"],
        "normalization": _canonical(checkpoint["normalization"]),
        "source_head": {"state_sha256": e004a_run._head_digest(head["weight"], head["bias"])},
        "derived_features": {name: {"sha256": checksum(feature_root / f"{filename}.npz")}
            for name, filename in (("training", "training"), ("validation", "development"),
                                   ("assessment", "assessment"))}}
    e004a_run.shared_run.write_json(feature_root / "cache.json", manifest)
    cache = {"root": feature_root, "manifest": manifest, "head": head,
        "source_validation": e006c_head._metric_tracks(source_rows["development"] + source_rows["assessment"])}
    zero = e004a_run._evaluate_zero(attempt, cache, source_rows["development"],
        source_rows["assessment"], plan, True, "E005-modality-ablation-euro-pvi")
    zero["source"] = record["source"]
    zero["arm"] = record["arm"]
    zero["checkpoint_selection"] = record["selection"]
    _assessment_record(zero)
    results = [zero]
    plan_rows = {(int(row["budget"]), int(row["draw"])): row for row in plan["runs"]}
    budget_draws = ((1, 0),) if smoke else tuple((FIT_BUDGET, draw) for draw in DRAWS)
    for budget, draw in budget_draws:
        plan_row = plan_rows[budget, draw]
        selected = {entry["locator"] for entry in plan_row["selected_tracks"]}
        available = {row["locator"]: row for row in source_rows["training"]}
        fit_rows = sorted((available[locator] for locator in selected if locator in available),
                          key=lambda row: row["locator"])
        if len(fit_rows) != budget or {row["locator"] for row in fit_rows} != selected:
            raise ValueError(f"Saved E006c draw {draw} differs from extracted fitting tracks")
        result = e004a_run._run_one(attempt, cache, fit_rows, source_rows["development"],
            source_rows["assessment"], plan_row, plan, torch.device(fit_device), smoke, True,
            experiment="E005-modality-ablation-euro-pvi",
            run_name_prefix=f"e005-{record['source']}-{record['arm']}-{record['selection']}-head",
            source=record["source"], target="euro-pvi", wandb_enabled=False)
        result.update(source=record["source"], arm=record["arm"],
                      checkpoint_selection=record["selection"], draw=draw)
        _assessment_record(result)
        results.append(result)
        print(f"E005 Euro-PVI {key} draw {draw}: F1={result['macro_f1']:.4f}", flush=True)
    return results


def _same_tracks(left, right, label):
    a, b = {row["locator"]: row for row in left}, {row["locator"]: row for row in right}
    if len(a) != len(left) or set(a) != set(b):
        raise ValueError(f"{label} track identities differ")
    for locator, row in a.items():
        other = b[locator]
        if (row["group"] != other["group"] or row["archive"] != other["archive"]
                or not np.array_equal(row["targets"], other["targets"])
                or not np.array_equal(row["gt_valid"], other["gt_valid"])):
            raise ValueError(f"{label} labels/groups differ for {locator}")


def _result_metrics(dev_rows, assessment_rows):
    dev, assessment = e004a_analysis._population(dev_rows), e004a_analysis._population(assessment_rows)
    curve = e004a_analysis._curve(dev)
    threshold, reject_all = e004a_analysis._choose_threshold(curve, ERROR_TARGET)
    accepted = assessment["scores"] >= threshold if not reject_all else np.zeros(assessment["frame_count"], bool)
    target = e004a_analysis._metrics(assessment, accepted)
    metrics = prediction_metrics(assessment_rows, len(e004a_run.CLASSES))
    return {"assessment_macro_f1": metrics["track_weighted"]["macro_f1"],
        "assessment_track_ce": metrics["track_ce"], "coverage_at_5pct_development_error": target,
        "assessment_error_at_fixed_coverage": _fixed_coverage(assessment_rows),
        "development_threshold": threshold, "development_reject_all": reject_all}


def _historical_context(run_root, source_key, rows, plan_sha, *, source=None, selection=None):
    summary = json.loads((run_root / "summary.json").read_text())
    if (summary.get("status") != "complete" or summary.get("audit_sha256") != e006c_head.AUDIT_SHA256
            or checksum(run_root / "subset-plans.json") != plan_sha):
        raise ValueError(f"Historical E006c reference does not match the frozen split/plan: {run_root}")
    source_evidence = summary.get("source_models", {}).get(source_key)
    if source_evidence is None:
        raise ValueError(f"Historical E006c run lacks source model {source_key}")
    checkpoint_path = Path(source_evidence["checkpoint"])
    if not checkpoint_path.is_file():
        checkpoint_path = Path("outputs/experiments/E005/runs") / Path(source_evidence["run"]).name / checkpoint_path.name
    if checksum(checkpoint_path) != source_evidence["checkpoint_sha256"]:
        raise ValueError(f"Historical E006c source checkpoint SHA differs: {source_key}")
    source_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    source_validation = _validation(source_checkpoint)
    result_rows = [row for row in summary["results"] if row.get("checkpoint", row.get("source")) == source_key
                   and row.get("budget") in (0, FIT_BUDGET)]
    if len(result_rows) != 6 or {row.get("draw") for row in result_rows if row["budget"] == FIT_BUDGET} != set(DRAWS):
        raise ValueError(f"Historical E006c {source_key} lacks one zero-fit and five 100-track results")
    output = []
    for record in sorted(result_rows, key=lambda row: (-row["budget"], row.get("draw") or 0)):
        fit_dir = run_root.joinpath(*Path(record["fit_dir"]).parts[-2:])
        selected = json.loads((fit_dir / "selected-metrics.json").read_text())
        expected_draw = record.get("draw")
        expected_experiment = record.get("experiment", "E006c")
        if (selected.get("status") != "complete" or selected.get("experiment") != expected_experiment
                or selected.get("source_checkpoint_sha256") != source_evidence["checkpoint_sha256"]
                or selected.get("budget") != record["budget"] or selected.get("draw") != expected_draw
                or selected.get("held_out_tests") is not False
                or (record["budget"] and selected.get("early_checks") is not True)):
            raise ValueError(f"Historical E006c fit metadata differs from its summary: {fit_dir}")
        for name in ("development", "assessment"):
            predicted = load_predictions(fit_dir / f"{name}-predictions.npz")
            _same_tracks(predicted, rows[name], f"Historical {source_key} {name}")
        dev = load_predictions(fit_dir / "development-predictions.npz")
        assessment = load_predictions(fit_dir / "assessment-predictions.npz")
        metrics = _result_metrics(dev, assessment)
        canonical_source = source or ("road-waymo" if source_key == "road-ce-epoch11" else
                                      "joint" if source_key == "plain-ce-epoch6" else source_key)
        output.append({"source": canonical_source, "arm": "g-rgb-utonia",
            "checkpoint_selection": selection or ("historical-best-f1" if source_key not in
                ("road-ce-epoch11", "plain-ce-epoch6") else "historical-minimum-ce"),
            "source_checkpoint_sha256": source_evidence["checkpoint_sha256"],
            "source_validation": source_validation, "budget": record["budget"], "draw": expected_draw,
            "target_head_selection": selected.get("selection"), "metrics": metrics,
            "fit_dir": str(fit_dir.resolve()), "reused": True})
    return output


def _report_metrics(row, fit_result):
    if "metrics" in row:
        metric = row["metrics"]
        return {"source_validation_macro_f1": row["source_validation"]["macro_f1"],
            "assessment_macro_f1": metric["assessment_macro_f1"],
            "coverage_5pct": metric["coverage_at_5pct_development_error"]["coverage"],
            "error_5pct": metric["coverage_at_5pct_development_error"]["error"],
            "error_30pct": metric["assessment_error_at_fixed_coverage"]["0.3"]["error"],
            "error_60pct": metric["assessment_error_at_fixed_coverage"]["0.6"]["error"]}
    risk = next(item["assessment"] for item in fit_result["coverage"]["targets"]
                if item["error_target"] == ERROR_TARGET)
    return {"source_validation_macro_f1": row["source_validation"]["macro_f1"],
        "assessment_macro_f1": fit_result["macro_f1"], "coverage_5pct": risk["coverage"],
        "error_5pct": risk["error"],
        "error_30pct": fit_result["assessment_at_fixed_coverage"]["0.3"]["error"],
        "error_60pct": fit_result["assessment_at_fixed_coverage"]["0.6"]["error"]}


def _write_comparison_csv(path, new_results, historical):
    metric_names = ("assessment_macro_f1", "coverage_5pct", "error_5pct", "error_30pct", "error_60pct")
    points = []
    for result in new_results:
        for fit_result in (result["zero_fit"], *result["draws"]):
            points.append({"source": result["source"], "arm": result["arm"],
                "checkpoint_selection": result["selection"], "budget": fit_result["budget"],
                "source_validation_macro_f1": result["source_validation"]["macro_f1"],
                **_report_metrics(result, fit_result)})
    for result in historical:
        points.append({"source": result["source"], "arm": result["arm"],
            "checkpoint_selection": result["checkpoint_selection"], "budget": result["budget"],
            **_report_metrics(result, None)})
    groups = {}
    for point in points:
        key = (point["source"], point["arm"], point["checkpoint_selection"], point["budget"])
        groups.setdefault(key, []).append(point)
    columns = ("source", "arm", "checkpoint_selection", "budget", "n",
        "source_validation_macro_f1", *(f"{name}_{stat}" for name in metric_names for stat in ("mean", "sd")))
    rows = []
    for (source, arm, selection, budget), members in sorted(groups.items()):
        row = {"source": source, "arm": arm, "checkpoint_selection": selection,
               "budget": budget, "n": len(members),
               "source_validation_macro_f1": members[0]["source_validation_macro_f1"]}
        for name in metric_names:
            values = [member[name] for member in members if member[name] is not None]
            row[f"{name}_mean"] = float(np.mean(values)) if values else None
            row[f"{name}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        rows.append(row)
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _smoke_plan(rows, fit_groups, dev_groups, assessment_groups, plan_sha):
    population = {split: e004a_run._population_summary(rows[split])
                  for split in ("training", "development", "assessment")}
    fit = sorted(rows["training"], key=lambda row: row["locator"])
    if not fit:
        raise ValueError("Smoke fitting sequence contains no tracks")
    return {"experiment": "E006c", "status": "smoke", "reference_subset_plan_sha256": plan_sha,
        "fit_groups": [list(group) for group in fit_groups],
        "development_groups": [list(group) for group in dev_groups],
        "assessment_groups": [list(group) for group in assessment_groups], "population": population,
        "protocol": {"budget_tracks": [1], "draws": [0], "fit_seed": 0, "error_target": .05},
        "runs": [{"budget": 1, "draw": 0,
            "selected_tracks": [e004a_run._track_label_record(fit[0])]}]}


def run(args):
    if args.output.exists():
        raise FileExistsError(f"Use a fresh E005 evaluation directory: {args.output}")
    if args.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Euro-PVI input extraction requires CUDA")
    if args.fit_device not in ("cpu", "cuda") or (args.fit_device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Requested head-fitting device is unavailable")
    if checksum(args.subset_plan) != PLAN_SHA256:
        raise ValueError("E005 Euro-PVI evaluation must use the pinned E006c subset plan")
    torch.set_num_threads(2)
    seed_run(0)
    audit, cal_groups, fit_groups, dev_groups, assessment_groups = e006c_head._check_audit(args.audit, args.dataset)
    _, _, probe, tiny_path, encoder_summary = e006c_head._load_models(
        args.outputs_root, args.e006b_run, args.device, sources=())
    encoders = encoder_summary["encoder_sha256"]
    records, unique_records = _load_new_checkpoints(args.training_root.resolve(), encoders)
    loki_epoch8 = _load_loki_epoch8(args.loki_epoch8_run.resolve(), args.outputs_root, encoders, args.device)
    if loki_epoch8["sha256"] in {row["sha256"] for row in records}:
        raise ValueError("LOKI epoch-8 replay unexpectedly duplicates a modality-ablation checkpoint")
    unique_records.append(loki_epoch8)
    checkpoint_models, evidence = {}, {}
    for record in unique_records:
        key = record["evaluation_key"]
        model = build_model(record["config"]["arm"], record["config"]["profile"]).to(args.device).eval()
        model.load_state_dict(record["checkpoint"]["model_state"], strict=True)
        checkpoint_models[key] = {"model": model, "normalization": record["checkpoint"]["normalization"]}
        evidence[key] = {key: value for key, value in record.items()
                         if key not in ("checkpoint", "config")}

    output = args.output.resolve()
    output.mkdir(parents=True)
    e004a_run.shared_run.write_json(output / "status.json", {"status": "incomplete",
        "experiment": "E005-modality-ablation-euro-pvi", "held_out_tests": False})
    started = datetime.now(timezone.utc).isoformat()
    try:
        encoded, tiny_sweeps = e006c_head._extract(args, cal_groups, assessment_groups,
            checkpoint_models, probe, tiny_path, smoke=args.smoke, capture=_capture_arm)
        if args.smoke:
            smoke_sequences = e006c_head.SMOKE_SEQUENCES
            fit_groups = [group for group in cal_groups if smoke_sequences[0] in group]
            dev_groups = [group for group in cal_groups if smoke_sequences[1] in group]
            assessment_groups = [group for group in cal_groups if smoke_sequences[2] in group]
            if any(len(group) != 1 or len(group[0]) != 1 for group in
                   (fit_groups, dev_groups, assessment_groups)):
                raise ValueError("E006c smoke sequences must be separate calibration capture groups")
        split_rows = e006c_head._split_records(encoded,
            [s for group in fit_groups for s in group],
            [s for group in dev_groups for s in group],
            [s for group in assessment_groups for s in group])
        reference_key = unique_records[0]["evaluation_key"]
        for key, splits in split_rows.items():
            for split in ("training", "development", "assessment"):
                _same_tracks(splits[split], split_rows[reference_key][split], f"{key} {split}")
            if not args.smoke:
                e007a_head._full_split(splits, audit)
        if args.smoke:
            plan = _smoke_plan(split_rows[reference_key], fit_groups, dev_groups, assessment_groups,
                               checksum(args.subset_plan))
            plan_path = output / "smoke-plan.json"
            e004a_run.shared_run.write_json(plan_path, plan)
        else:
            plan = e006c_head._load_saved_subset_plan(args.subset_plan, split_rows[reference_key]["training"],
                fit_groups, dev_groups, assessment_groups)
            plan_path = output / "subset-plans.json"
            shutil.copyfile(args.subset_plan, plan_path)
        for key, splits in split_rows.items():
            record = next(row for row in unique_records if row["evaluation_key"] == key)
            feature_root, cache_summary = _save_features(output, key, splits,
                checksum(args.audit), checksum(args.subset_plan), record["sha256"])
            record["feature_caches"] = cache_summary
            record["feature_root"] = str(feature_root.resolve())
        del checkpoint_models
        torch.cuda.empty_cache()

        new_results = []
        for record in unique_records:
            fits = _fit_checkpoint(output, record, split_rows, plan, plan_path, args.fit_device, args.smoke)
            new_results.append({"evaluation_key": record["evaluation_key"], "aliases": record.get("aliases", [record["key"]]),
                "source": record["source"], "arm": record["arm"], "selection": record["selection"],
                "checkpoint_sha256": record["sha256"], "source_validation": record["source_validation"],
                "zero_fit": fits[0], "draws": fits[1:]})

        historical = []
        if not args.smoke:
            refs = ((args.e006c_reference_run, "road-waymo", split_rows[reference_key]),
                    (args.e006c_reference_run, "joint", split_rows[reference_key]),
                    (args.e006c_loki_run, "loki", split_rows[reference_key]),
                    (args.e006c_road_ce_run, "road-ce-epoch11", split_rows[reference_key]),
                    (args.e007a_joint_ce_run, "plain-ce-epoch6", split_rows[reference_key]))
            context_labels = {"road-ce-epoch11": ("road-waymo", "historical-minimum-ce"),
                              "plain-ce-epoch6": ("joint", "historical-minimum-ce-epoch-6")}
            for run_root, key, rows in refs:
                source, selection = context_labels.get(key, (key, "historical-best-f1"))
                historical.extend(_historical_context(run_root.resolve(), key, rows,
                    checksum(args.subset_plan), source=source, selection=selection))
            _write_comparison_csv(output / "comparison.csv", new_results, historical)
        report = {"status": "complete", "experiment": "E005-modality-ablation-euro-pvi",
            "kind": "smoke" if args.smoke else "matched-100-track-adaptation",
            "audit_sha256": checksum(args.audit), "subset_plan_sha256": checksum(args.subset_plan),
            "split": {"population": e004a_run._population_summary(split_rows[reference_key]["training"] +
                split_rows[reference_key]["development"] + split_rows[reference_key]["assessment"]),
                "development_tracks": 1 if args.smoke else 194,
                "assessment_tracks": 1 if args.smoke else 469,
                "assessment_used_for_selection_or_cutoffs": False},
            "protocol": {"target_head_selection": "best development macro-F1; CE tie-breaker",
                "fit_budget": 1 if args.smoke else FIT_BUDGET, "draws": [0] if args.smoke else list(DRAWS),
                "error_target": ERROR_TARGET, "retrospective_coverage": [] if args.smoke else [.30, .60],
                "feature_encoder_extractions": 1, "source_checkpoint_count": len(records) + 1,
                "optimizer": e004a_run.SETTINGS["optimizer"], "early_checks": True},
            "source_checkpoints": [{key: value for key, value in row.items()
                if key not in ("checkpoint", "config")} for row in unique_records],
            "evaluations": new_results, "historical_context": historical,
            "encoder_sha256": encoders, "tiny_sweeps": tiny_sweeps,
            "output": str(output.resolve())}
        e004a_run.shared_run.write_json(output / "summary.json", report)
        e004a_run.shared_run.write_json(output / "provenance.json", {"command": getattr(sys, "orig_argv", sys.argv),
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "training_root": str(args.training_root.resolve()), "loki_epoch8_run": str(args.loki_epoch8_run.resolve()),
            "dataset": str(args.dataset.resolve()), "device": args.device, "fit_device": args.fit_device,
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "held_out_tests": False})
        e004a_run.shared_run.write_json(output / "status.json", {"status": "complete",
            "experiment": "E005-modality-ablation-euro-pvi", "evaluations": len(new_results),
            "summary": str((output / "summary.json").resolve()), "held_out_tests": False})
        return report
    except BaseException as error:
        e004a_run.shared_run.write_json(output / "status.json", {"status": "failed",
            "experiment": "E005-modality-ablation-euro-pvi", "failure": {
                "type": type(error).__name__, "message": str(error)}, "held_out_tests": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=e006c_head.DATASET)
    parser.add_argument("--audit", type=Path, default=e006c_head.AUDIT)
    parser.add_argument("--e006b-run", type=Path, default=e006c_head.E006B_RUN)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--subset-plan", type=Path, default=e006c_head.DEFAULT_SUBSET_PLAN)
    parser.add_argument("--training-root", type=Path, required=True,
                        help="Directory containing <source>-<arm>-s0 E005 runs")
    parser.add_argument("--loki-epoch8-run", type=Path, required=True,
                        help="Completed unoptimized LOKI epoch-8 CE replay directory")
    parser.add_argument("--e006c-reference-run", type=Path, default=REFERENCE_RUN)
    parser.add_argument("--e006c-loki-run", type=Path, default=LOKI_RUN)
    parser.add_argument("--e006c-road-ce-run", type=Path, default=ROAD_CE_RUN)
    parser.add_argument("--e007a-joint-ce-run", type=Path, default=JOINT_CE_RUN)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--fit-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true",
                        help="Use three calibration sequences and one target fitting track")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
