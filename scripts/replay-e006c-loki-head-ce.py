#!/usr/bin/env python3
"""Replay E006c LOKI 100-track fits with both F1 and minimum-CE checkpoints."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import predict, prediction_metrics
from pedestrian_behavior.experiments import e003b_run, e004a_analysis, e004a_run, e006c_head
from pedestrian_behavior.training import fit, reload_checkpoint, save_checkpoint, seed_run


SOURCE_RUN = Path("outputs/experiments/E005/runs/loki-g-rgb-utonia-s0-20261118-074440")
REFERENCE_RUN = Path("outputs/experiments/E006c/runs/euro-pvi-loki-head-adaptation-20261123-143333")
FEATURES = REFERENCE_RUN / "features/loki"
SUBSET_PLAN = e006c_head.DEFAULT_SUBSET_PLAN
SOURCE_SHA256 = "7d630cedb0e2e80f3132be3af43270160c3c3144be15da13fdc7d152e69f3d6b"
SOURCE_HEAD_SHA256 = "66122102cad2caaeab7d8d8553a00ca93172cd820ad02d9b0faab05dc4959a98"
PLAN_SHA256 = "556d549ea3fa45692974078e8a14ab8b922d553f45339d30bd31105aaa0f2de1"
FIT_BUDGET, DRAWS = 100, tuple(range(5))
TOLERANCE = 1e-6


def _load_features(root, reference_summary):
    expected_identity = {"experiment": "E006c", "source": "loki",
        "checkpoint_sha256": SOURCE_SHA256, "audit_sha256": e006c_head.AUDIT_SHA256,
        "representation": "post-temporal-final-layernorm-128d",
        "normalization": "checkpoint source statistics", "dtype": "float32"}
    output = {}
    for split in ("training", "development", "assessment"):
        path = root / f"{split}.npz"
        identity = expected_identity | {"split": split}
        rows = e003b_run._load_cache(path, identity)
        found = e004a_run._population_summary(rows)
        expected = e006c_head.EXPECTED[split]
        if any(found[key] != expected[key] for key in ("tracks", "groups", "gt_timesteps")):
            raise ValueError(f"LOKI {split} population differs from E006c: {found}")
        saved_cache = reference_summary["representation_caches"]["loki"][split]
        if checksum(path) != saved_cache["sha256"]:
            raise ValueError(f"LOKI {split} feature cache differs from the archived E006c run")
        output[split] = rows
    return output


def _load_plan(path, splits):
    if checksum(path) != PLAN_SHA256:
        raise ValueError("Expected the pinned E006c subset plan")
    plan = json.loads(path.read_text())
    groups = {"training": "fit_groups", "development": "development_groups",
              "assessment": "assessment_groups"}
    for split, key in groups.items():
        expected = {tuple(group) for group in plan[key]}
        observed = {tuple(json.loads(row["group"])) for row in splits[split]}
        if expected != observed or len(expected) != len(plan[key]):
            raise ValueError(f"LOKI {split} capture groups differ from the pinned plan")
    return e006c_head._load_saved_subset_plan(path, splits["training"],
        [tuple(group) for group in plan["fit_groups"]],
        [tuple(group) for group in plan["development_groups"]],
        [tuple(group) for group in plan["assessment_groups"]])


def _compare_history(actual, expected, draw):
    keys = ("optimizer_step", "validation_f1", "validation_ce")
    if len(actual) != len(expected):
        raise ValueError(f"Draw {draw}: replay history length {len(actual)} != archived {len(expected)}")
    for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
        if left.get("optimizer_step") != right.get("optimizer_step") or not np.allclose(
                [left[key] for key in keys[1:]], [right[key] for key in keys[1:]],
                rtol=TOLERANCE, atol=TOLERANCE):
            raise ValueError(f"Draw {draw}: replay validation history differs at row {index}")


def _minimum_ce(history):
    if not history:
        raise ValueError("Cannot select minimum CE from an empty history")
    return min(history, key=lambda row: (row["validation_ce"], row["optimizer_step"]))


def _fixed_coverage(predictions):
    curve = e004a_analysis._curve(e004a_analysis._population(predictions))
    result = {}
    for target in (.30, .60):
        index = min(int(np.searchsorted(curve["coverage"], target)), len(curve["coverage"]) - 1)
        result[str(target)] = {key: float(curve[key][index]) for key in ("coverage", "error", "threshold")}
    return result


def _save_predictions(directory, dev, assessment):
    directory.mkdir(parents=True, exist_ok=True)
    e004a_run._save_predictions(directory / "development-predictions.npz", dev)
    e004a_run._save_predictions(directory / "assessment-predictions.npz", assessment)
    coverage = e004a_analysis.analyze_checkpoint(dev, assessment, directory / "risk-analysis",
                                                  error_targets=(.05,))
    metrics = prediction_metrics(assessment, len(e004a_run.CLASSES))
    return {"assessment_macro_f1": metrics["track_weighted"]["macro_f1"],
        "assessment_track_ce": metrics["track_ce"],
        "assessment_per_class": {key: metrics["track_weighted"][key]
                                 for key in ("precision", "recall", "f1", "support")},
        "coverage_at_5pct_development_error": coverage,
        "retrospective_assessment_error_at_fixed_coverage": _fixed_coverage(assessment),
        "development_metrics": prediction_metrics(dev, len(e004a_run.CLASSES))}


def _run_draw(draw, plan_row, splits, source_head, reference_run, output, device):
    training = {row["locator"]: row for row in splits["training"]}
    selected = plan_row["selected_tracks"]
    if (len(selected) != FIT_BUDGET or len({row["locator"] for row in selected}) != FIT_BUDGET
            or any(entry != e004a_run._track_label_record(training[entry["locator"]]) for entry in selected)):
        raise ValueError(f"E006c draw {draw} does not match its saved selected-track labels")
    fit_rows = sorted((training[entry["locator"]] for entry in selected), key=lambda row: row["locator"])
    fit_dir = output / f"budget-0100-draw-{draw:02d}"
    fit_dir.mkdir()
    determinism = seed_run(0)
    head = {"weight": source_head["model_state"]["head.weight"].cpu().numpy().copy(),
            "bias": source_head["model_state"]["head.bias"].cpu().numpy().copy()}
    model = e004a_run._new_head(head, device)
    train_batches = e003b_run._batches(e003b_run.CachedTracks(fit_rows), training=True, seed=0)
    dev_rows, assessment_rows = splits["development"], splits["assessment"]
    dev_batches = e003b_run._batches(e003b_run.CachedTracks(dev_rows), seed=0)

    def validate(current):
        return prediction_metrics(predict(current, dev_batches, device), len(e004a_run.CLASSES))

    best_ce = {"ce": None, "optimizer_step": None, "f1": None}

    def save_ce(_directory, current, evidence):
        validation = evidence["validation"]
        ce = validation["track_ce"]
        if best_ce["ce"] is None or ce < best_ce["ce"]:
            selection = {"ce": ce, "f1": validation["track_weighted"]["macro_f1"],
                         "optimizer_step": evidence["optimizer_step"]}
            save_checkpoint(fit_dir / "best-ce.pt", current,
                            evidence | {"ce_selection": selection})
            best_ce.update(selection)

    checks = e004a_run._check_schedule(True, e004a_run.SETTINGS["max_updates"])
    fit_result = fit(model, train_batches, validate,
        torch.optim.AdamW(model.parameters(), **e004a_run.SETTINGS["optimizer"]),
        device, fit_dir, {"experiment": "E006c-loki-head-ce-replay", "budget": FIT_BUDGET,
            "draw": draw, "source_checkpoint_sha256": SOURCE_SHA256,
            "source_head_sha256": SOURCE_HEAD_SHA256, "training_seed": 0,
            "settings": e004a_run.SETTINGS}, lambda _row, _history: None,
        epochs=len(checks), patience=e004a_run.SETTINGS["patience_checks"],
        clip_norm=e004a_run.SETTINGS["clip_norm"], initial_candidate=True,
        epoch_operation=e004a_run._fixed_update_epoch(e004a_run.SETTINGS["updates_per_check"]),
        check_updates=checks, patience_updates=e004a_run.EARLY_PATIENCE_UPDATES,
        checkpoint_callback=save_ce)
    e004a_run.shared_run.write_json(fit_dir / "history.json", fit_result["history"])

    archived_dir = reference_run / "loki" / fit_dir.name
    archived_history = json.loads((archived_dir / "history.json").read_text())
    _compare_history(fit_result["history"], archived_history, draw)
    archived_fit = json.loads((archived_dir / "selected-metrics.json").read_text())
    expected_min_ce = _minimum_ce(archived_history)
    if (fit_result["selection"]["optimizer_step"] != archived_fit["selected_update"]
            or not np.allclose([fit_result["selection"][key] for key in ("f1", "ce")],
                               [archived_fit["selection"][key] for key in ("f1", "ce")],
                               rtol=TOLERANCE, atol=TOLERANCE)
            or best_ce["optimizer_step"] != expected_min_ce["optimizer_step"]
            or not np.isclose(best_ce["ce"], expected_min_ce["validation_ce"],
                              rtol=TOLERANCE, atol=TOLERANCE)):
        raise ValueError(f"Draw {draw}: replay selection update differs from archived E006c")

    results = []
    for label, path, selected_update in (
            ("f1", fit_dir / "best.pt", fit_result["selection"]["optimizer_step"]),
            ("minimum-ce", fit_dir / "best-ce.pt", best_ce["optimizer_step"])):
        checkpoint = reload_checkpoint(path, model, device)
        dev = predict(model, dev_batches, device)
        assessment = predict(model, e003b_run._batches(e003b_run.CachedTracks(assessment_rows), seed=0), device)
        measured = _save_predictions(fit_dir / f"{label}-selected", dev, assessment)
        row = {"source": "loki", "budget": FIT_BUDGET, "draw": draw, "selection": label,
            "selected_update": selected_update, "development_selection": checkpoint.get("ce_selection",
                fit_result["selection"]), "minimum_dev_ce": best_ce.copy(),
            "assessment": {key: value for key, value in measured.items()
                           if key != "development_metrics"},
            "fit_history": str((fit_dir / "history.json").resolve()),
            "checkpoint": str(path.resolve()), "predictions": str((fit_dir / f"{label}-selected").resolve())}
        e004a_run.shared_run.write_json(fit_dir / f"{label}-metrics.json", row)
        results.append(row)
    return {"draw": draw, "selected_update_f1": fit_result["selection"]["optimizer_step"],
        "selected_update_minimum_ce": best_ce["optimizer_step"],
        "history_rows": len(fit_result["history"]), "history_matches_archived": True,
        "f1": results[0], "minimum_ce": results[1], "stopping_reason": fit_result["stopping_reason"],
        "fit_dir": str(fit_dir.resolve()), "determinism": determinism}


def run(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh replay output directory: {output}")
    device = torch.device("cpu")
    torch.set_num_threads(2)
    reference = args.reference_run.resolve()
    ref_summary = json.loads((reference / "summary.json").read_text())
    ref_provenance = json.loads((reference / "provenance.json").read_text())
    ref_status = json.loads((reference / "status.json").read_text())
    if (ref_status.get("status") != "complete" or ref_summary.get("status") != "complete"
            or ref_summary.get("source_mode") != "loki"
            or ref_provenance.get("fit_device") != "cpu"
            or ref_provenance.get("saved_subset_plan_sha256") != PLAN_SHA256):
        raise ValueError("Expected the completed CPU E006c LOKI replay with the pinned plan")
    source_path = args.source_checkpoint.resolve()
    if checksum(source_path) != SOURCE_SHA256:
        raise ValueError("LOKI E005 source checkpoint hash differs from E006c")
    source_head = torch.load(source_path, map_location="cpu", weights_only=True)
    source_evidence = ref_summary["source_models"]["loki"]
    head_digest = e004a_run._head_digest(source_head["model_state"]["head.weight"].numpy(),
                                         source_head["model_state"]["head.bias"].numpy())
    if (source_evidence.get("checkpoint_sha256") != SOURCE_SHA256
            or source_evidence.get("source_head_sha256") != SOURCE_HEAD_SHA256
            or head_digest != SOURCE_HEAD_SHA256 or source_head.get("epoch") != 14):
        raise ValueError("LOKI source-head checkpoint differs from the archived E006c evidence")
    splits = _load_features(args.features.resolve(), ref_summary)
    plan = _load_plan(args.subset_plan.resolve(), splits)
    if checksum(reference / "subset-plans.json") != checksum(args.subset_plan):
        raise ValueError("Archived LOKI plan differs from the pinned E006c subset plan")
    original_rows = {(row["source"], row["budget"], row["draw"]): row
                     for row in ref_summary["results"]}
    output.mkdir(parents=True)
    started = datetime.now(timezone.utc).isoformat()
    e004a_run.shared_run.write_json(output / "status.json", {"status": "incomplete"})
    plan_rows = {(row["budget"], row["draw"]): row for row in plan["runs"]}
    results = []
    for draw in DRAWS:
        result = _run_draw(draw, plan_rows[FIT_BUDGET, draw], splits, source_head,
                           reference, output, device)
        archived = original_rows["loki", FIT_BUDGET, draw]
        if (result["selected_update_f1"] != archived["selected_update"]
                or not np.isclose(result["f1"]["assessment"]["assessment_macro_f1"],
                                  archived["macro_f1"], rtol=TOLERANCE, atol=TOLERANCE)
                or not np.isclose(result["f1"]["assessment"]["assessment_track_ce"],
                                  archived["track_ce"], rtol=TOLERANCE, atol=TOLERANCE)):
            raise ValueError(f"Draw {draw}: replay F1 checkpoint differs from archived E006c assessment")
        results.append(result)
        print(f"LOKI draw {draw}: F1 update {result['selected_update_f1']}, "
              f"CE update {result['selected_update_minimum_ce']}; history matches", flush=True)
    summary = {"status": "complete", "experiment": "E006c-loki-head-ce-replay",
        "source_checkpoint_sha256": SOURCE_SHA256, "source_head_sha256": SOURCE_HEAD_SHA256,
        "feature_cache": {split: ref_summary["representation_caches"]["loki"][split]
                          for split in ("training", "development", "assessment")},
        "subset_plan_sha256": checksum(args.subset_plan), "fit_budget": FIT_BUDGET,
        "draws": list(DRAWS), "fit_settings": {**e004a_run.SETTINGS,
            "check_updates": [0, *e004a_run._check_schedule(True, e004a_run.SETTINGS["max_updates"])],
            "patience_updates": e004a_run.EARLY_PATIENCE_UPDATES},
        "calibration": {"tracks": 194, "error_target": .05},
        "assessment": {"tracks": 469, "used_for_selection_or_calibration": False,
            "used_for_retrospective_fixed_coverage_diagnostics": True},
        "results": results}
    e004a_run.shared_run.write_json(output / "summary.json", summary)
    e004a_run.shared_run.write_json(output / "provenance.json", {
        "command": getattr(sys, "orig_argv", sys.argv), "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "source_checkpoint": str(source_path), "reference_run": str(reference),
        "feature_directory": str(args.features.resolve()), "subset_plan": str(args.subset_plan.resolve()),
        "fit_device": "cpu", "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "held_out_tests": False})
    e004a_run.shared_run.write_json(output / "status.json", {"status": "complete", "draws": len(results),
        "report": str((output / "summary.json").resolve())})
    print(f"E006c LOKI CE replay complete: {output}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--source-checkpoint", type=Path, default=SOURCE_RUN / "best.pt")
    parser.add_argument("--reference-run", type=Path, default=REFERENCE_RUN)
    parser.add_argument("--subset-plan", type=Path, default=SUBSET_PLAN)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
