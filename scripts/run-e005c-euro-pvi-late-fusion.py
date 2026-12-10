#!/usr/bin/env python3
"""Extract and evaluate the E005c Euro-PVI modality ablation and late fusion."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import load_predictions
from pedestrian_behavior.experiments import e003b_run, e004a_run, e006c_head
from pedestrian_behavior.models.e005 import build_model
from pedestrian_behavior.training import seed_run


ARMS = {"g-rgb": {"epoch": 10}, "g-utonia": {"epoch": 19}}
TRAINING_ROOT = Path("outputs/experiments/E005/runs/modality-ablation-20261130-170414")
FOLD_REFERENCE = Path("outputs/experiments/E006c/split-sensitivity-20261205")
E006B_RUN = e006c_head.E006B_RUN
DATASET = e006c_head.DATASET
AUDIT = e006c_head.AUDIT
FEATURES_ID = "post-temporal-final-layernorm-128d"
ERROR_TARGET = .05


def _load_script(name, filename):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


e005 = _load_script("e005_modality_ablation_helpers", "evaluate-e005-modality-ablation-euro-pvi.py")
e006c = _load_script("e006c_split_sensitivity_helpers", "run-e006c-split-sensitivity.py")


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _head(checkpoint):
    state = checkpoint["model_state"]
    return {"weight": state["head.weight"].detach().cpu().numpy().astype(np.float32, copy=True),
            "bias": state["head.bias"].detach().cpu().numpy().astype(np.float32, copy=True)}


def extract(args):
    if args.features_dir.exists():
        raise FileExistsError(f"Use a fresh feature directory: {args.features_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("E005c extraction requires CUDA")
    torch.set_num_threads(2)
    seed_run(0)
    _, calibration_groups, _, _, assessment_groups = e006c_head._check_audit(args.audit, args.dataset)
    _, _, probe, tiny_path, encoder_summary = e006c_head._load_models(
        args.outputs_root, args.e006b_run, args.device, sources=())
    encoders = encoder_summary["encoder_sha256"]

    models, records = {}, {}
    for arm in ARMS:
        run = args.training_root / f"road-waymo-{arm}-s0"
        record = e005._validate_checkpoint(run / "best.pt", run, "road-waymo", arm,
                                           "best-f1", encoders)
        if record["checkpoint"]["epoch"] != ARMS[arm]["epoch"]:
            raise ValueError(f"Unexpected {arm} best.pt epoch: {record['checkpoint']['epoch']}")
        model = build_model(arm, record["config"]["profile"]).to(args.device).eval()
        model.load_state_dict(record["checkpoint"]["model_state"], strict=True)
        models[arm] = {"model": model, "normalization": record["checkpoint"]["normalization"]}
        records[arm] = record

    all_groups = calibration_groups + assessment_groups
    encoded, tiny_sweeps = e006c_head._extract(args, all_groups, [], models, probe, tiny_path,
        capture=e005._capture_arm)
    rows_by_arm = {arm: encoded[arm]["calibration"] for arm in ARMS}
    reference = rows_by_arm["g-rgb"]
    if len(reference) != 1000 or len({row["locator"] for row in reference}) != 1000:
        raise ValueError(f"Expected 1,000 unique Euro-PVI tracks, found {len(reference)}")
    for arm, rows in rows_by_arm.items():
        e005._same_tracks(reference, rows, f"{arm} extraction")

    output = args.features_dir.resolve()
    output.mkdir(parents=True)
    _write(output / "status.json", {"status": "incomplete", "experiment": "E005c-euro-pvi-late-fusion",
        "held_out_tests": False})
    try:
        entries = {}
        for arm, rows in rows_by_arm.items():
            record = records[arm]
            identity = {"experiment": "E005c-euro-pvi-late-fusion", "source": "road-waymo",
                "arm": arm, "split": "all-1000-tracks", "checkpoint_sha256": record["sha256"],
                "audit_sha256": checksum(args.audit), "encoder_sha256": encoders,
                "representation": FEATURES_ID, "normalization": "checkpoint source statistics",
                "dtype": "float32"}
            cache_path = output / f"{arm}-features.npz"
            e003b_run._save_cache(cache_path, rows, identity)
            loaded = e003b_run._load_cache(cache_path, identity)
            if ([row["locator"] for row in loaded] != [row["locator"] for row in rows]
                    or any(not np.array_equal(a["features"], b["features"])
                           for a, b in zip(loaded, rows, strict=True))):
                raise ValueError(f"{arm} feature-cache roundtrip changed target embeddings")
            head = _head(record["checkpoint"])
            if (head["weight"].shape != (4, 128) or head["bias"].shape != (4,)
                    or not np.isfinite(head["weight"]).all() or not np.isfinite(head["bias"]).all()):
                raise ValueError(f"Invalid four-class source head for {arm}")
            reconstructed = loaded[0]["features"] @ head["weight"].T + head["bias"]
            if not np.allclose(reconstructed, loaded[0]["source_logits"], rtol=2e-5, atol=2e-5):
                raise ValueError(f"Saved {arm} source logits do not match the pre-head embeddings")
            head_path = output / f"{arm}-head.npz"
            np.savez_compressed(head_path, weight=head["weight"], bias=head["bias"],
                metadata=np.asarray(json.dumps({"checkpoint_sha256": record["sha256"],
                    "epoch": record["checkpoint"]["epoch"], "selection": "best-f1"})))
            entries[arm] = {"checkpoint": record["path"], "checkpoint_sha256": record["sha256"],
                "epoch": record["checkpoint"]["epoch"], "source_validation": record["source_validation"],
                "normalization": record["checkpoint"]["normalization"], "cache_identity": identity,
                "features": cache_path.name, "features_sha256": checksum(cache_path),
                "head": head_path.name, "head_sha256": checksum(head_path), "tracks": len(loaded)}
        manifest = {"status": "complete", "experiment": "E005c-euro-pvi-late-fusion",
            "kind": "shared frozen-encoder extraction", "audit_sha256": checksum(args.audit),
            "encoder_sha256": encoders, "tracks": 1000, "arms": entries,
            "feature_encoder_extractions": 1, "tiny_sweeps": tiny_sweeps,
            "held_out_tests": False}
        _write(output / "manifest.json", manifest)
        _write(output / "status.json", {"status": "complete", "experiment": manifest["experiment"],
            "tracks": 1000, "held_out_tests": False})
        return manifest
    except BaseException as error:
        _write(output / "status.json", {"status": "failed", "experiment": "E005c-euro-pvi-late-fusion",
            "failure": {"type": type(error).__name__, "message": str(error)}, "held_out_tests": False})
        raise


def _load_features(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if (manifest.get("status") != "complete" or manifest.get("experiment") != "E005c-euro-pvi-late-fusion"
            or manifest.get("tracks") != 1000 or set(manifest.get("arms", {})) != set(ARMS)):
        raise ValueError("E005c feature manifest is incomplete or mismatched")
    loaded, heads = {}, {}
    for arm in ARMS:
        entry = manifest["arms"][arm]
        feature_path, head_path = root / entry["features"], root / entry["head"]
        if checksum(feature_path) != entry["features_sha256"] or checksum(head_path) != entry["head_sha256"]:
            raise ValueError(f"E005c {arm} feature or source-head archive changed")
        loaded[arm] = e003b_run._load_cache(feature_path, entry["cache_identity"])
        with np.load(head_path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            heads[arm] = {"weight": archive["weight"].copy(), "bias": archive["bias"].copy()}
        if (metadata.get("checkpoint_sha256") != entry["checkpoint_sha256"]
                or metadata.get("epoch") != entry["epoch"] or metadata.get("selection") != "best-f1"
                or heads[arm]["weight"].shape != (4, 128) or heads[arm]["bias"].shape != (4,)):
            raise ValueError(f"E005c {arm} source-head lineage mismatch")
    e006c._same_population(loaded["g-rgb"], loaded["g-utonia"])
    if any(len(rows) != 1000 or len({row["locator"] for row in rows}) != 1000 for rows in loaded.values()):
        raise ValueError("E005c feature archives do not contain the same 1,000 tracks")
    return manifest, loaded, heads


def _folds(path, rows):
    plan = json.loads(path.read_text())
    if (plan.get("experiment") != "E006c" or plan.get("kind") != "five-fold split sensitivity"
            or plan.get("fold_seed") != e006c.FOLD_SEED or plan.get("fit_seed") != 0
            or plan.get("fits_per_source") != 5 or plan.get("fitting_tracks") != 100
            or plan.get("timestamp_grouped") is not True
            or len(plan.get("folds", [])) != 5):
        raise ValueError("Expected the saved E006c five-fold 0/100 plan")
    if not plan.get("checkpoint_evidence", {}).get("road-waymo", {}).get("sha256"):
        raise ValueError("Saved E006c fold plan lacks the full ROAD checkpoint evidence")
    groups = {row["group"] for row in rows}
    folds = sorted(plan["folds"], key=lambda row: row["evaluation_fold"])
    if [row["evaluation_fold"] for row in folds] != list(range(5)):
        raise ValueError("Saved E006c plan does not contain folds 0–4")
    fold_groups = []
    for fold in folds:
        index = fold["evaluation_fold"]
        eval_groups = set(fold["evaluation_groups"])
        dev_groups = set(fold["validation_groups"])
        fit_groups = set(fold["fit_groups"])
        selected = fold["fit_track_locators"]
        if (fold["validation_fold"] != (index + 1) % 5
                or eval_groups & dev_groups or eval_groups & fit_groups or dev_groups & fit_groups
                or eval_groups | dev_groups | fit_groups != groups
                or len(selected) != 100 or len(set(selected)) != 100
                or not set(selected) <= {row["locator"] for row in rows if row["group"] in fit_groups}):
            raise ValueError(f"Invalid E006c group or fitting selection in fold {index}")
        if len(e006c._fold_rows(rows, eval_groups)) != 200 or len(e006c._fold_rows(rows, dev_groups)) != 200:
            raise ValueError(f"E006c fold {index} must have 200 validation and 200 evaluation tracks")
        fold_groups.append(eval_groups)
    for index, fold in enumerate(folds):
        if set(fold["validation_groups"]) != fold_groups[(index + 1) % 5]:
            raise ValueError(f"E006c fold {index} validation groups do not match the next evaluation fold")
    if set.union(*fold_groups) != groups or any(
            left & right for index, left in enumerate(fold_groups) for right in fold_groups[index + 1:]):
        raise ValueError("E006c evaluation folds do not partition the 1,000-track population")
    return plan, folds


def _average_tracks(left, right, context):
    e005._same_tracks(left, right, context)
    right_by_id = {row["locator"]: row for row in right}
    output = []
    for row in left:
        other = right_by_id[row["locator"]]
        if row["logits"].shape != other["logits"].shape:
            raise ValueError(f"Prediction shapes differ for {row['locator']}: {context}")
        logits = (row["logits"].astype(np.float64), other["logits"].astype(np.float64))
        probabilities = []
        for values in logits:
            exp = np.exp(values - values.max(axis=1, keepdims=True))
            probabilities.append(exp / exp.sum(axis=1, keepdims=True))
        average = (probabilities[0] + probabilities[1]) / 2
        output.append(row | {"logits": np.log(np.maximum(average, np.finfo(np.float64).tiny)).astype(np.float32),
            "source_flags": row.get("source_flags", {}) | other.get("source_flags", {})})
    return output


def _fold_matched_coverage(fold_rows, *, binary=False):
    folds, total, accepted, errors = [], 0., 0., 0.
    for row in fold_rows:
        predictions = e006c._prediction_rows(row["assessment"], binary=binary)
        population = e006c._population(predictions, binary=binary)
        curve = e006c.e004a_analysis._curve(population)
        index = min(int(np.searchsorted(curve["coverage"], .60)), len(curve["coverage"]) - 1)
        threshold = float(curve["threshold"][index])
        metric = e006c._risk(population, threshold)
        folds.append({"fold": row["fold"], "threshold": threshold, "coverage": metric["coverage"],
            "error": metric["error"], "total_mass": metric["total_mass"],
            "accepted_mass": metric["accepted_mass"], "error_mass": metric["error_mass"]})
        total += metric["total_mass"]
        accepted += metric["accepted_mass"]
        errors += metric["error_mass"]
    return {"folds": folds, "pooled_by_fold_cutoffs": {"coverage": accepted / total,
        "error": errors / accepted if accepted else None, "total_mass": total,
        "accepted_mass": accepted, "error_mass": errors}}


def _reference_path(root, fold, budget):
    folder = root / "road-waymo" / f"fold-{fold:02d}"
    if budget == 0:
        return folder / "original-head/zero-source-head"
    return folder / "fit" / f"budget-0100-draw-{fold:02d}"


def _check_predictions(rows, reference, fold, split, label):
    groups = set(fold["validation_groups"] if split == "development" else fold["evaluation_groups"])
    if len(rows) != 200 or {row["group"] for row in rows} != groups:
        raise ValueError(f"Unexpected {label} fold {fold['evaluation_fold']} {split} population")
    e005._same_tracks(reference, rows, f"{label}, fold {fold['evaluation_fold']}, {split}")


def evaluate(args):
    if args.output.exists():
        raise FileExistsError(f"Use a fresh E005c evaluation directory: {args.output}")
    root = args.features_dir.resolve()
    manifest, rows_by_arm, heads = _load_features(root)
    plan_path = args.fold_reference / "fold-plan.json"
    plan, folds = _folds(plan_path, rows_by_arm["g-rgb"])
    run_root = args.output.resolve()
    run_root.mkdir(parents=True)
    _write(run_root / "status.json", {"status": "incomplete", "experiment": "E005c-euro-pvi-late-fusion",
        "held_out_tests": False})
    _write(run_root / "fold-plan.json", plan)
    try:
        full_predictions = {0: [], 100: []}
        full_reference_evidence = {0: [], 100: []}
        for fold in folds:
            for budget in (0, 100):
                folder = _reference_path(args.fold_reference, fold["evaluation_fold"], budget)
                splits = {name: load_predictions(folder / f"{name}-predictions.npz")
                          for name in ("development", "assessment")}
                full_reference_evidence[budget].append({"fold": fold["evaluation_fold"],
                    **{name: {"path": str((folder / f"{name}-predictions.npz").resolve()),
                              "sha256": checksum(folder / f"{name}-predictions.npz")} for name in splits}})
                for split, reference in splits.items():
                    expected = e006c._fold_rows(rows_by_arm["g-rgb"], set(
                        fold["validation_groups"] if split == "development" else fold["evaluation_groups"]))
                    _check_predictions(reference, expected, fold, split, "full ROAD")
                full_predictions[budget].append({"fold": fold["evaluation_fold"], "budget": budget,
                    **splits})

        results = {"road-waymo-full": {0: full_predictions[0], 100: full_predictions[100]}}
        for arm in ARMS:
            arm_results = {0: [], 100: []}
            all_source_rows = e006c._prediction_rows(rows_by_arm[arm], use_source_logits=True)
            head = heads[arm]
            feature_sha = manifest["arms"][arm]["features_sha256"]
            cache_manifest = {"source_checkpoint_sha256": manifest["arms"][arm]["checkpoint_sha256"],
                "source_head": {"state_sha256": e004a_run._head_digest(head["weight"], head["bias"])},
                "normalization": manifest["arms"][arm]["normalization"],
                "derived_features": {name: {"sha256": feature_sha} for name in ("training", "validation")}}
            for fold in folds:
                index = fold["evaluation_fold"]
                evaluation_rows = e006c._fold_rows(rows_by_arm[arm], set(fold["evaluation_groups"]))
                development_rows = e006c._fold_rows(rows_by_arm[arm], set(fold["validation_groups"]))
                selected = set(fold["fit_track_locators"])
                fit_rows = sorted((row for row in rows_by_arm[arm] if row["locator"] in selected),
                                  key=lambda row: row["locator"])
                if len(fit_rows) != 100 or {row["group"] for row in fit_rows} - set(fold["fit_groups"]):
                    raise ValueError(f"E005c {arm} fold {index}: saved fit draw differs from fold groups")
                attempt = run_root / arm / f"fold-{index:02d}"
                attempt.mkdir(parents=True)
                population = {"development": e004a_run._population_summary(development_rows),
                    "development_calibration": e004a_run._population_summary(development_rows),
                    "assessment": e004a_run._population_summary(evaluation_rows),
                    "assessment_audit": e004a_run._population_summary(evaluation_rows)}
                fit_plan = {"budget": 100, "draw": index,
                    "selected_tracks": [{"locator": locator} for locator in fold["fit_track_locators"]]}
                fold_plan = {"population": population, "protocol": {"fold": index, "fit_seed": 0},
                    "fit": fit_plan}
                e004a_run.shared_run.write_json(attempt / "subset-plans.json", fold_plan)
                cache = {"head": head, "manifest": cache_manifest, "root": attempt,
                    "source_validation": all_source_rows}
                e004a_run.shared_run.write_json(attempt / "cache.json", cache_manifest)
                zero_parent = attempt / "original-head"
                zero_parent.mkdir()
                e004a_run._evaluate_zero(zero_parent, cache, development_rows, evaluation_rows,
                    fold_plan, True, experiment="E005c-euro-pvi-late-fusion")
                zero_dir = zero_parent / "zero-source-head"
                zero = {name: load_predictions(zero_dir / f"{name}-predictions.npz")
                        for name in ("development", "assessment")}
                fit_parent = attempt / "fit"
                fit_parent.mkdir()
                e004a_run._run_one(fit_parent, cache, fit_rows, development_rows, evaluation_rows,
                    fit_plan, fold_plan, torch.device("cpu"), False, True,
                    experiment="E005c-euro-pvi-late-fusion", run_name_prefix=f"e005c-{arm}-head",
                    source="road-waymo", target="euro-pvi", wandb_enabled=False)
                fit_dir = fit_parent / f"budget-0100-draw-{index:02d}"
                fitted = {name: load_predictions(fit_dir / f"{name}-predictions.npz")
                          for name in ("development", "assessment")}
                for budget, predictions in ((0, zero), (100, fitted)):
                    for split, reference in predictions.items():
                        expected = e006c._fold_rows(rows_by_arm[arm], set(
                            fold["validation_groups"] if split == "development" else fold["evaluation_groups"]))
                        _check_predictions(reference, expected, fold, split, arm)
                    arm_results[budget].append({"fold": index, "budget": budget, **predictions})
                print(f"E005c {arm} fold {index}: 100-track head fit complete", flush=True)
            results[arm] = arm_results

        fusion_results = {0: [], 100: []}
        for budget in (0, 100):
            for index in range(5):
                left, right = (results[arm][budget][index] for arm in ARMS)
                fused = {"fold": index, "budget": budget}
                for split in ("development", "assessment"):
                    fused[split] = _average_tracks(left[split], right[split],
                        f"fold {index}, budget {budget}, {split}")
                folder = run_root / "equal-probability-late-fusion" / f"fold-{index:02d}" / f"budget-{budget:04d}"
                folder.mkdir(parents=True)
                for split in ("development", "assessment"):
                    e004a_run._save_predictions(folder / f"{split}-predictions.npz", fused[split])
                fusion_results[budget].append(fused)
        results["equal-probability-late-fusion"] = fusion_results

        summaries = {}
        for condition, by_budget in results.items():
            summaries[condition] = {}
            for budget, fold_rows in by_budget.items():
                four_state = e006c._fold_summary([
                    row | {"development": e006c._prediction_rows(row["development"]),
                           "assessment": e006c._prediction_rows(row["assessment"])}
                    for row in fold_rows])
                four_state["error_at_60pct_fold_matched"] = _fold_matched_coverage(fold_rows)
                binary = e006c._fold_summary([
                    row | {"development": e006c._prediction_rows(row["development"], binary=True),
                           "assessment": e006c._prediction_rows(row["assessment"], binary=True)}
                    for row in fold_rows], binary=True)
                binary["error_at_60pct_fold_matched"] = _fold_matched_coverage(fold_rows, binary=True)
                summaries[condition][str(budget)] = {"four_state": four_state, "binary": binary}
        report = {"status": "complete", "experiment": "E005c-euro-pvi-late-fusion",
            "kind": "ROAD source modality ablation with equal-probability late fusion",
            "source": "road-waymo", "arms": {arm: manifest["arms"][arm] for arm in ARMS},
            "road_waymo_reference_checkpoint": plan["checkpoint_evidence"]["road-waymo"],
            "fold_plan": str(plan_path.resolve()), "fold_plan_sha256": checksum(plan_path),
            "fit_budget": 100, "folds": 5, "validation_tracks_per_fold": 200,
            "evaluation_tracks_per_fold": 200, "error_target": ERROR_TARGET,
            "road_waymo_reference_predictions": full_reference_evidence,
            "fusion": "mean of the two four-class softmax vectors; binary sums Moving, Stopped and Waiting-to-cross and retains Crossing",
            "metrics": "track-weighted macro-F1; 60%-matched error uses per-fold cutoffs and pooled accepted/error track-weight; the existing globally pooled curve is also retained; 5% error cutoffs are selected per fold on validation",
            "protocol": {"original_heads": "zero fitting tracks", "adapted_heads": "same saved 100-track fitting locators, independently fitted per modality with the E006c recipe", "validation_cutoff": "selected separately for each condition, fold and label granularity", "held_out_tests": False},
            "conditions": summaries, "output": str(run_root), "held_out_tests": False}
        _write(run_root / "summary.json", report)
        _write(run_root / "status.json", {"status": "complete", "experiment": report["experiment"],
            "fits": 10, "summary": str((run_root / "summary.json").resolve()), "held_out_tests": False})
        return report
    except BaseException as error:
        _write(run_root / "status.json", {"status": "failed", "experiment": "E005c-euro-pvi-late-fusion",
            "failure": {"type": type(error).__name__, "message": str(error)}, "held_out_tests": False})
        raise


def self_check():
    rows = [{"locator": "a", "archive": "a.npz", "group": "g0",
        "logits": np.log(np.asarray([[.70, .10, .10, .10]], dtype=np.float64)).astype(np.float32),
        "targets": np.array([0]), "gt_valid": np.array([True]), "source_flags": {}},
        {"locator": "b", "archive": "b.npz", "group": "g1",
        "logits": np.log(np.asarray([[.10, .10, .10, .70]], dtype=np.float64)).astype(np.float32),
        "targets": np.array([3]), "gt_valid": np.array([True]), "source_flags": {}}]
    fused = _average_tracks(rows, rows, "self-check")
    four = e006c._fold_summary([{"fold": 0, "budget": 0,
        "development": rows, "assessment": fused}])
    binary_rows = e006c._prediction_rows(fused, binary=True)
    binary = e006c._fold_summary([{"fold": 0, "budget": 0,
        "development": e006c._prediction_rows(rows, binary=True), "assessment": binary_rows}], binary=True)
    assert np.allclose(np.exp(fused[0]["logits"]), [[.70, .10, .10, .10]], atol=1e-6)
    assert np.isclose(four["pooled_oof"]["macro_f1"], .5)
    assert np.isclose(binary["pooled_oof"]["macro_f1"], 1.)
    fixed = _fold_matched_coverage([{"fold": 0, "assessment": fused}])
    assert np.isclose(fixed["pooled_by_fold_cutoffs"]["error"], 0.)
    print("E005c late-fusion metric self-check passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extraction = commands.add_parser("extract", help="Extract both modality embeddings on the same 1,000 tracks")
    extraction.add_argument("--dataset", type=Path, default=DATASET)
    extraction.add_argument("--audit", type=Path, default=AUDIT)
    extraction.add_argument("--e006b-run", type=Path, default=E006B_RUN)
    extraction.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    extraction.add_argument("--device", choices=("cuda",), default="cuda")
    extraction.add_argument("--training-root", type=Path, default=TRAINING_ROOT)
    extraction.add_argument("--features-dir", type=Path, required=True)
    evaluation = commands.add_parser("evaluate", help="Fit the saved heads and evaluate folds on CPU")
    evaluation.add_argument("--features-dir", type=Path, required=True)
    evaluation.add_argument("--fold-reference", type=Path, default=FOLD_REFERENCE,
        help="Staged E006c split-sensitivity-20261205 directory with fold-plan.json and ROAD predictions")
    evaluation.add_argument("--output", type=Path, required=True)
    commands.add_parser("self-check", help="Run a deterministic probability-fusion and metrics check")
    args = parser.parse_args()
    if args.command == "extract":
        extract(args)
    elif args.command == "evaluate":
        evaluate(args)
    else:
        self_check()


if __name__ == "__main__":
    main()
