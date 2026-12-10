"""Run the five-fold Euro-PVI 0-versus-100 track E006c sensitivity check."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import load_predictions, prediction_metrics
from pedestrian_behavior.experiments import e003b_run, e004a_analysis, e004a_run, e006c_head


AUDIT_SHA256 = e006c_head.AUDIT_SHA256
E006B_SUMMARY = Path("outputs/experiments/E006b/runs/euro-pvi-assessment-20261123-113400/summary.json")
INPUT_ROOT = Path("outputs/experiments/E006c/split-sensitivity-inputs-20261205/experiments")
FEATURES = {
    "road-waymo": "E006c/runs/euro-pvi-head-adaptation-20261123-133549/features/road-waymo",
    "loki": "E006c/runs/euro-pvi-loki-head-adaptation-20261123-143333/features/loki",
    "joint": "E006c/runs/euro-pvi-head-adaptation-20261123-133549/features/joint",
}
CHECKPOINTS = {
    "road-waymo": "E005/runs/road-waymo-g-rgb-utonia-s0-20261120-030721/best.pt",
    "loki": "E005/runs/loki-g-rgb-utonia-s0-20261118-074440/best.pt",
    "joint": "E005/runs/joint-g-rgb-utonia-s0-20261122-001910/best.pt",
}
SOURCES = tuple(FEATURES)
CLASSES = e003b_run.CLASSES
FOLDS = 5
FIT_BUDGET = 100
ERROR_TARGET = .05
FIT_SEED = 0
FOLD_SEED = 20261205


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _prediction_rows(rows, *, binary=False, use_source_logits=False):
    output = []
    for row in rows:
        logits = row["source_logits"] if use_source_logits else row["logits"]
        targets = row["targets"]
        if binary:
            logits = np.asarray(logits, dtype=np.float64)
            shifted = logits - logits.max(axis=1, keepdims=True)
            probabilities = np.exp(shifted)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            crossing = probabilities[:, 3]
            not_crossing = probabilities[:, :3].sum(axis=1)
            epsilon = np.finfo(np.float64).tiny
            binary_logits = np.column_stack((np.log(np.maximum(not_crossing, epsilon)),
                                             np.log(np.maximum(crossing, epsilon))))
            row_logits = binary_logits.astype(np.float32)
            targets = (np.asarray(targets) == 3).astype(np.int64)
        else:
            row_logits = np.asarray(logits, dtype=np.float32)
        output.append({"locator": row["locator"], "archive": row["archive"],
            "group": row["group"], **{key: row[key] for key in ("sequence", "frame_indices") if key in row},
            "logits": row_logits,
            "targets": np.asarray(targets, dtype=np.int64),
            "gt_valid": np.asarray(row["gt_valid"], dtype=bool),
            "source_flags": row.get("source_flags", {}), "conditions": {}})
    return output


def _population(records, *, binary=False):
    result = []
    for row in records:
        logits, targets = row["logits"], row["targets"]
        if binary:
            logits = np.asarray(logits, dtype=np.float64)
            shifted = logits - logits.max(axis=1, keepdims=True)
            probabilities = np.exp(shifted)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            logits4 = np.full((len(targets), 4), -1000., dtype=np.float64)
            logits4[:, 0] = np.log(np.maximum(probabilities[:, 0], np.finfo(float).tiny))
            logits4[:, 1] = np.log(np.maximum(probabilities[:, 1], np.finfo(float).tiny))
            logits = logits4
        result.append(row | {"logits": logits})
    return e004a_analysis._population(result)


def _risk(population, threshold):
    accepted = population["scores"] >= threshold
    return e004a_analysis._metrics(population, accepted)


def _balanced_folds(rows, seed=FOLD_SEED):
    by_group = {}
    for row in rows:
        by_group.setdefault(row["group"], []).append(row)
    if len(by_group) < FOLDS * 2:
        raise ValueError(f"Need at least ten timestamp groups, found {len(by_group)}")
    rng = np.random.default_rng(seed)
    groups = list(by_group)
    tie_break = {group: int(rng.integers(0, 2**63 - 1)) for group in groups}
    groups.sort(key=lambda group: (-len(by_group[group]), tie_break[group], group))
    assigned = [[] for _ in range(FOLDS)]
    counts = [0] * FOLDS
    group_counts = [0] * FOLDS
    for group in groups:
        fold = min(range(FOLDS), key=lambda index: (counts[index], group_counts[index], index))
        assigned[fold].append(group)
        counts[fold] += len(by_group[group])
        group_counts[fold] += 1
    return [set(groups) for groups in assigned]


def _same_population(reference, candidate):
    left = {row["locator"]: row for row in reference}
    right = {row["locator"]: row for row in candidate}
    if left.keys() != right.keys():
        raise ValueError("Source feature caches do not contain the same 1,000 tracks")
    for locator, row in left.items():
        other = right[locator]
        if (row["group"] != other["group"] or row["archive"] != other["archive"]
                or not np.array_equal(row["targets"], other["targets"])
                or not np.array_equal(row["gt_valid"], other["gt_valid"])):
            raise ValueError(f"Source feature cache labels/groups differ at {locator}")


def _load_inputs(args):
    reference, loaded, checkpoint_evidence = None, {}, {}
    e006b = json.loads(args.e006b_summary.read_text())
    if e006b.get("status") != "complete" or e006b.get("audit_sha256") != AUDIT_SHA256:
        raise ValueError("E006b source checkpoint manifest does not match the Euro-PVI audit")
    for source in SOURCES:
        model_info = e006b["models"][source]
        checkpoint_path = args.inputs_root / "E005/runs" / Path(CHECKPOINTS[source]).relative_to("E005/runs")
        if checksum(checkpoint_path) != model_info["checkpoint_sha256"]:
            raise ValueError(f"Staged {source} checkpoint differs from E006b")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if (checkpoint["epoch"] != model_info["selected_epoch"]
                or checkpoint["config"].get("source") != source
                or checkpoint["config"].get("configuration") != "g-rgb-utonia"
                or checkpoint["normalization"] != model_info["source_normalization"]):
            raise ValueError(f"Unexpected source checkpoint lineage for {source}")
        cache_root = args.inputs_root / Path(FEATURES[source])
        rows, feature_hashes = [], {}
        for split in ("training", "development", "assessment"):
            path = cache_root / f"{split}.npz"
            feature_hashes[split] = checksum(path)
            with np.load(path, allow_pickle=False) as archive:
                identity = json.loads(str(archive["metadata"]))
            if (identity.get("experiment") != "E006c" or identity.get("source") != source
                    or identity.get("split") != split
                    or identity.get("checkpoint_sha256") != model_info["checkpoint_sha256"]
                    or identity.get("audit_sha256") != AUDIT_SHA256):
                raise ValueError(f"Staged {source}/{split} feature-cache lineage mismatch")
            rows.extend(e003b_run._load_cache(path, identity))
        if len(rows) != 1000 or len({row["locator"] for row in rows}) != 1000:
            raise ValueError(f"Expected 1,000 unique Euro-PVI tracks for {source}, found {len(rows)}")
        if reference is None:
            reference = rows
        else:
            _same_population(reference, rows)
        loaded[source] = rows
        checkpoint_evidence[source] = {"path": str(checkpoint_path),
            "sha256": model_info["checkpoint_sha256"], "epoch": checkpoint["epoch"],
            "source_validation_f1": model_info["selection"]["f1"],
            "source_validation_ce": model_info["selection"]["ce"],
            "normalization": checkpoint["normalization"],
            "feature_sha256": feature_hashes,
            "feature_paths": [str(cache_root / f"{split}.npz") for split in
                              ("training", "development", "assessment")]}
    return loaded, checkpoint_evidence


def _checkpoint_head(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    return {"weight": checkpoint["model_state"]["head.weight"].numpy().copy(),
            "bias": checkpoint["model_state"]["head.bias"].numpy().copy()}


def _plan_folds(rows, seed):
    groups = _balanced_folds(rows, seed)
    folds = []
    for evaluation_fold in range(FOLDS):
        validation_fold = (evaluation_fold + 1) % FOLDS
        fit_folds = [index for index in range(FOLDS)
                     if index not in (evaluation_fold, validation_fold)]
        group_to_fold = {group: index for index, values in enumerate(groups) for group in values}
        if any(group_to_fold[group] != evaluation_fold for group in groups[evaluation_fold]):
            raise ValueError("Fold assignment is inconsistent")
        folds.append({"evaluation_fold": evaluation_fold, "validation_fold": validation_fold,
            "fit_folds": fit_folds,
            "evaluation_groups": sorted(groups[evaluation_fold]),
            "validation_groups": sorted(groups[validation_fold]),
            "fit_groups": sorted(set.union(*(groups[index] for index in fit_folds)))})
    for fold in folds:
        fit_pool = _fold_rows(rows, set(fold["fit_groups"]))
        selected = e004a_run.recording_round_robin(fit_pool, fold["evaluation_fold"])[:FIT_BUDGET]
        if len(selected) != FIT_BUDGET:
            raise ValueError("Fold fit pool cannot supply 100 tracks")
        fold["fit_track_locators"] = [row["locator"] for row in selected]
    return groups, folds


def _fold_rows(rows, groups):
    return [row for row in rows if row["group"] in groups]


def _fold_summary(condition_rows, *, binary=False):
    fold_results = []
    oof = []
    cutoff_population = []
    for row in condition_rows:
        development, assessment = row["development"], row["assessment"]
        dev_metrics = development if binary else _prediction_rows(development)
        eval_metrics = assessment if binary else _prediction_rows(assessment)
        dev_population = _population(dev_metrics, binary=binary)
        eval_population = _population(eval_metrics, binary=binary)
        curve = e004a_analysis._curve(dev_population)
        threshold, reject_all = e004a_analysis._choose_threshold(curve, ERROR_TARGET)
        target = _risk(eval_population, threshold) if not reject_all else None
        eval_curve = e004a_analysis._curve(eval_population)
        idx60 = min(int(np.searchsorted(eval_curve["coverage"], .60)), len(eval_curve["coverage"]) - 1)
        metrics = prediction_metrics(eval_metrics, 2 if binary else 4)["track_weighted"]
        oof.extend(eval_metrics)
        cutoff_population.append((eval_population["track_count"],
            0. if target is None else target["accepted_mass"],
            0. if target is None else target["error_mass"]))
        fold_results.append({"fold": row["fold"], "budget": row["budget"],
            "evaluation_tracks": len(assessment), "validation_tracks": len(development),
            "macro_f1": metrics["macro_f1"], "error_at_60pct_coverage": float(eval_curve["error"][idx60]),
            "coverage_at_5pct_cutoff": 0. if target is None else target["coverage"],
            "error_at_5pct_cutoff": None if target is None else target["error"],
            "cutoff": threshold, "reject_all": reject_all})
    pooled = prediction_metrics(oof, 2 if binary else 4)["track_weighted"]
    pooled_pop = _population(oof, binary=binary)
    pooled_curve = e004a_analysis._curve(pooled_pop)
    idx60 = min(int(np.searchsorted(pooled_curve["coverage"], .60)), len(pooled_curve["coverage"]) - 1)
    total, accepted, errors = np.asarray(cutoff_population).sum(axis=0)
    f1 = np.asarray([row["macro_f1"] for row in fold_results])
    e60 = np.asarray([row["error_at_60pct_coverage"] for row in fold_results])
    coverage5 = np.asarray([row["coverage_at_5pct_cutoff"] for row in fold_results])
    errors5 = np.asarray([row["error_at_5pct_cutoff"] for row in fold_results], dtype=object)
    observed_errors5 = np.asarray([value for value in errors5 if value is not None], dtype=np.float64)
    return {"folds": fold_results,
        "fold_mean_sd": {"macro_f1": _mean_sd(f1), "error_at_60pct_coverage": _mean_sd(e60),
            "coverage_at_5pct_cutoff": _mean_sd(coverage5),
            "error_at_5pct_cutoff": _mean_sd(observed_errors5)},
        "pooled_oof": {"macro_f1": pooled["macro_f1"],
            "error_at_60pct_coverage": float(pooled_curve["error"][idx60]),
            "coverage_at_5pct_cutoff": None if accepted == 0 else float(accepted / total),
            "error_at_5pct_cutoff": None if accepted == 0 else float(errors / accepted),
            "tracks": len(oof), "gt_timesteps": int(sum(row["gt_valid"].sum() for row in oof))}}


def _mean_sd(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"mean": None, "sd": None}
    return {"mean": float(values.mean()),
            "sd": float(values.std(ddof=1)) if len(values) > 1 else None}


def run(args):
    output = args.output.resolve()
    if output.exists() and not args.resume:
        raise FileExistsError(f"Use a fresh output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    _write(status_path, {"status": "incomplete", "experiment": "E006c",
        "kind": "five-fold split sensitivity", "held_out_tests": False})
    loaded, checkpoint_evidence = _load_inputs(args)
    reference = loaded["road-waymo"]
    fold_groups, folds = _plan_folds(reference, args.fold_seed)
    plan = {"experiment": "E006c", "kind": "five-fold split sensitivity",
        "fold_seed": args.fold_seed, "fit_seed": FIT_SEED, "fits_per_source": FOLDS,
        "fitting_tracks": FIT_BUDGET, "timestamp_grouped": True,
        "assignment": "greedy track-balanced timestamp groups, largest groups first, seeded tie order",
        "fold_roles": "evaluation=i, validation=(i+1)%5, fitting=remaining three folds",
        "fit_sampling": "E006c recording-round-robin, draw seed equal to evaluation fold",
        "folds": folds,
        "fold_population": [{"fold": index, "groups": len(groups),
            "tracks": len(_fold_rows(reference, groups))} for index, groups in enumerate(fold_groups)],
        "checkpoint_evidence": checkpoint_evidence, "audit_sha256": AUDIT_SHA256,
        "held_out_tests": False}
    fold_plan_path = output / "fold-plan.json"
    if fold_plan_path.exists() and args.resume:
        if json.loads(fold_plan_path.read_text()) != plan:
            raise ValueError("Existing fold plan differs from the requested cached inputs")
    elif fold_plan_path.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    else:
        _write(fold_plan_path, plan)
    all_results = {"four_state": {}, "binary": {}}
    for source in SOURCES:
        rows = loaded[source]
        checkpoint_path = args.inputs_root / "E005/runs" / Path(CHECKPOINTS[source]).relative_to("E005/runs")
        head = _checkpoint_head(checkpoint_path)
        all_results["four_state"][source] = {"zero": [], "fit_100": []}
        all_results["binary"][source] = {"zero": [], "fit_100": []}
        for fold in folds:
            evaluation = _fold_rows(rows, set(fold["evaluation_groups"]))
            development = _fold_rows(rows, set(fold["validation_groups"]))
            fit_pool = _fold_rows(rows, set(fold["fit_groups"]))
            selected_ids = set(fold["fit_track_locators"])
            fit_rows = sorted((row for row in fit_pool if row["locator"] in selected_ids),
                              key=lambda row: row["locator"])
            if len(fit_rows) != FIT_BUDGET:
                raise ValueError("Fold fit pool cannot supply 100 tracks")
            if len(fit_rows) != len({row["locator"] for row in fit_rows}):
                raise ValueError("Repeated tracks in fold fit draw")
            attempt = output / source / f"fold-{fold['evaluation_fold']:02d}"
            attempt.mkdir(parents=True, exist_ok=True)
            source_logits = _prediction_rows(rows, use_source_logits=True)
            manifest = {"source_checkpoint_sha256": checkpoint_evidence[source]["sha256"],
                "source_head": {"state_sha256": e004a_run._head_digest(head["weight"], head["bias"])},
                "normalization": checkpoint_evidence[source]["normalization"],
                "derived_features": {"training": {"sha256": checkpoint_evidence[source]["feature_sha256"]["training"]},
                                     "validation": {"sha256": checkpoint_evidence[source]["feature_sha256"]["development"]}}}
            cache = {"head": head, "manifest": manifest, "root": output / source,
                     "source_validation": source_logits}
            fold_plan = {"population": {
                "development": e004a_run._population_summary(development),
                "development_calibration": e004a_run._population_summary(development),
                "assessment": e004a_run._population_summary(evaluation),
                "assessment_audit": e004a_run._population_summary(evaluation)},
                "protocol": {"fold": fold["evaluation_fold"]}}
            e004a_run.shared_run.write_json(attempt / "subset-plans.json", fold_plan)
            zero_dir = attempt / "original-head"
            zero_metrics_path = zero_dir / "zero-source-head/selected-metrics.json"
            if not zero_metrics_path.is_file():
                if zero_dir.exists():
                    raise ValueError(f"Incomplete existing zero-head evaluation at {zero_dir}")
                zero_dir.mkdir()
                e004a_run._evaluate_zero(zero_dir, cache, development, evaluation,
                    fold_plan, True, experiment="E006c-split-sensitivity")
            elif json.loads(zero_metrics_path.read_text()).get("status") != "complete":
                raise ValueError(f"Incomplete existing zero-head evaluation at {zero_dir}")
            zero_predictions = load_predictions(zero_dir / "zero-source-head/assessment-predictions.npz")
            zero_dev = load_predictions(zero_dir / "zero-source-head/development-predictions.npz")
            zero_record = {"fold": fold["evaluation_fold"], "budget": 0,
                "development": zero_dev, "assessment": zero_predictions}

            plan_row = {"budget": FIT_BUDGET, "draw": fold["evaluation_fold"],
                "selected_tracks": [{"locator": row["locator"]} for row in fit_rows]}
            e004a_run.shared_run.write_json(attempt / "subset-plans.json", fold_plan | {"fit": plan_row})
            # `_run_one` creates its fit directory from its plan, so use a dedicated parent.
            fit_parent = attempt / "fit"
            selected_dir = fit_parent / f"budget-0100-draw-{fold['evaluation_fold']:02d}"
            fit_metrics_path = selected_dir / "selected-metrics.json"
            if fit_metrics_path.is_file():
                if json.loads(fit_metrics_path.read_text()).get("status") != "complete":
                    raise ValueError(f"Incomplete existing head fit at {selected_dir}")
            elif selected_dir.exists():
                raise ValueError(f"Incomplete existing head fit at {selected_dir}")
            else:
                fit_parent.mkdir(exist_ok=True)
                e004a_run._run_one(fit_parent, cache, fit_rows, development, evaluation,
                    plan_row, fold_plan, torch.device("cpu"), False, True,
                    experiment="E006c-split-sensitivity", run_name_prefix="e006c-fold",
                    source=source, target="euro-pvi", wandb_enabled=False)
            fit_predictions = load_predictions(selected_dir / "assessment-predictions.npz")
            fit_dev = load_predictions(selected_dir / "development-predictions.npz")
            fitted_record = {"fold": fold["evaluation_fold"], "budget": FIT_BUDGET,
                "development": fit_dev, "assessment": fit_predictions,
                "fit_tracks": [row["locator"] for row in fit_rows]}
            for record in (zero_record, fitted_record):
                bin_name = "fit_100" if record["budget"] else "zero"
                four_dev = _prediction_rows(record["development"])
                four_assessment = _prediction_rows(record["assessment"])
                for task, development_rows, assessment_rows in (
                    ("four_state", four_dev, four_assessment),
                    ("binary", _prediction_rows(record["development"], binary=True),
                     _prediction_rows(record["assessment"], binary=True))):
                    all_results[task].setdefault(source, {}).setdefault(bin_name, []).append({
                        "fold": fold["evaluation_fold"], "budget": record["budget"],
                        "development": development_rows,
                        "assessment": assessment_rows})
        for budget_name in ("zero", "fit_100"):
            four_rows = all_results["four_state"][source][budget_name]
            binary_rows = all_results["binary"][source][budget_name]
            four_summary = _fold_summary(four_rows)
            binary_summary = _fold_summary(binary_rows, binary=True)
            _write(output / source / f"summary-{budget_name}.json", {
                "source": source, "budget": 0 if budget_name == "zero" else FIT_BUDGET,
                "four_state": four_summary, "binary": binary_summary})
            all_results["four_state"].setdefault("summary", {}).setdefault(source, {})[budget_name] = four_summary
            all_results["binary"].setdefault("summary", {}).setdefault(source, {})[budget_name] = binary_summary

    _write(output / "summary.json", {"status": "complete", "experiment": "E006c",
        "kind": "five-fold split sensitivity", "fold_seed": args.fold_seed,
        "fit_seed": FIT_SEED, "fit_budget": FIT_BUDGET, "error_target": ERROR_TARGET,
        "checkpoint_evidence": checkpoint_evidence, "four_state": all_results["four_state"]["summary"],
        "binary": all_results["binary"]["summary"],
        "road_zero_prediction_files": [str(output / "road-waymo" / f"fold-{index:02d}" /
            "original-head/zero-source-head/assessment-predictions.npz") for index in range(FOLDS)],
        "held_out_tests": False})
    _write(status_path, {"status": "complete", "experiment": "E006c",
        "kind": "five-fold split sensitivity", "fits": FOLDS * len(SOURCES),
        "held_out_tests": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-root", type=Path, default=INPUT_ROOT)
    parser.add_argument("--e006b-summary", type=Path, default=E006B_SUMMARY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold-seed", type=int, default=FOLD_SEED)
    parser.add_argument("--resume", action="store_true", help="Continue an incomplete matching fold plan")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
