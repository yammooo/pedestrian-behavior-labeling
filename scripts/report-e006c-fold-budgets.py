#!/usr/bin/env python3
"""Replay selected E006c fold heads for Figure 2 and the calibrated class results."""

import argparse
import json
from pathlib import Path
import runpy

import numpy as np

from pedestrian_behavior.evaluation import load_predictions, prediction_metrics
from pedestrian_behavior.experiments import e004a_analysis as risk


ROOT = Path("outputs/experiments/E006c")
OLD = ROOT / "split-sensitivity-20261205"
NEW = ROOT / "split-budget-20261205"
COVERAGE = 0.60
LABELS = {"four_state": risk.CLASS_NAMES, "binary": ("NOT_CROSSING", "CROSSING")}


def folder(old, new, source, budget, fold):
    base = old / source / f"fold-{fold:02d}"
    if budget == 0:
        return base / "original-head/zero-source-head"
    fit = f"budget-{budget:04d}-draw-{fold:02d}"
    if budget == 100:
        return base / "fit" / fit
    return new / source / f"fold-{fold:02d}" / fit


def counts(population, accept):
    y, pred, weights = (population[key] for key in ("targets", "predicted", "weights"))
    return {"total_weight": float(weights.sum()), "accepted_weight": float(weights[accept].sum()),
            "incorrect_weight": float(weights[accept & (y != pred)].sum()),
            "labeled_frames": len(y), "accepted_frames": int(accept.sum())}


def ratios(mass):
    accepted = mass["accepted_weight"]
    return {"coverage": accepted / mass["total_weight"],
            "error": mass["incorrect_weight"] / accepted if accepted else None}


def pool(rows):
    return {key: sum(row[key] for row in rows) for key in rows[0]}


def at_fixed_coverage(population):
    curve = risk._curve(population)
    index = int(np.searchsorted(curve["coverage"], COVERAGE))
    threshold = float(curve["threshold"][index])
    mass = counts(population, population["scores"] >= threshold)
    return mass | ratios(mass) | {"threshold": threshold}


def class_counts(population, accept, labels):
    y, pred, weights = (population[key] for key in ("targets", "predicted", "weights"))
    result = {}
    for index, name in enumerate(labels):
        truth, prediction = y == index, pred == index
        result[name] = {"true_frames": int(truth.sum()), "true_weight": float(weights[truth].sum()),
                        "accepted_true_weight": float(weights[accept & truth].sum()),
                        "accepted_predicted_weight": float(weights[accept & prediction].sum()),
                        "correctly_accepted_weight": float(weights[accept & truth & prediction].sum())}
    return result


def pooled_classes(folds, labels, accepted_weight):
    result = {}
    for label in labels:
        row = pool([fold["classes"][label] for fold in folds])
        correct, truth = row["correctly_accepted_weight"], row["true_weight"]
        predicted = row["accepted_predicted_weight"]
        result[label] = row | {"coverage": row["accepted_true_weight"] / truth,
                               "precision": correct / predicted if predicted else None,
                               "correctly_accepted": correct / truth,
                               "accepted_prediction_share": predicted / accepted_weight}
    return result


def check_metric(actual, expected):
    if actual is None or expected is None:
        if actual is not expected:
            raise ValueError(f"Existing metric differs: {actual} vs {expected}")
    elif not np.isclose(actual, expected, rtol=0, atol=1e-10):
        raise ValueError(f"Existing metric differs: {actual} vs {expected}")


def report(old, new, helpers, plotting):
    previous = json.loads((old / "summary.json").read_text())
    plan = json.loads((old / "fold-plan.json").read_text())
    budget_rows, table6, road_classes = [], [], {}
    for source, *_ in plotting["SOURCES"]:
        for budget in plotting["BUDGETS"]:
            result = {"source": source, "budget": budget}
            calibrated = {"source": source, "budget": budget}
            for name, labels in LABELS.items():
                binary = name == "binary"
                old_condition = previous[name][source]["zero" if budget == 0 else "fit_100"] if budget in (0, 100) else None
                fixed_folds, calibrated_folds, assessment = [], [], []
                reference = {row["fold"]: row for row in old_condition["folds"]} if old_condition else {}
                for fold in plan["folds"]:
                    index = fold["evaluation_fold"]
                    archive = folder(old, new, source, budget, index) / "assessment-predictions.npz"
                    tracks = load_predictions(archive)
                    original = load_predictions(folder(old, new, source, 0, index) / archive.name)
                    plotting["verify_population"](original, tracks, str(archive))
                    if len(tracks) != 200 or {row["group"] for row in tracks} != set(fold["evaluation_groups"]):
                        raise ValueError(f"Unexpected evaluation fold in {archive}")
                    rows = helpers["_prediction_rows"](tracks, binary=binary)
                    assessment.extend(rows)
                    population = helpers["_population"](rows, binary=binary)
                    fixed_folds.append({"fold": index, "predictions": str(archive),
                                        **at_fixed_coverage(population)})
                    if old_condition:
                        saved = reference[index]
                        cutoff = saved["cutoff"]
                        accept = (np.zeros(population["frame_count"], dtype=bool) if saved["reject_all"]
                                  else population["scores"] >= cutoff)
                        mass = counts(population, accept)
                        values = ratios(mass)
                        check_metric(values["coverage"], saved["coverage_at_5pct_cutoff"])
                        check_metric(values["error"], saved["error_at_5pct_cutoff"])
                        row = {"fold": index, "cutoff": cutoff, "reject_all": saved["reject_all"],
                               "counts": mass, **values}
                        if budget == 100 and source == "road-waymo":
                            row["classes"] = class_counts(population, accept, labels)
                        calibrated_folds.append(row)
                macro_f1 = prediction_metrics(assessment, len(labels))["track_weighted"]["macro_f1"]
                total = pool([{key: row[key] for key in ("total_weight", "accepted_weight",
                              "incorrect_weight", "labeled_frames", "accepted_frames")} for row in fixed_folds])
                errors = [row["error"] for row in fixed_folds]
                result[name + "_error_at_60"] = {"folds": fixed_folds, "pooled": total | ratios(total),
                                                "fold_range": [min(errors), max(errors)], "macro_f1": macro_f1}
                if old_condition:
                    old_pool = old_condition["pooled_oof"]
                    check_metric(macro_f1, old_pool["macro_f1"])
                    mass = pool([row["counts"] for row in calibrated_folds])
                    values = ratios(mass)
                    check_metric(values["coverage"], old_pool["coverage_at_5pct_cutoff"])
                    check_metric(values["error"], old_pool["error_at_5pct_cutoff"])
                    calibrated[name] = {"pooled": mass | values, "folds": calibrated_folds}
                    if budget == 100 and source == "road-waymo":
                        road_classes[name] = pooled_classes(calibrated_folds, labels, mass["accepted_weight"])
            budget_rows.append(result)
            if budget in (0, 100):
                table6.append(calibrated)
    return {"summary": budget_rows, "table_6": table6, "road_100_per_class": road_classes,
            "coverage_target": COVERAGE, "fold_plan": str(old / "fold-plan.json"),
            "calibrated_cutoffs_source": str(old / "summary.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=OLD)
    parser.add_argument("--run", type=Path, default=NEW)
    args = parser.parse_args()
    helpers = runpy.run_path(str(Path(__file__).with_name("run-e006c-split-sensitivity.py")))
    plotting = runpy.run_path(str(Path(__file__).with_name("plot-euro-pvi-paper.py")))
    data = report(args.original, args.run, helpers, plotting)
    (args.run / "report.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    plotting["plot"](data["summary"], fold_figure=args.run / "figure-2")


if __name__ == "__main__":
    main()
