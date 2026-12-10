#!/usr/bin/env python3
"""Replay the five-fold ROAD–LOKI probability ensemble on saved E006c logits."""

import json
from pathlib import Path
import runpy

import numpy as np

from pedestrian_behavior.evaluation import load_predictions
from pedestrian_behavior.experiments import e004a_analysis as risk


ROOT = Path("outputs/experiments/E006c")
OLD, NEW = ROOT / "split-sensitivity-20261205", ROOT / "split-budget-20261205"
OUTPUT = ROOT / "five-fold-ensemble-20261207"
REFERENCE = NEW / "report.json"
BUDGETS = (0, 25, 50, 100, 250)
SOURCES = ("road-waymo", "loki", "joint")
ENSEMBLE = "road-loki-ensemble"
LABELS = ("four_state", "binary")
COUNT_FIELDS = ("total_weight", "accepted_weight", "incorrect_weight",
                "labeled_frames", "accepted_frames")


def probabilities(logits):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] != 4 or not np.isfinite(logits).all():
        raise ValueError("Expected finite four-state logits")
    values = np.exp(logits - logits.max(axis=1, keepdims=True))
    return values / values.sum(axis=1, keepdims=True)


def verify_population(reference, candidate, context):
    left = {row["locator"]: row for row in reference}
    right = {row["locator"]: row for row in candidate}
    if len(left) != len(reference) or left.keys() != right.keys():
        raise ValueError(f"Track population mismatch: {context}")
    for locator, row in left.items():
        other = right[locator]
        if (row["group"] != other["group"]
                or not np.array_equal(row["targets"], other["targets"])
                or not np.array_equal(row["gt_valid"], other["gt_valid"])):
            raise ValueError(f"Labels, support, or frame grid differs for {locator}: {context}")


def ensemble_tracks(road, loki, context):
    verify_population(road, loki, context)
    loki_by_id = {row["locator"]: row for row in loki}
    floor = np.finfo(np.float64).tiny
    result = []
    for row in road:
        other = loki_by_id[row["locator"]]
        if row["logits"].shape != other["logits"].shape:
            raise ValueError(f"Logit support differs for {row['locator']}: {context}")
        mean = (probabilities(row["logits"]) + probabilities(other["logits"])) / 2
        result.append(row | {"logits": np.log(np.maximum(mean, floor)).astype(np.float32)})
    return result


def evaluate(development, assessment, *, binary, helpers, report_helpers, paths):
    dev = helpers["_population"](helpers["_prediction_rows"](development, binary=binary), binary=binary)
    test = helpers["_population"](helpers["_prediction_rows"](assessment, binary=binary), binary=binary)
    cutoff, reject_all = risk._choose_threshold(risk._curve(dev), .05)
    dev_accept = np.zeros(dev["frame_count"], bool) if reject_all else dev["scores"] >= cutoff
    test_accept = np.zeros(test["frame_count"], bool) if reject_all else test["scores"] >= cutoff
    validation = report_helpers["counts"](dev, dev_accept)
    evaluation = report_helpers["counts"](test, test_accept)
    if not reject_all and report_helpers["ratios"](validation)["error"] > .05 + 1e-12:
        raise ValueError("Selected validation cutoff exceeds 5% error")
    return {"validation_tracks": dev["track_count"], "evaluation_tracks": test["track_count"],
            "cutoff": cutoff, "reject_all": reject_all,
            "validation_at_cutoff": validation | report_helpers["ratios"](validation),
            "evaluation_at_cutoff": evaluation | report_helpers["ratios"](evaluation),
            "evaluation_error_at_60": report_helpers["at_fixed_coverage"](test),
            "prediction_archives": paths}


def pool(rows, key, report_helpers):
    counts = [{name: row[key][name] for name in COUNT_FIELDS} for row in rows]
    mass = report_helpers["pool"](counts)
    return mass | report_helpers["ratios"](mass)


def check(actual, expected, context, atol=1e-9):
    if actual is None or expected is None:
        if actual is not expected:
            raise ValueError(f"Reference differs for {context}: {actual} vs {expected}")
    elif not np.isclose(actual, expected, rtol=0, atol=atol):
        raise ValueError(f"Reference differs for {context}: {actual} vs {expected}")


def run(helpers, report_helpers):
    plan = json.loads((OLD / "fold-plan.json").read_text())
    reference = json.loads(REFERENCE.read_text())
    if len(plan["folds"]) != 5:
        raise ValueError("Expected the approved five-fold E006c plan")
    canonical, results = {}, {arm: {label: {} for label in LABELS}
                              for arm in (*SOURCES, ENSEMBLE)}

    for fold in plan["folds"]:
        index = fold["evaluation_fold"]
        for budget in BUDGETS:
            tracks, paths = {}, {}
            for source in SOURCES:
                location = report_helpers["folder"](OLD, NEW, source, budget, index)
                tracks[source], paths[source] = {}, {}
                for split in ("development", "assessment"):
                    path = location / f"{split}-predictions.npz"
                    rows = load_predictions(path)
                    groups = set(fold["validation_groups"] if split == "development"
                                 else fold["evaluation_groups"])
                    if len(rows) != 200 or {row["group"] for row in rows} != groups:
                        raise ValueError(f"Unexpected {split} population: {path}")
                    key = (index, split)
                    if key in canonical:
                        verify_population(canonical[key], rows, str(path))
                    else:
                        canonical[key] = rows
                    tracks[source][split], paths[source][split] = rows, str(path)

            tracks[ENSEMBLE], paths[ENSEMBLE] = {}, {}
            for split in ("development", "assessment"):
                tracks[ENSEMBLE][split] = ensemble_tracks(
                    tracks["road-waymo"][split], tracks["loki"][split],
                    f"fold {index}, budget {budget}, {split}")
                paths[ENSEMBLE][split] = [paths[source][split] for source in SOURCES[:2]]

            for arm in (*SOURCES, ENSEMBLE):
                for label in LABELS:
                    results[arm][label].setdefault(str(budget), []).append({
                        "fold": index, "budget": budget,
                        **evaluate(tracks[arm]["development"], tracks[arm]["assessment"],
                                   binary=label == "binary", helpers=helpers,
                                   report_helpers=report_helpers, paths=paths[arm]),
                    })

    summary = []
    for arm in (*SOURCES, ENSEMBLE):
        for budget in BUDGETS:
            row = {"source": arm, "budget": budget}
            for label in LABELS:
                folds = results[arm][label][str(budget)]
                fixed = [fold["evaluation_error_at_60"] for fold in folds]
                cutoff = [fold["evaluation_at_cutoff"] for fold in folds]
                validation = [fold["validation_at_cutoff"] for fold in folds]
                row[label + "_error_at_60"] = {
                    "folds": [{"fold": fold["fold"], "coverage": value["coverage"],
                               "error": value["error"]} for fold, value in zip(folds, fixed)],
                    "pooled": pool(folds, "evaluation_error_at_60", report_helpers),
                    "fold_range": [min(x["error"] for x in fixed), max(x["error"] for x in fixed)],
                }
                row[label + "_at_5pct_cutoff"] = {
                    "folds": [{"fold": fold["fold"], "cutoff": fold["cutoff"],
                               "reject_all": fold["reject_all"], "validation": fold["validation_at_cutoff"],
                               "evaluation": fold["evaluation_at_cutoff"]} for fold in folds],
                    "validation_pooled": pool([{"mass": item} for item in validation], "mass", report_helpers),
                    "evaluation_pooled": pool(folds, "evaluation_at_cutoff", report_helpers),
                }
            summary.append(row)

    checked_fixed, checked_cutoffs = compare(summary, results, reference)
    return {"metadata": {
                "experiment": "E006c", "kind": "five-fold ROAD–LOKI probability ensemble replay",
                "fold_plan": str(OLD / "fold-plan.json"), "reference_report": str(REFERENCE),
                "held_out_tests": False, "budgets": list(BUDGETS), "evaluation_tracks_pooled": 1000,
                "arms": {"road-waymo": "ROAD-Waymo", "loki": "LOKI", "joint": "Joint",
                         ENSEMBLE: "Equal-weight ROAD-Waymo + LOKI"},
                "ensemble": "Align by track locator and identical ordered target/GT-valid arrays; average four-way softmax probabilities 50/50; binary sums the first three probabilities and retains Crossing. Prediction archives omit explicit frame indices.",
                "track_weighting": "Each track has weight 1; evaluation fold weights are summed after each fold selects its own fixed-coverage or validation cutoff.",
                "cutoff_rule": "Maximum track-weighted validation coverage at <=5% error per arm, fold, budget, and label set; reject all if no nonempty prefix qualifies."},
            "reference_checks": {"status": "passed", "tolerance": 1e-9,
                                 "fixed_coverage_values": checked_fixed,
                                 "reference_cutoffs_and_evaluation_values": checked_cutoffs},
            "summary": summary, "results": results}


def compare(summary, results, reference):
    fixed_checks, cutoff_checks = 0, 0
    ref_summary = {(row["source"], row["budget"]): row for row in reference["summary"]}
    ref_cutoffs = {(row["source"], row["budget"]): row for row in reference["table_6"]}
    current_summary = {(row["source"], row["budget"]): row for row in summary}
    for source in SOURCES:
        for budget in BUDGETS:
            current, saved = current_summary[source, budget], ref_summary[source, budget]
            for label in LABELS:
                name = label + "_error_at_60"
                old_folds = {row["fold"]: row for row in saved[name]["folds"]}
                for row in current[name]["folds"]:
                    old = old_folds[row["fold"]]
                    for metric in ("coverage", "error"):
                        check(row[metric], old[metric], f"{source}/{budget}/{label}/fold {row['fold']} {metric}")
                        fixed_checks += 1
                for metric in ("coverage", "error"):
                    check(current[name]["pooled"][metric], saved[name]["pooled"][metric],
                          f"{source}/{budget}/{label}/pooled {metric}")
                    fixed_checks += 1
            if budget not in (0, 100):
                continue
            for label in LABELS:
                old_folds = {row["fold"]: row for row in ref_cutoffs[source, budget][label]["folds"]}
                for row in results[source][label][str(budget)]:
                    old = old_folds[row["fold"]]
                    check(row["cutoff"], old["cutoff"], f"{source}/{budget}/{label}/fold {row['fold']} cutoff")
                    if row["reject_all"] != old["reject_all"]:
                        raise ValueError(f"Reject-all reference differs for {source}/{budget}/{label}/{row['fold']}")
                    for metric in ("coverage", "error"):
                        check(row["evaluation_at_cutoff"][metric], old[metric],
                              f"{source}/{budget}/{label}/fold {row['fold']} cutoff {metric}")
                    cutoff_checks += 4
    return fixed_checks, cutoff_checks


def main():
    helpers = runpy.run_path(str(Path(__file__).with_name("run-e006c-split-sensitivity.py")))
    report_helpers = runpy.run_path(str(Path(__file__).with_name("report-e006c-fold-budgets.py")))
    plotting = runpy.run_path(str(Path(__file__).with_name("plot-euro-pvi-paper.py")))
    data = run(helpers, report_helpers)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "report.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    sources = (*plotting["SOURCES"], (ENSEMBLE, "ROAD + LOKI ensemble", "D", "-.", "#34834a"))
    figure = OUTPUT / "figures/error-at-60"
    plotting["plot"](data["summary"], fold_figure=figure, sources=sources)
    print(f"Wrote {OUTPUT / 'report.json'} and {figure}.png/.svg/.pdf")
    print(f"Reference checks: {data['reference_checks']}")


if __name__ == "__main__":
    main()
