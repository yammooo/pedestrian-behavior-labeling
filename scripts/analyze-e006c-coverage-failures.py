"""Compare ROAD and LOKI accepted errors on the saved E006c 100-track draws."""

import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from pedestrian_behavior.evaluation import load_predictions
from pedestrian_behavior.experiments.e004a_analysis import CLASS_NAMES, _choose_threshold, _curve, _metrics, _population


SOURCES = ("road-waymo", "loki")
DRAWS = range(5)
BUDGET = 100
ERROR_TARGET = 0.05
MATCHED_COVERAGE = 0.30


def saved_draws(run, source):
    summary = json.loads((run / "summary.json").read_text())
    rows = [row for row in summary["results"] if row["source"] == source and row["budget"] == BUDGET]
    if summary["status"] != "complete" or sorted(row["draw"] for row in rows) != list(DRAWS):
        raise ValueError(f"Expected five completed {source} draws at budget {BUDGET}")
    return {row["draw"]: row for row in rows}


def load_split(root, draw, split, counts):
    tracks = {
        source: load_predictions(root / source / f"budget-{BUDGET:04d}-draw-{draw:02d}" / f"{split}-predictions.npz")
        for source in SOURCES
    }
    road, loki = (tracks[source] for source in SOURCES)
    for left, right in zip(road, loki, strict=True):
        if (any(left[key] != right[key] for key in ("locator", "group"))
                or any(not np.array_equal(left[key], right[key]) for key in ("targets", "gt_valid"))):
            raise ValueError(f"Draw {draw} {split}: track identity, labels or masks differ")
    populations = {source: _population(rows) for source, rows in tracks.items()}
    if any((p["track_count"], p["frame_count"]) != counts for p in populations.values()):
        raise ValueError(f"Draw {draw} {split}: expected {counts} tracks and labeled frames")
    return populations


def cutoff_metrics(development, assessment, saved):
    threshold, reject_all = _choose_threshold(_curve(development), ERROR_TARGET)
    result = {"threshold": threshold, "reject_all": reject_all}
    for split, data in (("calibration", development), ("assessment", assessment)):
        accepted = np.zeros(data["frame_count"], dtype=bool) if reject_all else data["scores"] >= threshold
        result[split] = _metrics(data, accepted)
    checks = [result[key] == saved[key] for key in ("threshold", "reject_all")]
    for split in ("calibration", "assessment"):
        checks.extend(result[split][key] == saved[split][key] for key in ("coverage", "error", "accepted_frames"))
    if not all(checks):
        raise ValueError("Saved 5% calibration result did not replay")
    return result


def error_pairs(data, accepted):
    weights = data["weights"]
    accepted_weight = weights[accepted].sum()
    results = []
    for i, j in permutations(range(len(CLASS_NAMES)), 2):
        error = (data["targets"] == i) & (data["predicted"] == j)
        chosen = error & accepted
        total_weight = float(weights[error].sum())
        error_weight = float(weights[chosen].sum())
        results.append({
            "true": CLASS_NAMES[i], "predicted": CLASS_NAMES[j],
            "raw_frames": int(chosen.sum()), "tracks": int(np.unique(data["track"][chosen]).size),
            "groups": int(np.unique(data["group_ids"][chosen]).size),
            "all_error_frames": int(error.sum()), "all_error_weight": total_weight,
            "accepted_error_weight": error_weight,
            "accepted_fraction_of_pair": error_weight / total_weight if total_weight else None,
            "error_contribution": float(error_weight / accepted_weight),
        })
    return results


def confidence_by_class(data):
    wrong = data["targets"] != data["predicted"]
    result = {}
    for i, name in enumerate(CLASS_NAMES):
        result[name] = {}
        for label, mask in (("correct", ~wrong), ("wrong", wrong)):
            values = data["scores"][mask & (data["predicted"] == i)]
            result[name][label] = {"raw_frames": int(values.size),
                                   "median_score": float(np.median(values)) if values.size else None}
    return result


def road_on_loki_errors(road, loki, road_accepted, loki_accepted):
    road_correct = road["targets"] == road["predicted"]
    outcomes = {"correct": road_correct,
                "wrong_rejected": ~road_correct & ~road_accepted,
                "wrong_accepted": ~road_correct & road_accepted}
    results = []
    for i, j in permutations(range(len(CLASS_NAMES)), 2):
        frames = loki_accepted & (loki["targets"] == i) & (loki["predicted"] == j)
        if frames.any():
            results.append({"true": CLASS_NAMES[i], "predicted": CLASS_NAMES[j],
                            "road_outcomes": {
                                name: {"raw_frames": int((frames & mask).sum()),
                                       "weight": float(loki["weights"][frames & mask].sum())}
                                for name, mask in outcomes.items()}})
    return results


def analyze(runs, inputs):
    road_plan, loki_plan = ((runs[source] / "subset-plans.json").read_bytes() for source in SOURCES)
    if road_plan != loki_plan:
        raise ValueError("ROAD and LOKI subset plans differ")
    saved = {source: saved_draws(runs[source], source) for source in SOURCES}
    draws = []
    for draw in DRAWS:
        dev = load_split(inputs, draw, "development", (194, 3110))
        assessment = load_split(inputs, draw, "assessment", (469, 7190))
        models, accepted = {}, {}
        for source in SOURCES:
            data = assessment[source]
            curve = _curve(data)
            index = np.searchsorted(curve["coverage"], MATCHED_COVERAGE)
            cutoff = float(curve["threshold"][index])
            accepted[source] = data["scores"] >= cutoff
            metrics = _metrics(data, accepted[source])
            pairs = error_pairs(data, accepted[source])
            if not np.isclose(sum(row["error_contribution"] for row in pairs), metrics["error"], atol=1e-12):
                raise ValueError("Error contributions do not sum to accepted-label error")
            baseline = next(row for row in saved[source][draw]["coverage"]["targets"]
                            if row["error_target"] == ERROR_TARGET)
            models[source] = {
                "matched": {"threshold": cutoff, "metrics": metrics, "error_pairs": pairs},
                "calibrated": cutoff_metrics(dev[source], data, baseline),
                "confidence_by_predicted_class": confidence_by_class(data),
            }
        draws.append({"draw": draw, "models": models,
                      "road_on_loki_errors": road_on_loki_errors(
                          assessment["road-waymo"], assessment["loki"], accepted["road-waymo"], accepted["loki"])})
    return {"budget": BUDGET, "score": "maximum softmax probability",
            "matched_coverage_target": MATCHED_COVERAGE, "calibration_error_target": ERROR_TARGET,
            "subset_plan_sha256": hashlib.sha256(road_plan).hexdigest(),
            "runs": {source: str(runs[source]) for source in SOURCES}, "draws": draws}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("road_run", type=Path)
    parser.add_argument("loki_run", type=Path)
    parser.add_argument("--predictions", required=True, type=Path, help="Root of the ROAD and LOKI prediction trees")
    parser.add_argument("--output", required=True, type=Path, help="Fresh JSON file")
    args = parser.parse_args()
    result = analyze(dict(zip(SOURCES, (args.road_run, args.loki_run), strict=True)), args.predictions)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
