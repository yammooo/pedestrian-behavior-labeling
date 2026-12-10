#!/usr/bin/env python3
"""Compare the fixed Euro-PVI crossing rule with ROAD at fold-matched coverage."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import runpy

import numpy as np
from PIL import Image

from pedestrian_behavior.evaluation import load_predictions
from pedestrian_behavior.experiments import e004a_analysis
from pedestrian_behavior.experiments.e006b_euro_pvi import CLASS_ID, EuroPVIAdapter
from pedestrian_behavior.experiments.e006c_head import AUDIT, DATASET, _check_audit


ROAD_CLASSES = (7, 8, 13, 14, 23, 24)


def road_points(directory, frame):
    with Image.open(directory / frame["road_seg"]) as image:
        mask = np.asarray(image)
    points = np.load(directory / frame["lidar"], allow_pickle=False)
    u, v = np.floor(points[:, 3:]).astype(int).T
    valid = (u >= 0) & (v >= 0) & (u < mask.shape[1]) & (v < mask.shape[0])
    return points[valid, :3][np.isin(mask[v[valid], u[valid]], ROAD_CLASSES)]


def rule_predictions(adapter, tracks):
    by_sequence = defaultdict(list)
    for row in tracks:
        locator = json.loads(row["locator"])
        sequence = f'{locator["split"]}/{locator["seq"]:04d}'
        by_sequence[sequence].append((row, str(locator["inst_id"])))
    result = {}
    for sequence, rows in by_sequence.items():
        native = adapter.load_sequence(sequence)
        frames = native["frames"]
        tracks_by_id = {track["track_id"]: track for track in native["tracks"]}
        sweeps = {}
        for row, instance in rows:
            track = tracks_by_id[instance]
            indices = np.asarray(track["frame_indices"])
            labels = [CLASS_ID[entry["label"]] if entry is not None else -100 for entry in track["rows"]]
            if (not np.array_equal(row["targets"], labels)
                    or not np.array_equal(row["gt_valid"], np.asarray(labels) >= 0)
                    or not np.array_equal(row.get("frame_indices", indices), indices)):
                raise ValueError(f"Native GT grid differs from saved predictions for {row['locator']}")
            result[row["locator"]] = decisions = []
            for frame_index in indices[row["gt_valid"]]:
                frame = frames[frame_index]
                agent = frame["agents_by_id"][instance]
                previous = frames.get(frame_index - 1, {}).get("agents_by_id", {}).get(instance)
                if previous is None or not all(frame.get(key) for key in ("rgb", "road_seg", "lidar")):
                    decisions.append(-1)
                    continue
                if frame_index not in sweeps:
                    sweeps[frame_index] = road_points(native["annotation_path"].parent, frame)
                moving = previous["pos"][:2] != agent["pos"][:2]
                nearby = np.square(sweeps[frame_index] - agent["cam_pos"]).sum(axis=1) <= 0.25
                decisions.append(int(moving and np.count_nonzero(nearby) > 5))
    return np.concatenate([result[row["locator"]] for row in tracks])


def weighted_counts(target, prediction, weights, accepted):
    accepted_crossing = accepted & (prediction == 1)
    crossing = target == 1
    return {
        "total": float(weights.sum()),
        "accepted": float(weights[accepted].sum()),
        "error": float(weights[accepted & (target != prediction)].sum()),
        "true_crossing": float(weights[crossing].sum()),
        "predicted_crossing": float(weights[accepted_crossing].sum()),
        "correct_crossing": float(weights[accepted_crossing & crossing].sum()),
    }


def metrics(counts):
    def ratio(a, b):
        return counts[a] / counts[b] if counts[b] else None

    return {"coverage": ratio("accepted", "total"), "error": ratio("error", "accepted"),
            "crossing_precision": ratio("correct_crossing", "predicted_crossing"),
            "crossing_correctly_accepted": ratio("correct_crossing", "true_crossing")}


def compare(tracks, adapter, binary_helpers):
    rule = rule_predictions(adapter, tracks)
    road = binary_helpers["binary_population"](binary_helpers["collapse_crossing"](tracks))
    target, weights = road["targets"], road["weights"]
    rule_counts = weighted_counts(target, rule, weights, rule >= 0)
    coverage = rule_counts["accepted"] / rule_counts["total"]
    curve = e004a_analysis._curve(road)
    index = min(int(np.searchsorted(curve["coverage"], coverage)), len(curve["threshold"]) - 1)
    cutoff = float(curve["threshold"][index])
    road_counts = weighted_counts(target, road["predicted"], weights,
                                 (road["scores"] >= cutoff) & (coverage > 0))
    return {"tracks": len(tracks), "frames": len(rule), "road_cutoff": cutoff,
            "rule": metrics(rule_counts), "road": metrics(road_counts),
            "counts": {"rule": rule_counts, "road": road_counts}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("predictions", type=Path, nargs="+", help="Original ROAD archives in fold order")
    args = parser.parse_args()
    _check_audit(args.audit, args.dataset)
    adapter = EuroPVIAdapter(args.dataset)
    binary_helpers = runpy.run_path(str(Path(__file__).with_name("plot-euro-pvi-paper.py")))
    folds = []
    locators = set()
    for path in args.predictions:
        tracks = load_predictions(path)
        ids = {row["locator"] for row in tracks}
        if len(ids) != len(tracks) or not ids.isdisjoint(locators):
            raise ValueError(f"Repeated evaluation track in {path}")
        locators.update(ids)
        folds.append({"predictions": str(path), **compare(tracks, adapter, binary_helpers)})
    pooled, fold_summary = {}, {}
    for method in ("rule", "road"):
        counts = {key: sum(fold["counts"][method][key] for fold in folds)
                  for key in folds[0]["counts"][method]}
        pooled[method] = metrics(counts)
        fold_summary[method] = {}
        for key in pooled[method]:
            values = [fold[method][key] for fold in folds if fold[method][key] is not None]
            fold_summary[method][key] = {
                "mean": float(np.mean(values)) if values else None,
                "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "folds": len(values),
            }
    with args.output.open("x") as stream:
        json.dump({"folds": folds, "pooled": pooled, "fold_summary": fold_summary}, stream,
                  indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
