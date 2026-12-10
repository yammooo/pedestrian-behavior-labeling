#!/usr/bin/env python3
"""Vary calibration size for the original ROAD head on fixed Euro-PVI folds."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import load_predictions
from pedestrian_behavior.experiments import e004a_analysis as risk


RUN = Path("outputs/experiments/E006c/split-sensitivity-20261205")
SEED, DRAWS, TARGET = 20261205, 30, 0.05
BUDGETS = (100, 200, 400)


def load_folds(run):
    plan = json.loads((run / "fold-plan.json").read_text())
    source = plan["checkpoint_evidence"]["road-waymo"]
    if source["epoch"] != 15:
        raise ValueError("This diagnostic requires the original ROAD epoch-15 checkpoint")
    folds, inputs, seen = {}, {}, set()
    for fold in plan["folds"]:
        index = fold["evaluation_fold"]
        archive = run / "road-waymo" / f"fold-{index:02d}/original-head/zero-source-head"
        selected = json.loads((archive / "selected-metrics.json").read_text())
        if (selected["status"] != "complete" or selected["budget"] != 0
                or selected["selected_update"] != 0
                or selected["source_checkpoint_sha256"] != source["sha256"]):
            raise ValueError(f"Original ROAD head lineage differs in fold {index}")
        file = archive / "assessment-predictions.npz"
        tracks = load_predictions(file)
        locators = {row["locator"] for row in tracks}
        if len(tracks) != len(locators) or locators & seen:
            raise ValueError(f"Repeated evaluation track in fold {index}")
        if {row["group"] for row in tracks} != set(fold["evaluation_groups"]):
            raise ValueError(f"Evaluation groups differ from the saved plan in fold {index}")
        folds[index] = tracks
        inputs[index] = {"path": str(file), "sha256": checksum(file)}
        seen.update(locators)
    if set(folds) != set(range(5)) or len(seen) != 1000:
        raise ValueError("Expected five folds covering the original 1,000 tracks")
    return folds, source["sha256"], inputs


def spread(values):
    if not values:
        return None
    return {"median": float(np.median(values)), "min": float(min(values)), "max": float(max(values))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    folds, checkpoint_hash, inputs = load_folds(args.run)
    records, summaries = [], []
    for fold, tracks in sorted(folds.items()):
        assessment = risk._population(tracks)
        eval_groups = {row["group"] for row in tracks}
        pool = defaultdict(list)
        for other, candidates in folds.items():
            if other != fold:
                for row in candidates:
                    pool[row["group"]].append(row)
        if set(pool) & eval_groups:
            raise ValueError(f"Timestamp group leakage into evaluation fold {fold}")
        groups = sorted(pool)
        fold_records = defaultdict(list)
        for draw in range(DRAWS):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, fold, draw]))
            order = [groups[i] for i in rng.permutation(len(groups))]
            counts = np.cumsum([len(pool[group]) for group in order])
            for budget in BUDGETS:
                end = int(np.argmin(abs(counts - budget))) + 1
                selected = order[:end]
                calibration = risk._population([row for group in selected for row in pool[group]])
                threshold, reject_all = risk._choose_threshold(risk._curve(calibration), TARGET)
                applied = []
                for population in (calibration, assessment):
                    mask = (np.zeros(population["frame_count"], dtype=bool) if reject_all
                            else population["scores"] >= threshold)
                    applied.append(risk._metrics(population, mask))
                cal, ev = applied
                record = {"fold": fold, "budget": budget, "draw": draw, "groups": selected,
                          "tracks": int(counts[end - 1]), "threshold": threshold, "reject_all": reject_all,
                          "calibration_coverage": cal["coverage"], "calibration_error": cal["error"],
                          "coverage": ev["coverage"], "error": ev["error"]}
                fold_records[budget].append(record)
                records.append(record)
        for budget, draws in fold_records.items():
            errors = [row["error"] for row in draws if row["error"] is not None]
            summaries.append({"fold": fold, "budget": budget, "draws": len(draws),
                              "tracks": spread([row["tracks"] for row in draws]),
                              "coverage": spread([row["coverage"] for row in draws]),
                              "error": spread(errors), "at_or_below_target": sum(e <= TARGET for e in errors),
                              "reject_all": sum(row["reject_all"] for row in draws),
                              "empty_evaluation": sum(not row["reject_all"] and row["error"] is None
                                                      for row in draws)})

    output = args.run / "calibration-size.json"
    with output.open("x") as stream:
        json.dump({"source": "ROAD-Waymo", "source_epoch": 15, "checkpoint_sha256": checkpoint_hash,
                   "error_target": TARGET, "seed": SEED, "draws_per_fold_budget": DRAWS,
                   "sampling": "Whole groups in seeded order. Closest prefix to budget, shorter on ties.",
                   "prediction_inputs": inputs, "results": records, "summary": summaries},
                  stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(output)


if __name__ == "__main__":
    main()
