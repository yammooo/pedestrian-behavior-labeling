#!/usr/bin/env python3
"""Replay the ROAD-fitted late-fusion heads on the saved Euro-PVI folds."""

import argparse
import json
from pathlib import Path
import runpy

import torch

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import predict
from pedestrian_behavior.experiments import e003b_run, e004a_run
from pedestrian_behavior.training import reload_checkpoint


late = runpy.run_path(str(Path(__file__).with_name("run-e005c-euro-pvi-late-fusion.py")))
e006c = late["e006c"]
write_json = late["_write"]
BASELINES = ("g-rgb", "g-utonia", "equal-probability-late-fusion", "road-waymo-full")
VARIANTS = ("linear-concat", "gated-probability")
MODEL_NAMES = dict(zip((*BASELINES, *VARIANTS), ("Track + RGB", "Track + LiDAR", "Equal averaging",
    "Full multimodal", "ROAD linear fusion", "ROAD gated fusion"), strict=True))


def summarize(folds, *, binary):
    converted = [row | {split: e006c._prediction_rows(row[split], binary=binary)
                         for split in ("development", "assessment")} for row in folds]
    summary = e006c._fold_summary(converted, binary=binary)
    summary["error_at_60pct_fold_matched"] = late["_fold_matched_coverage"](folds, binary=binary)
    if summary["pooled_oof"]["coverage_at_5pct_cutoff"] is None:
        summary["pooled_oof"]["coverage_at_5pct_cutoff"] = 0.
    return summary


def comparison_table(conditions):
    lines = ["| Labels | Model | Macro-F1 (%) | Error at 60% (%) | Coverage / error at validation cutoff (%) |",
             "|---|---|---:|---:|---:|"]

    def percent(value):
        return "—" if value is None else f"{value * 100:.2f}"

    for label, name in (("four_state", "Four-state"), ("binary", "Binary")):
        for variant, result in conditions.items():
            summary = result[label]
            pooled = summary["pooled_oof"]
            matched = summary["error_at_60pct_fold_matched"]["pooled_by_fold_cutoffs"]
            values = [percent(pooled["macro_f1"]), percent(matched["error"]),
                      percent(pooled["coverage_at_5pct_cutoff"] or 0.), percent(pooled["error_at_5pct_cutoff"])]
            lines.append(f"| {name} | {MODEL_NAMES[variant]} | {values[0]} | {values[1]} | {values[2]} / {values[3]} |")
    return "\n".join(lines) + "\n"


def run(output, target_run, fits):
    fit = late["_load_script"]("e005c_road_fusion_fit", "fit-e005c-road-fusion.py")
    torch.set_num_threads(2)
    manifest, arm_rows, heads = late["_load_features"](target_run / "features")
    plan_path = target_run / "evaluation/fold-plan.json"
    reference_path = target_run / "evaluation/summary.json"
    reference = json.loads(reference_path.read_text())
    if (reference["status"] != "complete" or reference["fold_plan_sha256"] != checksum(plan_path)
            or reference["arms"] != manifest["arms"]):
        raise ValueError("Saved E005c baselines do not match the target embeddings and folds")
    plan, folds = late["_folds"](plan_path, arm_rows["g-rgb"])
    output.mkdir(parents=True, exist_ok=False)
    conditions = {name: reference["conditions"][name]["0"] for name in BASELINES}
    fit_evidence = {}
    rows = fit.pack_rows(arm_rows["g-rgb"], arm_rows["g-utonia"])
    batches = e003b_run._batches(e003b_run.CachedTracks(rows), seed=0)
    device = torch.device("cpu")
    source_hashes = {arm: entry["checkpoint_sha256"] for arm, entry in manifest["arms"].items()}
    for variant in VARIANTS:
        path = fits / variant / "best.pt"
        model = fit.build_model(variant, heads["g-rgb"])
        checkpoint = reload_checkpoint(path, model, device)
        if checkpoint["config"]["source_checkpoint_sha256"] != source_hashes:
            raise ValueError(f"{variant} was fitted with different frozen checkpoints")
        predictions = predict(model, batches, device)
        late["e005"]._same_tracks(arm_rows["g-rgb"], predictions, variant)
        e004a_run._save_predictions(output / f"{variant}-predictions.npz", predictions)
        fold_rows = [{"fold": fold["evaluation_fold"], "budget": 0,
            "development": e006c._fold_rows(predictions, set(fold["validation_groups"])),
            "assessment": e006c._fold_rows(predictions, set(fold["evaluation_groups"]))} for fold in folds]
        conditions[variant] = {"four_state": summarize(fold_rows, binary=False),
                               "binary": summarize(fold_rows, binary=True)}
        fit_evidence[variant] = {"checkpoint": str(path.resolve()), "sha256": checksum(path),
                                 "source_validation_selection": checkpoint["selection"]}
    write_json(output / "fold-plan.json", plan)
    write_json(output / "summary.json", {"experiment": "E005c-road-trained-late-fusion", "status": "complete",
        "target_fit_tracks": 0, "validation_tracks_per_fold": 200, "error_target": late["ERROR_TARGET"],
        "fold_plan_sha256": checksum(plan_path), "reference_summary": str(reference_path.resolve()),
        "reference_summary_sha256": checksum(reference_path), "fits": fit_evidence, "conditions": conditions})
    table = comparison_table(conditions)
    (output / "comparison.md").write_text(table)
    print(table, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-run", type=Path, required=True)
    parser.add_argument("--fits", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.target_run, args.fits)
