#!/usr/bin/env python3
"""Compare zero-fit Euro-PVI logits for E007 domain, plain-CE and ROAD models."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import load_predictions
from pedestrian_behavior.experiments import e003b_run, e006c_head


PLAIN_FEATURES = Path("outputs/experiments/E007a/runs/euro-pvi-plain-ce-e6-20261127-093120/features/plain-ce-epoch6")
PLAIN_RUN = PLAIN_FEATURES.parents[1]
FOLD_REFERENCE = Path("outputs/experiments/E005/modality-ablation/e005c-fold-reference-20261205")
PLAIN_CHECKPOINT_SHA256 = "417e675174e60aab9b480102e41933d10f0a8014bc50ba5627689bc5e94d3f86"
PLAIN_PLAN_SHA256 = "556d549ea3fa45692974078e8a14ab8b922d553f45339d30bd31105aaa0f2de1"
SPLITS = ("training", "development", "assessment")
ERROR_TARGET = .05
FRAME_COUNT = 15606


def _load_script(name, filename):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


e005c = _load_script("e005c_euro_pvi_reference_helpers", "run-e005c-euro-pvi-late-fusion.py")
e006c = _load_script("e006c_split_sensitivity_helpers", "run-e006c-split-sensitivity.py")


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _same_tracks(left, right, context):
    e005c.e005._same_tracks(left, right, context)


def _load_plain(root):
    summary_path, provenance_path = PLAIN_RUN / "summary.json", PLAIN_RUN / "provenance.json"
    summary, provenance = json.loads(summary_path.read_text()), json.loads(provenance_path.read_text())
    model = summary.get("source_models", {}).get("plain-ce-epoch6", {})
    if (summary.get("status") != "complete" or summary.get("experiment") != "E007a-head-follow-up"
            or provenance.get("status") != "complete" or provenance.get("held_out_tests") is not False
            or summary.get("audit_sha256") != e006c_head.AUDIT_SHA256
            or model.get("epoch") != 6 or model.get("checkpoint_sha256") != PLAIN_CHECKPOINT_SHA256
            or provenance.get("source_checkpoints", {}).get("plain-ce-epoch6") != PLAIN_CHECKPOINT_SHA256
            or provenance.get("subset_plan_sha256") != PLAIN_PLAN_SHA256
            or summary.get("subset_plan", {}).get("sha256") != PLAIN_PLAN_SHA256
            or summary.get("encoder_sha256") != provenance.get("encoder_sha256")):
        raise ValueError("Saved E007a plain joint epoch-6 features have mismatched lineage")

    rows_by_split, evidence = {}, {}
    for split in SPLITS:
        path = root / f"{split}.npz"
        expected = {"experiment": "E007a", "checkpoint": "plain-ce-epoch6", "split": split,
            "checkpoint_sha256": PLAIN_CHECKPOINT_SHA256, "audit_sha256": e006c_head.AUDIT_SHA256,
            "subset_plan_sha256": PLAIN_PLAN_SHA256,
            "representation": "post-temporal-final-layernorm-128d",
            "normalization": "checkpoint source statistics", "dtype": "float32"}
        rows = e003b_run._load_cache(path, expected)
        if not rows or any(row["source_logits"].shape != (len(row["targets"]), 4)
                           or not np.isfinite(row["source_logits"]).all() for row in rows):
            raise ValueError(f"Invalid E007a plain source logits in {split}")
        rows_by_split[split] = rows
        evidence[split] = {"path": str(path.resolve()), "sha256": checksum(path), "tracks": len(rows),
            "gt_timesteps": int(sum(row["gt_valid"].sum() for row in rows))}
    return rows_by_split, evidence, summary, provenance


def _validate_population(rows_by_split):
    all_rows = []
    total_gt = 0
    for split, expected in e006c_head.EXPECTED.items():
        rows = rows_by_split[split]
        locators = [row["locator"] for row in rows]
        if len(locators) != expected["tracks"] or len(set(locators)) != len(locators):
            raise ValueError(f"Expected {expected['tracks']} unique {split} tracks")
        if len({row["group"] for row in rows}) != expected["groups"]:
            raise ValueError(f"Unexpected {split} timestamp-group count")
        gt_timesteps = sum(int(row["gt_valid"].sum()) for row in rows)
        if gt_timesteps != expected["gt_timesteps"]:
            raise ValueError(f"Unexpected {split} accepted-GT frame count: {gt_timesteps}")
        if any(not row["gt_valid"].any() for row in rows):
            raise ValueError(f"{split} contains a track without valid GT")
        all_rows.extend(rows)
        total_gt += gt_timesteps
    if len({row["locator"] for row in all_rows}) != 1000 or total_gt != FRAME_COUNT:
        raise ValueError(f"Expected 1,000 tracks × {FRAME_COUNT} accepted-GT frames")
    group_sets = [{row["group"] for row in rows_by_split[split]} for split in SPLITS]
    if any(left & right for index, left in enumerate(group_sets) for right in group_sets[index + 1:]):
        raise ValueError("Euro-PVI timestamp groups cross saved source splits")
    return {"tracks": len(all_rows), "gt_timesteps": total_gt,
        "timestamp_groups": {split: len(group_sets[index]) for index, split in enumerate(SPLITS)}}


def _load_domain_predictions(path, provenance_path, plain, summary):
    provenance = json.loads(provenance_path.read_text())
    digest = checksum(path)
    if (provenance.get("status") != "complete" or provenance.get("prediction_sha256") != digest
            or provenance.get("epoch") != 6
            or provenance.get("domain_head_in_checkpoint") is not False
            or provenance.get("audit_sha256") != e006c_head.AUDIT_SHA256
            or provenance.get("encoder_sha256") != summary.get("encoder_sha256")
            or provenance.get("tracks") != 1000 or provenance.get("gt_timesteps") != FRAME_COUNT):
        raise ValueError("Adversarial prediction archive provenance is incomplete or mismatched")
    checkpoint_path = provenance.get("checkpoint")
    if not checkpoint_path or provenance.get("checkpoint_sha256") is None:
        raise ValueError("Adversarial provenance lacks checkpoint evidence")
    if Path(checkpoint_path).is_file() and checksum(checkpoint_path) != provenance["checkpoint_sha256"]:
        raise ValueError("Adversarial checkpoint changed after extraction")
    rows = load_predictions(path)
    if (len(rows) != 1000 or len({row["locator"] for row in rows}) != 1000
            or sum(int(row["gt_valid"].sum()) for row in rows) != FRAME_COUNT
            or any(row["logits"].shape != (len(row["targets"]), 4)
                   or not np.isfinite(row["logits"]).all() for row in rows)):
        raise ValueError("Expected 1,000 finite four-state adversarial predictions over 15,606 frames")
    split_by_locator = {row["locator"]: split for split, tracks in plain.items() for row in tracks}
    by_split = {split: [] for split in SPLITS}
    for row in rows:
        if row["locator"] not in split_by_locator:
            raise ValueError(f"Adversarial archive has an unknown Euro-PVI locator: {row['locator']}")
        by_split[split_by_locator[row["locator"]]].append(row)
    for split in SPLITS:
        _same_tracks(plain[split], by_split[split], f"domain/plain {split}")
    population = _validate_population(by_split)
    return by_split, provenance, {"path": str(path.resolve()), "sha256": digest,
        "tracks": len(rows), "gt_timesteps": population["gt_timesteps"]}


def evaluate(args):
    if args.output.exists():
        raise FileExistsError(f"Use a fresh evaluation directory: {args.output}")
    plain, plain_files, plain_summary, _ = _load_plain(args.plain_features)
    population = _validate_population(plain)
    domain, domain_provenance, domain_file = _load_domain_predictions(
        args.domain_predictions, args.domain_provenance, plain, plain_summary)
    plan_path = args.fold_reference / "fold-plan.json"
    plan, folds = e005c._folds(plan_path, plain["training"] + plain["development"] + plain["assessment"])
    if plan.get("timestamp_grouped") is not True or plan.get("fitting_tracks") != 100:
        raise ValueError("Expected the saved E006c five-fold timestamp-grouped plan")

    condition_rows = {"domain-adversarial": [], "plain-ce-epoch6": [], "road-waymo": []}
    reference_evidence = []
    plain_predictions = {split: e006c._prediction_rows(plain[split], use_source_logits=True)
                         for split in SPLITS}
    for fold in folds:
        fold_id = fold["evaluation_fold"]
        dev_groups, eval_groups = set(fold["validation_groups"]), set(fold["evaluation_groups"])
        expected_dev = e006c._fold_rows(plain["training"] + plain["development"] + plain["assessment"], dev_groups)
        expected_eval = e006c._fold_rows(plain["training"] + plain["development"] + plain["assessment"], eval_groups)
        row = {"fold": fold_id, "budget": 0}
        for arm, source in (("domain-adversarial", domain), ("plain-ce-epoch6", plain_predictions)):
            all_rows = [track for split in SPLITS for track in source[split]]
            row[arm] = {
                "development": e006c._fold_rows(all_rows, dev_groups),
                "assessment": e006c._fold_rows(all_rows, eval_groups),
            }
            e005c._check_predictions(row[arm]["development"], expected_dev, fold, "development", arm)
            e005c._check_predictions(row[arm]["assessment"], expected_eval, fold, "assessment", arm)

        reference_dir = e005c._reference_path(args.fold_reference, fold_id, 0)
        references = {split: load_predictions(reference_dir / f"{split}-predictions.npz")
                      for split in ("development", "assessment")}
        for split, expected in (("development", expected_dev), ("assessment", expected_eval)):
            e005c._check_predictions(references[split], expected, fold, split, "ROAD zero-fit")
        road_row = {"fold": fold_id, "budget": 0, **references}
        for arm in ("domain-adversarial", "plain-ce-epoch6"):
            for split in ("development", "assessment"):
                _same_tracks(road_row[split], row[arm][split], f"{arm}/ROAD fold {fold_id} {split}")
        condition_rows["domain-adversarial"].append(row | {"development": row["domain-adversarial"]["development"],
            "assessment": row["domain-adversarial"]["assessment"]})
        condition_rows["plain-ce-epoch6"].append(row | {"development": row["plain-ce-epoch6"]["development"],
            "assessment": row["plain-ce-epoch6"]["assessment"]})
        condition_rows["road-waymo"].append(road_row)
        reference_evidence.append({"fold": fold_id, **{
            split: {"path": str((reference_dir / f"{split}-predictions.npz").resolve()),
                    "sha256": checksum(reference_dir / f"{split}-predictions.npz")} for split in references}})

    conditions = {}
    for arm, rows in condition_rows.items():
        four = e006c._fold_summary([item | {
            "development": e006c._prediction_rows(item["development"]),
            "assessment": e006c._prediction_rows(item["assessment"])} for item in rows])
        four["error_at_60pct_fold_matched"] = e005c._fold_matched_coverage(rows)
        binary = e006c._fold_summary([item | {
            "development": e006c._prediction_rows(item["development"], binary=True),
            "assessment": e006c._prediction_rows(item["assessment"], binary=True)} for item in rows], binary=True)
        binary["error_at_60pct_fold_matched"] = e005c._fold_matched_coverage(rows, binary=True)
        conditions[arm] = {"four_state": four, "binary": binary}

    args.output.mkdir(parents=True)
    _write(args.output / "summary.json", {"status": "complete", "experiment": "E007-domain-zero-fit",
        "kind": "zero-target-fitting Euro-PVI comparison", "arms": conditions,
        "protocol": {"fitting_tracks": 0, "folds": 5, "validation_tracks_per_fold": 200,
            "assessment_tracks_per_fold": 200, "error_target": ERROR_TARGET,
            "metrics": "track-weighted macro-F1; error at 60% coverage uses fold-specific assessment rank cutoffs then combines track weights; 5% cutoffs are selected separately by arm and fold on validation",
            "held_out_tests": False},
        "fold_plan": str(plan_path.resolve()), "fold_plan_sha256": checksum(plan_path),
        "road_waymo_reference_predictions": reference_evidence,
        "domain_predictions": domain_file,
        "domain_checkpoint": {key: domain_provenance[key] for key in
            ("checkpoint", "checkpoint_sha256", "epoch", "domain_head_in_checkpoint", "encoder_sha256")},
        "plain_features": plain_files, "population": population, "held_out_tests": False})


def _self_check():
    probabilities = np.array([[.70, .10, .10, .10], [.10, .10, .10, .70]], dtype=np.float32)
    rows = [{"locator": str(index), "archive": f"{index}.npz", "group": f"g{index}",
        "logits": np.log(probabilities[index:index + 1]), "targets": np.array([3 if index else 0]),
        "gt_valid": np.array([True]), "source_flags": {}} for index in range(2)]
    four = e006c._fold_summary([{"fold": 0, "budget": 0,
        "development": e006c._prediction_rows(rows), "assessment": e006c._prediction_rows(rows)}])
    binary_rows = e006c._prediction_rows(rows, binary=True)
    binary = e006c._fold_summary([{"fold": 0, "budget": 0,
        "development": binary_rows, "assessment": binary_rows}], binary=True)
    assert np.isclose(four["pooled_oof"]["macro_f1"], .5)
    assert np.isclose(binary["pooled_oof"]["macro_f1"], 1.)
    print("E007 zero-fit metric self-check passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain-predictions", type=Path)
    parser.add_argument("--domain-provenance", type=Path)
    parser.add_argument("--plain-features", type=Path, default=PLAIN_FEATURES)
    parser.add_argument("--fold-reference", type=Path, default=FOLD_REFERENCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-check", action="store_true", help="Run deterministic four-state and binary metric checks")
    args = parser.parse_args()
    if args.self_check:
        _self_check()
    else:
        if args.domain_predictions is None or args.domain_provenance is None or args.output is None:
            parser.error("--domain-predictions, --domain-provenance and --output are required")
        evaluate(args)


if __name__ == "__main__":
    main()
