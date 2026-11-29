#!/usr/bin/env python3
"""Compare 100-track Euro-PVI adaptation depth from ROAD and LOKI checkpoints."""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import nn

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import predict, prediction_metrics, save_predictions
from pedestrian_behavior.experiments import e003b_run, e004a_analysis, e004a_run, e006c_head
from pedestrian_behavior.models.e005 import build_model
from pedestrian_behavior.training import fit, reload_checkpoint, save_checkpoint, seed_run


ROAD_RUN = Path("outputs/experiments/E006c/runs/euro-pvi-road-ce-e11-20261127-144813")
LOKI_RUN = Path("outputs/experiments/E006c/runs/euro-pvi-loki-head-adaptation-20261123-143333")
LOKI_CE_RUN = Path("outputs/experiments/E006c/runs/euro-pvi-loki-head-ce-20261129-154002")
ROAD_CHECKPOINT = Path("outputs/experiments/E005/runs/road-ce-e11-s0-20261127-144813/last.pt")
LOKI_CHECKPOINT = Path("outputs/experiments/E005/runs/loki-g-rgb-utonia-s0-20261118-074440/best.pt")
FEATURE_ROOTS = {"road-waymo": ROAD_RUN / "features/road-ce-epoch11",
                 "loki": LOKI_RUN / "features/loki"}
SOURCE_SHA256 = {
    "road-waymo": "ea6ca8f191063a6674ba03d526a6543e4aaeebf0620fa0ea89d593b7e5b42531",
    "loki": "7d630cedb0e2e80f3132be3af43270160c3c3144be15da13fdc7d152e69f3d6b",
}
SOURCE_HEAD_SHA256 = {
    "road-waymo": "856b6403a13e20b1a4c9634b68013d52bfca239bc36be5ba55fb2b33b1c999cf",
    "loki": "66122102cad2caaeab7d8d8553a00ca93172cd820ad02d9b0faab05dc4959a98",
}
PLAN_SHA256 = "556d549ea3fa45692974078e8a14ab8b922d553f45339d30bd31105aaa0f2de1"
MAX_UPDATES = 1100
CHECKS = (1, 5, 10, 25, 50, 100, *range(200, MAX_UPDATES + 1, 100))
FIT_BUDGET, DRAWS = 100, tuple(range(5))
ERROR_TARGET = .05
ARMS = ("head", "temporal-head", "lidar-head")


def _load_lidar_helpers():
    path = Path(__file__).with_name("run-e006c-lidar-adaptation.py")
    spec = importlib.util.spec_from_file_location("e006c_lidar_adaptation", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


lidar = _load_lidar_helpers()


class TemporalHead(nn.Module):
    """E003c-style temporal, final-norm and head readout over frozen fusion features."""

    def __init__(self, temporal, final_norm, head):
        super().__init__()
        self.temporal, self.final_norm, self.head = temporal, final_norm, head
        self.temporal.dropout.p = 0.

    def forward(self, inputs, lengths):
        valid = torch.arange(inputs.shape[1], device=inputs.device)[None, :] < lengths.to(inputs.device)[:, None]
        if not torch.isfinite(inputs[valid]).all():
            raise ValueError("Nonfinite E006e pre-temporal features")
        x = self.temporal(inputs.masked_fill(~valid[..., None], 0.), valid)
        return self.head(self.final_norm(x)).masked_fill(~valid[..., None], 0.)


def _write(path, value):
    e004a_run.shared_run.write_json(path, value)


def _load_source_evidence(outputs_root, e006b_run):
    road = json.loads((ROAD_RUN / "summary.json").read_text())
    loki = json.loads((LOKI_RUN / "summary.json").read_text())
    e006b_models, _, probe, tiny_path, e006b_summary = e006c_head._load_models(
        outputs_root, e006b_run, "cuda", sources=())
    del e006b_models
    if (road.get("status") != "complete" or road["subset_plan"]["sha256"] != PLAN_SHA256
            or loki.get("status") != "complete"
            or checksum(LOKI_RUN / "subset-plans.json") != PLAN_SHA256):
        raise ValueError("E006c source runs do not share the pinned plan/encoders")
    return {"road-waymo": road, "loki": loki}, probe, tiny_path, e006b_summary


def _load_checkpoint(source, path, summary):
    if checksum(path) != SOURCE_SHA256[source]:
        raise ValueError(f"Pinned {source} source checkpoint changed: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    evidence_key = "road-ce-epoch11" if source == "road-waymo" else "loki"
    evidence = summary[source]["source_models"][evidence_key]
    digest = e004a_run._head_digest(checkpoint["model_state"]["head.weight"].numpy(),
                                    checkpoint["model_state"]["head.bias"].numpy())
    expected_epoch = 11 if source == "road-waymo" else 14
    if (evidence.get("checkpoint_sha256") != SOURCE_SHA256[source]
            or evidence.get("source_head_sha256") != SOURCE_HEAD_SHA256[source]
            or digest != SOURCE_HEAD_SHA256[source] or checkpoint.get("epoch") != expected_epoch):
        raise ValueError(f"{source} checkpoint differs from E006c source evidence")
    return checkpoint, evidence


def _postnorm_identity(source, split, summary):
    if source == "road-waymo":
        return summary[source]["features"]["road-ce-epoch11"][split]["metadata"]
    return {"experiment": "E006c", "source": "loki", "split": split,
        "checkpoint_sha256": SOURCE_SHA256[source], "audit_sha256": e006c_head.AUDIT_SHA256,
        "representation": "post-temporal-final-layernorm-128d",
        "normalization": "checkpoint source statistics", "dtype": "float32"}


def _load_postnorm(source, root, summary, *, smoke=False):
    splits = ("training", "development") if smoke else ("training", "development", "assessment")
    result, entries = {}, {}
    for split in splits:
        path = root / f"{split}.npz"
        identity = _postnorm_identity(source, split, summary)
        rows = e003b_run._load_cache(path, identity)
        record = (summary[source]["features"]["road-ce-epoch11"][split] if source == "road-waymo"
                  else summary[source]["representation_caches"]["loki"][split])
        if checksum(path) != record["sha256"]:
            raise ValueError(f"{source} {split} post-LayerNorm cache changed")
        result[split] = rows
        entries[split] = {"path": str(path.resolve()), "sha256": record["sha256"], "tracks": len(rows)}
    return result, entries


def _split_samples(samples, memberships):
    rows = {"training": [], "development": [], "assessment": []}
    for sample in samples:
        split = memberships.get(sample["sequence"])
        if split is None:
            raise ValueError(f"Unassigned Euro-PVI sequence: {sample['sequence']}")
        rows[split].append(sample)
        sample["split"] = split
        sample["prediction_metadata"]["split"] = split
    return rows


def _capture_pretemporal(model, samples, device, output, source, audit_sha, plan_sha):
    captures = []
    hook = model.fusion.register_forward_hook(lambda _module, _inputs, value: captures.append(value))
    rows = {split: [] for split in ("training", "development", "assessment")}
    try:
        model.eval()
        with torch.inference_mode():
            for batch in lidar._batches(samples):
                logits = model(batch, mode="ordinary")
                if len(captures) != 1 or captures[0].shape != (*logits.shape[:2], 128):
                    raise ValueError("E006e fusion boundary did not produce B×T×128")
                features = captures.pop()
                for index, length in enumerate(batch["lengths"].tolist()):
                    meta = batch["prediction_metadata"][index]
                    row = {"features": features[index, :length].cpu().numpy().astype(np.float32),
                        "source_logits": logits[index, :length].cpu().numpy().astype(np.float32),
                        "targets": batch["targets"][index, :length].numpy().astype(np.int64),
                        "gt_valid": batch["gt_valid"][index, :length].numpy().astype(bool),
                        "locator": batch["locators"][index], "archive": batch["archives"][index],
                        "group": meta["capture_group"], "sequence": meta["sequence"],
                        "source_flags": {name: value[:length].copy()
                                         for name, value in meta["source_flags"].items()}}
                    rows[meta["split"]].append(row)
    finally:
        hook.remove()
    summaries = {}
    for split, tracks in rows.items():
        if not tracks:
            raise ValueError(f"E006e {source} extraction produced no {split} tracks")
        identity = {"experiment": "E006e", "source": source, "split": split,
            "checkpoint_sha256": SOURCE_SHA256[source], "audit_sha256": audit_sha,
            "subset_plan_sha256": plan_sha, "representation": "pre-temporal-fusion-128d",
            "normalization": "checkpoint source statistics", "dtype": "float32"}
        path = output / "features" / source / "pre-temporal" / f"{split}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        e003b_run._save_cache(path, tracks, identity)
        e003b_run._load_cache(path, identity)
        summaries[split] = {"path": str(path.resolve()), "sha256": checksum(path), "tracks": len(tracks)}
    return rows, summaries


def _metric_rows(rows):
    return [{"logits": row["source_logits"], "targets": row["targets"],
        "gt_valid": row["gt_valid"], "locator": row["locator"], "archive": row["archive"],
        "group": row["group"], "source_flags": row["source_flags"], "conditions": {}}
        for row in rows]


def _check_track_identity(left, right, label):
    by_id = {row["locator"]: row for row in right}
    if len(by_id) != len(right) or {row["locator"] for row in left} != set(by_id):
        raise ValueError(f"E006e {label} track populations differ")
    for row in left:
        other = by_id[row["locator"]]
        if (row["group"] != other["group"] or row["archive"] != other["archive"]
                or not np.array_equal(row["targets"], other["targets"])
                or not np.array_equal(row["gt_valid"], other["gt_valid"])):
            raise ValueError(f"E006e {label} label/mask identity differs: {row['locator']}")


def _fixed_coverage(rows):
    curve = e004a_analysis._curve(e004a_analysis._population(rows))
    result = {}
    for target in (.30, .60):
        index = min(int(np.searchsorted(curve["coverage"], target)), len(curve["coverage"]) - 1)
        result[str(target)] = {key: float(curve[key][index]) for key in ("coverage", "error", "threshold")}
    return result


def _selected_metrics(output, label, dev, assessment):
    directory = output / label
    directory.mkdir()
    for rows, name in ((dev, "development"), (assessment, "assessment")):
        for row in rows:
            row.setdefault("conditions", {})
            row.setdefault("source_flags", {})
        save_predictions(directory / f"{name}-predictions.npz", rows)
    coverage = e004a_analysis.analyze_checkpoint(dev, assessment, directory / "risk-analysis",
                                                  error_targets=(ERROR_TARGET,))
    metrics = prediction_metrics(assessment, len(e004a_run.CLASSES))
    return {"assessment_macro_f1": metrics["track_weighted"]["macro_f1"],
        "assessment_track_ce": metrics["track_ce"],
        "assessment_per_class": {key: metrics["track_weighted"][key]
                                 for key in ("precision", "recall", "f1", "support")},
        "coverage_at_5pct_development_error": coverage,
        "assessment_error_at_fixed_coverage": _fixed_coverage(assessment),
        "prediction_dir": str(directory.resolve())}


def _replay_loki_head_history(replay_root, draw, actual, smoke):
    if smoke:
        return None
    old = json.loads((replay_root / f"budget-0100-draw-{draw:02d}" / "history.json").read_text())
    expected = [row for row in old if row["optimizer_step"] <= MAX_UPDATES]
    keys = ("optimizer_step", "validation_f1", "validation_ce")
    if (len(actual) != len(expected) or any(
            any(a[key] != b[key] for key in ("optimizer_step",))
            or not np.allclose([a["validation_f1"], a["validation_ce"]],
                               [b["validation_f1"], b["validation_ce"]], rtol=1e-6, atol=1e-6)
            for a, b in zip(actual, expected, strict=True))):
        raise ValueError(f"LOKI head draw {draw} does not reproduce its E006c CE replay through update {MAX_UPDATES}")
    return {"reference_history": str((replay_root / f"budget-0100-draw-{draw:02d}" / "history.json").resolve()),
            "history_rows_compared": len(expected), "matches": True}


def _lidar_epoch(trainable):
    def operation(model, batches, optimizer, device, clip_norm, on_step=None, step_offset=0, updates=None):
        count = updates if updates is not None else 1
        for _ in range(count):
            lidar._update(model, next(batches), optimizer, trainable, device)
        return {"optimizer_steps": count}
    return operation


def _fit_one(source, arm, draw, fit_rows, dev_rows, assessment_rows, raw_rows,
             checkpoint, output, smoke=False):
    fit_dir = output / source / arm / ("smoke" if smoke else f"budget-0100-draw-{draw:02d}")
    fit_dir.mkdir(parents=True)
    seed_run(0)
    source_model = build_model(checkpoint["config"]["arm"], checkpoint["config"]["profile"])
    source_model.load_state_dict(checkpoint["model_state"], strict=True)
    if arm == "head":
        head = {"weight": source_model.head.weight.detach().cpu().numpy().copy(),
                "bias": source_model.head.bias.detach().cpu().numpy().copy()}
        model = e004a_run._new_head(head, "cpu")
        trainable = list(model.parameters())
        device = torch.device("cpu")
        train_rows, val_rows = fit_rows, dev_rows
        train_batches = e003b_run._batches(e003b_run.CachedTracks(train_rows), training=True, seed=0)
        predict_rows = lambda current, rows: predict(current, e003b_run._batches(
            e003b_run.CachedTracks(rows), seed=0), device)
        epoch_operation = e004a_run._fixed_update_epoch(e004a_run.SETTINGS["updates_per_check"])
    elif arm == "temporal-head":
        for parameter in source_model.parameters():
            parameter.requires_grad_(False)
        for module in (source_model.temporal, source_model.final_norm, source_model.head):
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        model = TemporalHead(source_model.temporal, source_model.final_norm, source_model.head).to("cpu").eval()
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        device = torch.device("cpu")
        train_batches = e003b_run._batches(e003b_run.CachedTracks(fit_rows), training=True, seed=0)
        predict_rows = lambda current, rows: predict(current, e003b_run._batches(
            e003b_run.CachedTracks(rows), seed=0), device)
        epoch_operation = e004a_run._fixed_update_epoch(e004a_run.SETTINGS["updates_per_check"])
    else:
        device = torch.device("cuda")
        model = source_model.to(device)
        trainable = lidar._set_trainable(model)
        train_batches = lidar._training_batches(raw_rows["training"])
        predict_rows = lambda current, rows: lidar._prediction_rows(current, rows, device)
        epoch_operation = _lidar_epoch(trainable)

    def validate(current):
        return prediction_metrics(predict_rows(current, dev_rows), len(e004a_run.CLASSES))

    best_ce = {"ce": None, "f1": None, "optimizer_step": None}

    def save_ce(_directory, current, evidence):
        validation = evidence["validation"]
        ce = validation["track_ce"]
        if best_ce["ce"] is None or ce < best_ce["ce"]:
            selection = {"ce": ce, "f1": validation["track_weighted"]["macro_f1"],
                         "optimizer_step": evidence["optimizer_step"]}
            save_checkpoint(fit_dir / "best-ce.pt", current, evidence | {"ce_selection": selection})
            best_ce.update(selection)

    checks = (1,) if smoke else CHECKS
    max_updates = checks[-1]
    settings = {"optimizer": lidar.OPTIMIZER, "max_updates": max_updates,
        "check_updates": [0, *checks], "stopping": "fixed update budget; no arm-dependent early stop",
        "clip_norm": lidar.CLIP_NORM, "batch_size": 64, "lidar_microbatch": lidar.MICROBATCH}
    fit_result = fit(model, train_batches, validate,
        torch.optim.AdamW(trainable, **lidar.OPTIMIZER), device, fit_dir,
        {"experiment": "E006e", "source": source, "arm": arm, "budget": len(fit_rows),
         "draw": draw, "source_checkpoint_sha256": SOURCE_SHA256[source],
         "source_head_sha256": SOURCE_HEAD_SHA256[source], "training_seed": 0, "settings": settings},
        lambda _row, _history: None, epochs=len(checks), patience=e004a_run.SETTINGS["patience_checks"],
        clip_norm=lidar.CLIP_NORM, initial_candidate=True,
        epoch_operation=epoch_operation, check_updates=checks,
        patience_updates=max_updates + 1, checkpoint_callback=save_ce)
    e004a_run.shared_run.write_json(fit_dir / "history.json", fit_result["history"])

    results = {}
    for label, path, selection in (
            ("best-f1", fit_dir / "best.pt", fit_result["selection"]),
            ("best-ce", fit_dir / "best-ce.pt", best_ce)):
        checkpoint_meta = reload_checkpoint(path, model, device)
        dev = predict_rows(model, dev_rows)
        assessment = predict_rows(model, assessment_rows)
        measured = _selected_metrics(fit_dir, label, dev, assessment)
        results[label] = {"selected_update": selection["optimizer_step"],
            "development_selection": selection.copy(), "assessment": measured,
            "checkpoint": str(path.resolve())}
        _write(fit_dir / f"{label}-metrics.json", results[label])
    return {"source": source, "arm": arm, "budget": len(fit_rows), "draw": draw,
        "history_rows": len(fit_result["history"]), "actual_updates": max_updates,
        "stopping_reason": fit_result["stopping_reason"], "trainable_parameters": sum(p.numel() for p in trainable),
        "history": str((fit_dir / "history.json").resolve()), "fit_dir": str(fit_dir.resolve()),
        "best_f1": results["best-f1"], "best_ce": results["best-ce"]}


def _load_plan(path, training_rows, groups):
    if checksum(path) != PLAN_SHA256:
        raise ValueError("E006e must use the pinned E006c 100-track draws")
    return e006c_head._load_saved_subset_plan(path, training_rows,
        groups["fit"], groups["development"], groups["assessment"])


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("E006e native feature extraction and LiDAR fitting require CUDA")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh E006e output directory: {output}")
    torch.set_num_threads(2)
    seed_run(0)
    audit, cal_groups, fit_groups, dev_groups, assessment_groups = e006c_head._check_audit(args.audit, args.dataset)
    source_summary, probe, tiny_path, encoder_summary = _load_source_evidence(
        args.outputs_root, args.e006b_run)
    source_info = {}
    for source, path in (("road-waymo", args.road_checkpoint), ("loki", args.loki_checkpoint)):
        checkpoint, evidence = _load_checkpoint(source, path, source_summary)
        postnorm, postnorm_files = _load_postnorm(source, FEATURE_ROOTS[source], source_summary,
                                                  smoke=args.smoke)
        source_info[source] = {"checkpoint": checkpoint, "evidence": evidence,
            "postnorm": postnorm, "postnorm_files": postnorm_files,
            "path": str(path.resolve())}

    plan = None
    if not args.smoke:
        plan = _load_plan(args.subset_plan, source_info["loki"]["postnorm"]["training"],
            {"fit": fit_groups, "development": dev_groups, "assessment": assessment_groups})
        if checksum(LOKI_RUN / "subset-plans.json") != checksum(args.subset_plan):
            raise ValueError("Archived E006c LOKI plan differs from the pinned plan")
        ce_summary = json.loads((args.loki_head_replay / "summary.json").read_text())
        if (ce_summary.get("status") != "complete" or ce_summary.get("subset_plan_sha256") != PLAN_SHA256
                or ce_summary.get("source_checkpoint_sha256") != SOURCE_SHA256["loki"]):
            raise ValueError("Completed LOKI E006c CE replay is required as the head-only reference")

    output.mkdir(parents=True)
    _write(output / "status.json", {"status": "incomplete", "experiment": "E006e"})
    memberships = {}
    if args.smoke:
        groups = {}
        for name, sequence in zip(("fit", "development", "assessment"), e006c_head.SMOKE_SEQUENCES, strict=True):
            found = [tuple(group) for group in cal_groups if sequence in group]
            if len(found) != 1 or len(found[0]) != 1:
                raise ValueError("E006e smoke sequences must be separate calibration capture groups")
            groups[name] = found[0]
        for name, group in groups.items():
            memberships[group[0]] = {"fit": "training", "development": "development",
                                     "assessment": "assessment"}[name]
        input_groups, split_groups = list(groups.values()), groups
        plan_rows = None
    else:
        split_groups = {"fit": fit_groups, "development": dev_groups, "assessment": assessment_groups}
        for split, groups in (("training", fit_groups), ("development", dev_groups),
                              ("assessment", assessment_groups)):
            for group in groups:
                for sequence in group:
                    memberships[sequence] = split
        input_groups = cal_groups + assessment_groups
        plan_rows = {(row["budget"], row["draw"]): row for row in plan["runs"]}

    results, anchors, extraction = [], [], {}
    started = datetime.now(timezone.utc).isoformat()
    for source in ("road-waymo", "loki"):
        checkpoint = source_info[source]["checkpoint"]
        samples = lidar._records_for(args, input_groups, probe, tiny_path, checkpoint["normalization"])
        raw_split = _split_samples(samples, memberships)
        capture_model = build_model(checkpoint["config"]["arm"], checkpoint["config"]["profile"]).to(args.device).eval()
        capture_model.load_state_dict(checkpoint["model_state"], strict=True)
        pre_rows, pre_files = _capture_pretemporal(capture_model, samples, args.device,
            output, source, e006c_head.AUDIT_SHA256, PLAN_SHA256)
        del capture_model
        post_rows = source_info[source]["postnorm"]
        if args.smoke:
            smoke_groups = {json.dumps(list(group), separators=(",", ":")) for group in split_groups.values()}
            pre_rows = {split: [row for rows in pre_rows.values() for row in rows if row["group"] in smoke_groups
                                and memberships[json.loads(row["group"])[0]] == split]
                        for split in ("training", "development", "assessment")}
            post_all = [row for rows in post_rows.values() for row in rows]
            post_rows = {split: [row for row in post_all if row["group"] in smoke_groups
                                 and memberships[json.loads(row["group"])[0]] == split]
                         for split in ("training", "development", "assessment")}
        for split in ("training", "development", "assessment"):
            _check_track_identity(pre_rows[split], raw_split[split], f"{source} extracted {split}")
            if not args.smoke:
                found = e004a_run._population_summary(pre_rows[split])
                expected = e006c_head.EXPECTED[split]
                if (any(found[key] != expected[key] for key in ("tracks", "groups", "gt_timesteps"))
                        or len({row["sequence"] for row in pre_rows[split]}) != expected["sequences"]):
                    raise ValueError(f"{source} {split} differs from the frozen E006c population: {found}")
        # Source predictions supply the zero-fit anchor for this exact model and input extraction.
        anchor_dir = output / source / "zero-fit"
        anchor_dir.mkdir(parents=True)
        anchor_dev = _metric_rows(pre_rows["development"])
        anchor_assessment = _metric_rows(pre_rows["assessment"])
        anchors.append({"source": source, "metrics": _selected_metrics(anchor_dir, "original-head",
            anchor_dev, anchor_assessment), "fit_tracks": 0})
        extraction[source] = {"postnorm_feature_cache": source_info[source]["postnorm_files"],
                              "pretemporal_feature_cache": pre_files}

        if args.smoke:
            selection_rows = {"training": sorted(post_rows["training"], key=lambda row: row["locator"])[:1]}
            plan_draws = [(0, {"selected_tracks": [e004a_run._track_label_record(selection_rows["training"][0])]})]
        else:
            plan_draws = [(draw, plan_rows[FIT_BUDGET, draw]) for draw in DRAWS]

        for draw, plan_row in plan_draws:
            selected_ids = {row["locator"] for row in plan_row["selected_tracks"]}
            training_rows = {"head": post_rows["training"], "temporal-head": pre_rows["training"]}
            for arm in ARMS:
                fit_source_rows = raw_split["training"] if arm == "lidar-head" else training_rows[arm]
                by_locator = {row["locator"]: row for row in fit_source_rows}
                fit_rows = sorted((by_locator[locator] for locator in selected_ids if locator in by_locator),
                                  key=lambda row: row["locator"])
                if len(fit_rows) != len(selected_ids):
                    raise ValueError(f"{source} {arm} draw {draw} differs from the saved fitting tracks")
                for entry in plan_row["selected_tracks"]:
                    if entry != e004a_run._track_label_record(by_locator[entry["locator"]]):
                        raise ValueError(f"{source} {arm} draw {draw} selected-track labels differ")
                if arm == "head":
                    dev_rows, assessment_rows = post_rows["development"], post_rows["assessment"]
                elif arm == "temporal-head":
                    dev_rows, assessment_rows = pre_rows["development"], pre_rows["assessment"]
                else:
                    dev_rows, assessment_rows = raw_split["development"], raw_split["assessment"]
                if args.smoke:
                    dev_rows, assessment_rows = dev_rows[:1], assessment_rows[:1]
                raw_fit = {"training": fit_rows} if arm == "lidar-head" else {}
                result = _fit_one(source, arm, draw, fit_rows, dev_rows, assessment_rows,
                                  raw_fit, checkpoint, output, smoke=args.smoke)
                results.append(result)
                print(f"E006e {source}/{arm} draw {draw}: "
                      f"F1 update {result['best_f1']['selected_update']}, "
                      f"CE update {result['best_ce']['selected_update']}", flush=True)
        del samples, raw_split, pre_rows, post_rows
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not args.smoke:
        replay_rows = {(row["draw"], name): row[name] for row in ce_summary["results"]
                       for name in ("f1", "minimum_ce")}
        for result in results:
            if result["source"] == "loki" and result["arm"] == "head":
                ce_ref = replay_rows[result["draw"], "minimum_ce"]
                if result["best_ce"]["selected_update"] != ce_ref["selected_update"]:
                    raise ValueError(f"LOKI head CE update differs from the existing CE replay for draw {result['draw']}")

    summary = {"status": "complete", "experiment": "E006e", "kind": "native-smoke" if args.smoke else "matched-100-track-adaptation",
        "sources": {source: {"checkpoint": source_info[source]["path"],
            "checkpoint_sha256": SOURCE_SHA256[source], "source_head_sha256": SOURCE_HEAD_SHA256[source]}
            for source in source_info},
        "depths": list(ARMS), "budget": 1 if args.smoke else FIT_BUDGET,
        "draws": [0] if args.smoke else list(DRAWS), "anchors": anchors, "results": results,
        "features": extraction, "subset_plan": {"sha256": checksum(args.subset_plan),
            "path": str(args.subset_plan.resolve())},
        "protocol": {"fit_seed": 0, "optimizer": lidar.OPTIMIZER,
            "max_updates": 1 if args.smoke else MAX_UPDATES,
            "check_updates": [0, 1] if args.smoke else [0, *CHECKS],
            "checkpoint_selection": "lowest development track CE (earliest exact tie); best development F1 also retained",
            "development_calibration_tracks": 1 if args.smoke else 194,
            "assessment_tracks": 1 if args.smoke else 469,
            "assessment_used_for_selection_or_cutoffs": False,
            "assessment_used_for_retrospective_fixed_coverage": not args.smoke},
        "encoder_sha256": encoder_summary["encoder_sha256"],
        "output": str(output.resolve())}
    _write(output / "summary.json", summary)
    _write(output / "provenance.json", {"command": getattr(sys, "orig_argv", sys.argv),
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dataset": str(args.dataset.resolve()), "audit_sha256": checksum(args.audit),
        "subset_plan_sha256": checksum(args.subset_plan), "device": args.device,
        "loki_head_ce_replay": str(args.loki_head_replay.resolve()), "held_out_tests": False})
    _write(output / "status.json", {"status": "complete", "fits": len(results),
                                     "summary": str((output / "summary.json").resolve())})
    print(f"E006e complete: {output}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=e006c_head.DATASET)
    parser.add_argument("--audit", type=Path, default=e006c_head.AUDIT)
    parser.add_argument("--e006b-run", type=Path, default=e006c_head.E006B_RUN)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--subset-plan", type=Path, default=e006c_head.DEFAULT_SUBSET_PLAN)
    parser.add_argument("--road-checkpoint", type=Path, default=ROAD_CHECKPOINT)
    parser.add_argument("--loki-checkpoint", type=Path, default=LOKI_CHECKPOINT)
    parser.add_argument("--loki-head-replay", type=Path, default=LOKI_CE_RUN)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="Use three calibration sequences and one update")
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
