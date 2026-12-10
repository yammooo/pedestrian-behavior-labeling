#!/usr/bin/env python3
"""Prepare minimum-CE source metrics and shared Euro-PVI frozen features for the paper pass."""

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import load_predictions, prediction_metrics
from pedestrian_behavior.experiments import e003b_run, e005_run, e005_transfer, e006c_head
from pedestrian_behavior.models.e005 import build_model
from pedestrian_behavior.training import seed_run


PLAN_SHA256 = "556d549ea3fa45692974078e8a14ab8b922d553f45339d30bd31105aaa0f2de1"
REPRESENTATION = "post-temporal-final-layernorm-128d"
MODALITY_ARMS = ("g", "g-rgb", "g-utonia")
DEFAULT_TRAINING_ROOT = Path("outputs/experiments/E005/runs/modality-ablation-20261130-170414")
DEFAULT_ROAD_E11 = Path("outputs/experiments/E005/runs/road-ce-e11-s0-20261127-144813")
DEFAULT_LOKI_E8 = Path("outputs/experiments/E007/runs/loki-epoch8-ce-replay")
DEFAULT_PLAIN_E6 = Path("outputs/experiments/E005/runs/joint-plain-ce-e6-s0-20261127-093120")
DEFAULT_DOMAIN = Path("outputs/experiments/E007/runs/domain-adversarial-lambda03-full-20261208-110542")
DEFAULT_ROAD_FEATURES = Path(
    "outputs/experiments/E006c/runs/euro-pvi-road-ce-e11-20261127-144813/features/road-ce-epoch11")
DEFAULT_PLAIN_FEATURES = Path(
    "outputs/experiments/E007a/runs/euro-pvi-plain-ce-e6-20261127-093120/features/plain-ce-epoch6")
DEFAULT_ROAD_MODALITY_FEATURES = Path(
    "outputs/experiments/E005/modality-ablation/e005c-euro-pvi-late-fusion-20261207-182528/features")
DEFAULT_DOMAIN_PILOT = Path("outputs/experiments/E007/runs/domain-adversarial-lambda03-e6-20261207-160922")
DEFAULT_DOMAIN_EXTRACTION = Path("outputs/experiments/E007/runs/euro-pvi-zero-fit-20261208-103343/extraction")


def _load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


e005 = _load_script("paper_min_ce_e005_helpers", "evaluate-e005-modality-ablation-euro-pvi.py")
e007a = _load_script("paper_min_ce_e007a_helpers", "run-e007a-head.py")


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _state_sha256(checkpoint):
    digest = hashlib.sha256()
    for name, value in sorted(checkpoint["model_state"].items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _cache_encoders(config):
    provenance = config.get("cache", {}).get("provenance", {})
    result = {"dino": provenance.get("DINO", {}).get("checkpoint_sha256"),
              "tiny_utonia": provenance.get("Tiny-Utonia", {}).get("checkpoint_sha256")}
    if not all(isinstance(value, str) and value for value in result.values()):
        raise ValueError("ROAD modality runs lack pinned DINO/Tiny-Utonia cache lineage")
    return result


def _sequence(locator):
    value = json.loads(locator)
    return f"{value['split']}/{int(value['seq']):04d}"


def _binary_rows(rows):
    # Sum the three non-crossing class probabilities before measuring pooled binary F1.
    output = []
    for row in rows:
        logits = row["source_logits"].astype(np.float64)
        binary_logits = np.column_stack((np.logaddexp.reduce(logits[:, :3], axis=1), logits[:, 3]))
        output.append(row | {"logits": binary_logits.astype(np.float32),
                             "targets": (row["targets"] == 3).astype(np.int64)})
    return output


def _save_source_predictions(path, rows):
    if not rows or len({row["locator"] for row in rows}) != len(rows):
        raise ValueError("Source validation predictions must contain unique tracks")
    offsets = np.cumsum([0] + [len(row["targets"]) for row in rows], dtype=np.int64)
    np.savez_compressed(path, offsets=offsets,
        locators=np.asarray([row["locator"] for row in rows], dtype=np.str_),
        logits=np.concatenate([row["source_logits"] for row in rows]),
        targets=np.concatenate([row["targets"] for row in rows]),
        gt_valid=np.concatenate([row["gt_valid"] for row in rows]))


def _saved_source_rows(record):
    run = Path(record["run"])
    path = run / f"{record['source']}-validation" / "predictions.npz"
    selected_path = run / "best.pt"
    if not path.is_file() or not selected_path.is_file():
        return None
    selected = torch.load(selected_path, map_location="cpu", weights_only=True)
    if (_state_sha256(selected) != record["state_sha256"]
            or e005._canonical(selected.get("normalization"))
            != e005._canonical(record["checkpoint"].get("normalization"))):
        return None
    rows = load_predictions(path)
    if not rows or len({row["locator"] for row in rows}) != len(rows):
        raise ValueError(f"Saved {record['model_key']} source validation predictions are empty or duplicated")
    current = prediction_metrics(rows, 4)
    if not np.allclose([current["track_ce"], current["track_weighted"]["macro_f1"]],
            [record["source_validation"]["track_ce"], record["source_validation"]["macro_f1"]],
            rtol=1e-6, atol=1e-6):
        raise ValueError(f"Saved {record['model_key']} source logits do not match its checkpoint metrics")
    return [row | {"source_logits": row["logits"]} for row in rows]


def _record_min_ce_sources(training_root, encoders):
    records, _ = e005._load_new_checkpoints(training_root, encoders)
    selected = [row for row in records if row["selection"] == "best-ce"]
    if len(selected) != len(MODALITY_ARMS) * 2:
        raise ValueError("Expected ROAD and LOKI minimum-CE checkpoints for all three modality arms")
    for record in selected:
        history = json.loads((Path(record["run"]) / "history.json").read_text())
        chosen = min(history, key=lambda row: (row["validation_ce"], row["epoch"]))
        selection = record["checkpoint"].get("selection", {})
        if (chosen["epoch"] != record["checkpoint"]["epoch"]
                or selection.get("epoch") != chosen["epoch"]
                or not np.isclose(selection.get("ce"), chosen["validation_ce"], atol=1e-7, rtol=1e-7)):
            raise ValueError(f"Not the minimum source-validation CE checkpoint: {record['path']}")
        record["model_key"] = f"{record['source'].replace('-waymo', '')}-{record['arm']}-min-ce"
        record["state_sha256"] = _state_sha256(record["checkpoint"])
    return {row["model_key"]: row for row in selected}, records


def _source_table(args, source_records, output, device):
    table, results = [], {}
    torch.set_num_threads(2)
    for key, record in source_records.items():
        source, arm = record["source"], record["arm"]
        rows = _saved_source_rows(record)
        reused_predictions = rows is not None
        if rows is None:
            recorded_cache = Path(record["config"].get("cache", {}).get("path", ""))
            cache = (args.road_cache or recorded_cache) if source == "road-waymo" else recorded_cache
            fast = (device == "cuda" and record["config"].get("execution_profile") == "aalto-fast")
            allocator_cap = e005_run.enable_aalto_fast(arm, device) if fast else None
            prepared = e005_run.assembly(SimpleNamespace(outputs_root=args.outputs_root, source=source, arm=arm,
                cache=cache, aalto_fast=fast, allocator_cap_bytes=allocator_cap, device=device))
            try:
                if prepared["normalization"] != record["checkpoint"]["normalization"]:
                    raise ValueError(f"{key} source validation normalization changed")
                if prepared["config"]["cache"]["manifest_sha256"] != record["config"]["cache"]["manifest_sha256"]:
                    raise ValueError(f"{key} source validation cache differs from checkpoint lineage")
                if device == "cuda" and prepared["config"]["profile"] != record["config"]["profile"]:
                    raise ValueError(f"{key} source validation model profile differs from checkpoint lineage")
                model = build_model(arm, record["config"]["profile"]).to(device).eval()
                model.load_state_dict(record["checkpoint"]["model_state"], strict=True)
                model.requires_grad_(False)
                dataset = prepared["dataset"](source, "validation")
                rows = e005_transfer._extract_embedding_records(
                    model, prepared["batches"](dataset, seed=0), device, mode=None)
            finally:
                prepared["close"]()
        predictions = [row | {"logits": row["source_logits"]} for row in rows]
        metrics = prediction_metrics(predictions, 4)
        saved = record["source_validation"]
        if not np.allclose([metrics["track_ce"], metrics["track_weighted"]["macro_f1"]],
                [saved["track_ce"], saved["macro_f1"]], rtol=1e-6, atol=1e-6):
            raise ValueError(f"{key} source-validation predictions do not match the selected checkpoint")
        binary = prediction_metrics(_binary_rows(rows), 2)
        prediction_path = output / "source-validation" / f"{key}.npz"
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        _save_source_predictions(prediction_path, rows)
        item = {"model_key": key, "source": source, "arm": arm, "selection": record["selection"],
            "checkpoint_path": record["path"], "checkpoint_sha256": record["sha256"],
            "state_sha256": record["state_sha256"], "epoch": record["checkpoint"]["epoch"],
            "tracks": len(rows), "gt_timesteps": int(sum(row["gt_valid"].sum() for row in rows)),
            "four_state_macro_f1": metrics["track_weighted"]["macro_f1"],
            "four_state_track_ce": metrics["track_ce"],
            "pooled_binary_macro_f1": binary["track_weighted"]["macro_f1"],
            "predictions": str(prediction_path.resolve()), "predictions_sha256": checksum(prediction_path),
            "reused_source_logits": reused_predictions,
            "source_prediction_archive": str((Path(record["run"]) / f"{source}-validation" /
                "predictions.npz").resolve()) if reused_predictions else None,
            "source_prediction_archive_sha256": checksum(Path(record["run"]) / f"{source}-validation" /
                "predictions.npz") if reused_predictions else None}
        results[key] = item
        table.append(item)
        print(f"Source validation {key}: F1={item['four_state_macro_f1']:.4f}, "
              f"CE={item['four_state_track_ce']:.5f}, binary F1={item['pooled_binary_macro_f1']:.4f}", flush=True)
    columns = ("model_key", "source", "arm", "epoch", "checkpoint_sha256", "tracks", "gt_timesteps",
               "four_state_macro_f1", "four_state_track_ce", "pooled_binary_macro_f1")
    with (output / "source-modality-table.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: row[column] for column in columns} for row in table)
    return results


def _control_record(key, run, reference, epoch, device, source, selection):
    model_info, evidence = e007a._load_control(run, reference, epoch, device)
    checkpoint = model_info["checkpoint"]
    path = Path(evidence["checkpoint"])
    if source == "road-waymo":
        history = json.loads((run / "history.json").read_text())
        minimum = min(history, key=lambda row: (row["validation_ce"], row["epoch"]))
        if minimum["epoch"] != epoch:
            raise ValueError(f"ROAD full replay epoch {epoch} is not the minimum-CE source checkpoint")
    return {"model_key": key, "path": str(path.resolve()), "run": str(run.resolve()),
        "sha256": evidence["checkpoint_sha256"], "source": source, "arm": "g-rgb-utonia",
        "selection": selection, "checkpoint": checkpoint, "config": model_info["config"],
        "source_validation": e005._validation(checkpoint), "state_sha256": _state_sha256(checkpoint)}


def _domain_record(run):
    path = run / "best-ce.pt"
    if not path.is_file():
        return None
    status = json.loads((run / "status.json").read_text())
    config = json.loads((run / "config.json").read_text())
    if (status.get("status") not in ("complete", "failed", "incomplete") or status.get("kind") == "gpu-smoke"
            or config.get("experiment") != "E007-domain-adversarial" or config.get("source") != "joint"
            or config.get("arm") != "g-rgb-utonia" or config.get("held_out_tests") is not False
            or config.get("smoke_limits") is not None or config.get("settings", {}).get("epochs") != 100):
        raise ValueError("Domain-adversarial run is not a completed full source-validation run")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    history = json.loads((run / "history.json").read_text())
    chosen = min(history, key=lambda row: (row["validation_ce"], row["epoch"]))
    selection = checkpoint.get("selection", {})
    if (checkpoint.get("checkpoint") != "best-ce" or checkpoint.get("epoch") != chosen["epoch"]
            or selection.get("epoch") != chosen["epoch"]
            or not np.isclose(selection.get("ce"), chosen["validation_ce"], atol=1e-7, rtol=1e-7)
            or json.dumps(checkpoint.get("config"), sort_keys=True) != json.dumps(config, sort_keys=True)):
        raise ValueError("Domain best-ce checkpoint does not match the minimum-CE history row")
    model = build_model(config["arm"], config["profile"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return {"model_key": "joint-domain-best-ce", "path": str(path.resolve()), "run": str(run.resolve()),
        "sha256": checksum(path), "source": "joint", "arm": config["arm"],
        "selection": "minimum-source-validation-ce", "checkpoint": checkpoint, "config": config,
        "source_validation": e005._validation(checkpoint), "state_sha256": _state_sha256(checkpoint),
        "source_run_status": status.get("status"), "censored": status.get("status") != "complete"}


def _loki_min_ce_record(path, outputs_root, encoders, device):
    original = path / "best-ce.pt"
    run_config = json.loads((path / "config.json").read_text())
    if original.is_file() and run_config.get("experiment") == "E005" and run_config.get("settings", {}).get("epochs") == 100:
        record = e005._validate_checkpoint(original, path, "loki", "g-rgb-utonia", "best-ce", encoders)
        history = json.loads((path / "history.json").read_text())
        minimum = min(history, key=lambda row: (row["validation_ce"], row["epoch"]))
        if minimum["epoch"] != 8 or record["checkpoint"]["epoch"] != 8:
            raise ValueError("The original LOKI best-ce checkpoint is not the epoch-8 minimum; pass its verified replay")
    else:
        record = e005._load_loki_epoch8(path, outputs_root, encoders, device)
        history = json.loads((path / "history.json").read_text())
        minimum = min(history, key=lambda row: (row["validation_ce"], row["epoch"]))
        if minimum["epoch"] != 8 or record["checkpoint"]["epoch"] != 8:
            raise ValueError("LOKI epoch-8 replay does not contain the minimum-CE source checkpoint")
        if original.is_file():
            checkpoint = torch.load(original, map_location="cpu", weights_only=True)
            if (checkpoint.get("checkpoint") != "best-ce" or checkpoint.get("epoch") != 8
                    or _state_sha256(checkpoint) != _state_sha256(record["checkpoint"])
                    or e005._canonical(checkpoint.get("normalization"))
                    != e005._canonical(record["checkpoint"].get("normalization"))):
                raise ValueError("LOKI replay best-ce checkpoint does not match the verified epoch-eight state")
            record.update(path=str(original.resolve()), sha256=checksum(original), checkpoint=checkpoint,
                          source_validation=e005._validation(checkpoint), selection="epoch8-min-ce-replay")
    return record | {"model_key": "loki-full-e8", "state_sha256": _state_sha256(record["checkpoint"])}


def _make_model_record(key, record):
    checkpoint = record["checkpoint"]
    if (not isinstance(checkpoint.get("model_state"), dict)
            or not all(name in checkpoint["model_state"] for name in ("head.weight", "head.bias"))):
        raise ValueError(f"{key} checkpoint lacks model_state.head.weight/bias")
    return record | {"model_key": key, "state_sha256": record.get("state_sha256", _state_sha256(checkpoint))}


def _load_direct_cache(root, key, checkpoint, audit_sha, plan_sha):
    cache_manifest_path = root / "cache.json"
    if not cache_manifest_path.is_file():
        return None
    cache_manifest = json.loads(cache_manifest_path.read_text())
    expected_cache = {"source_checkpoint_sha256": checkpoint["sha256"]}
    if (any(cache_manifest.get(name) != value for name, value in expected_cache.items())
            or cache_manifest.get("derived_features", {}).keys() != {"training", "validation", "assessment"}):
        raise ValueError(f"Saved {key} feature-cache manifest has mismatched checkpoint lineage")
    result = {}
    for split, cache_split in (("training", "training"), ("development", "validation"),
                               ("assessment", "assessment")):
        path = root / f"{split}.npz"
        if not path.is_file():
            return None
        if checksum(path) != cache_manifest["derived_features"][cache_split]["sha256"]:
            raise ValueError(f"Saved {key} {split} cache differs from its manifest")
        checkpoint_name = "road-ce-epoch11" if key == "road-full-e11" else "plain-ce-epoch6"
        identity = {"experiment": "E007a", "checkpoint": checkpoint_name, "split": split,
            "checkpoint_sha256": checkpoint["sha256"], "audit_sha256": audit_sha,
            "subset_plan_sha256": plan_sha, "representation": REPRESENTATION,
            "normalization": "checkpoint source statistics", "dtype": "float32"}
        rows = e003b_run._load_cache(path, identity)
        result[split] = [row | {"sequence": _sequence(row["locator"]), "frame_indices": []} for row in rows]
    return result


def _load_matching_road_modality_cache(root, arm, producer, current, audit_sha):
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text())
    entry = manifest.get("arms", {}).get(arm)
    if (manifest.get("status") != "complete" or manifest.get("experiment") != "E005c-euro-pvi-late-fusion"
            or manifest.get("audit_sha256") != audit_sha or entry is None
            or entry.get("checkpoint_sha256") != producer["sha256"]):
        raise ValueError("Existing ROAD modality target-cache manifest has mismatched lineage")
    if e005._canonical(entry.get("normalization")) != e005._canonical(current["checkpoint"].get("normalization")):
        return None
    producer_path = Path(entry["checkpoint"])
    if not producer_path.is_file() or checksum(producer_path) != producer["sha256"]:
        raise ValueError("Existing ROAD modality target cache has no verified source checkpoint")
    old_checkpoint = torch.load(producer_path, map_location="cpu", weights_only=True)
    if _state_sha256(old_checkpoint) != current["state_sha256"]:
        return None
    path = root / entry["features"]
    if checksum(path) != entry["features_sha256"]:
        raise ValueError(f"Existing ROAD {arm} target features changed")
    rows = e003b_run._load_cache(path, entry["cache_identity"])
    if len(rows) != 1000 or len({row["locator"] for row in rows}) != 1000:
        raise ValueError("Existing ROAD modality cache does not contain the frozen 1,000 tracks")
    return rows


def _reuse_domain_predictions(record, pilot_root, extraction_root, audit_sha, encoder_sha):
    pilot_path = pilot_root / "last.pt"
    prediction_path = extraction_root / "adversarial-predictions.npz"
    provenance_path = extraction_root / "provenance.json"
    if not all(path.is_file() for path in (pilot_path, prediction_path, provenance_path)):
        return None
    pilot = torch.load(pilot_path, map_location="cpu", weights_only=True)
    if (_state_sha256(pilot) != record["state_sha256"]
            or e005._canonical(pilot.get("normalization"))
            != e005._canonical(record["checkpoint"].get("normalization"))):
        return None
    provenance = json.loads(provenance_path.read_text())
    if (provenance.get("status") != "complete" or provenance.get("prediction_sha256") != checksum(prediction_path)
            or provenance.get("checkpoint_sha256") != checksum(pilot_path)
            or provenance.get("epoch") != 6 or provenance.get("domain_head_in_checkpoint") is not False
            or provenance.get("audit_sha256") != audit_sha or provenance.get("encoder_sha256") != encoder_sha
            or provenance.get("tracks") != 1000 or provenance.get("gt_timesteps") != 15606):
        raise ValueError("Existing adversarial prediction archive has incomplete or mismatched provenance")
    if Path(provenance.get("checkpoint", "")).resolve() != pilot_path.resolve():
        raise ValueError("Adversarial prediction provenance references a different pilot checkpoint")
    rows = load_predictions(prediction_path)
    if (len(rows) != 1000 or len({row["locator"] for row in rows}) != 1000
            or sum(int(row["gt_valid"].sum()) for row in rows) != 15606
            or any(row["logits"].shape != (len(row["targets"]), 4)
                   or not np.isfinite(row["logits"]).all() for row in rows)):
        raise ValueError("Existing adversarial predictions do not match the audited 1,000-track population")
    return {"path": str(prediction_path.resolve()), "sha256": checksum(prediction_path),
        "provenance": {"path": str(provenance_path.resolve()), "sha256": checksum(provenance_path)},
        "reused_checkpoint_path": str(pilot_path.resolve()), "reused_checkpoint_sha256": checksum(pilot_path),
        "rows": rows}


def _partition_cached(rows, fit_groups, dev_groups, assessment_groups):
    groups = {json.dumps(list(group), separators=(",", ":")): split for split, values in (
        ("training", fit_groups), ("development", dev_groups), ("assessment", assessment_groups))
        for group in values}
    result = {name: [] for name in ("training", "development", "assessment")}
    for row in rows:
        split = groups.get(row["group"])
        if split is None:
            raise ValueError(f"Cached track group is outside the frozen E006c split: {row['group']}")
        result[split].append(row | {"sequence": _sequence(row["locator"]), "frame_indices": []})
    return result


def _check_features(key, splits, record):
    weight = record["checkpoint"]["model_state"]["head.weight"].cpu().numpy()
    bias = record["checkpoint"]["model_state"]["head.bias"].cpu().numpy()
    for split, rows in splits.items():
        if not rows or len({row["locator"] for row in rows}) != len(rows):
            raise ValueError(f"{key} {split} cache has no tracks or duplicate locators")
        for row in rows:
            features, logits = row["features"], row["source_logits"]
            if (features.shape != (len(row["targets"]), 128) or logits.shape != (len(row["targets"]), 4)
                    or not np.isfinite(features).all() or not np.isfinite(logits).all()
                    or not np.allclose(features @ weight.T + bias, logits, rtol=2e-5, atol=2e-5)):
                raise ValueError(f"{key} {split} features/logits do not replay the checkpoint head")


def extract(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh extraction directory: {output}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Euro-PVI feature extraction requires CUDA")
    if not args.source_only and args.device != "cuda":
        raise ValueError("Euro-PVI feature extraction requires --device cuda")
    output.mkdir(parents=True)
    _write(output / "status.json", {"status": "incomplete", "experiment": "E006c-paper-min-ce",
                                     "held_out_tests": False})
    try:
        torch.set_num_threads(2)
        seed_run(0)
        training_root = args.training_root.resolve()
        initial = json.loads((training_root / "road-waymo-g-rgb-s0" / "config.json").read_text())
        encoders = _cache_encoders(initial)
        source_records, all_source_records = _record_min_ce_sources(training_root, encoders)

        road = _make_model_record("road-full-e11", _control_record("road-full-e11",
            args.road_epoch11_run.resolve(), args.outputs_root / e007a.ROAD_RUN, 11, args.device,
            "road-waymo", "minimum-source-validation-ce"))
        loki = _make_model_record("loki-full-e8", _loki_min_ce_record(
            args.loki_epoch8_run.resolve(), args.outputs_root, encoders, args.device))
        source_records.update({"road-full-e11": road, "loki-full-e8": loki})
        e005._lineage(road["config"], encoders)
        e005._lineage(loki["config"], encoders)
        source_table = _source_table(args, source_records, output, args.device)
        if args.source_only:
            _write(output / "manifest.json", {"status": "complete", "experiment": "E006c-paper-min-ce",
                "kind": "source minimum-CE modality table", "source_validation": source_table,
                "held_out_tests": False})
            _write(output / "status.json", {"status": "complete", "source_models": len(source_table),
                "held_out_tests": False})
            return

        audit, cal_groups, fit_groups, dev_groups, assessment_groups = e006c_head._check_audit(
            args.audit, args.dataset)
        if checksum(args.subset_plan) != PLAN_SHA256:
            raise ValueError("Expected the frozen E006c subset plan")
        _, _, probe, tiny_path, encoder_summary = e006c_head._load_models(
            args.outputs_root, args.e006b_run, args.device, sources=())
        encoder_sha = encoder_summary["encoder_sha256"]
        if encoder_sha != encoders:
            raise ValueError("Minimum-CE source runs and Euro-PVI extraction use different frozen encoders")

        plain = _make_model_record("joint-plain-e6", _control_record("joint-plain-e6",
            args.plain_ce_run.resolve(), args.outputs_root / e007a.E006A_RUN, 6, args.device,
            "joint", "plain-cross-entropy-epoch-6"))
        domain_record = _domain_record(args.domain_run.resolve()) if args.domain_run else None
        domain = _make_model_record("joint-domain-best-ce", domain_record) if domain_record else None
        target_records = {row["model_key"]: _make_model_record(row["model_key"], row)
            for row in source_records.values() if row["source"] == "road-waymo" and row["arm"] in ("g-rgb", "g-utonia")}
        target_records.update({record["model_key"]: record for record in (road, loki, plain)})
        if domain is not None:
            target_records[domain["model_key"]] = domain
        for record in target_records.values():
            e005._lineage(record["config"], encoder_sha)
        reused = {}
        direct_caches = {
            "road-full-e11": args.road_full_features,
            "joint-plain-e6": args.plain_features,
        }
        for key, root in direct_caches.items():
            record = target_records[key]
            cached = _load_direct_cache(root.resolve(), key, record, checksum(args.audit), checksum(args.subset_plan))
            if cached is not None:
                reused[key] = cached
        road_rgb_key = "road-g-rgb-min-ce"
        road_rgb = target_records[road_rgb_key]
        producer = next(row for row in all_source_records
                        if row["source"] == "road-waymo" and row["arm"] == "g-rgb" and row["selection"] == "best-f1")
        cached_rgb = _load_matching_road_modality_cache(args.road_modality_features.resolve(), "g-rgb",
            producer, road_rgb, checksum(args.audit))
        if cached_rgb is not None:
            reused[road_rgb_key] = _partition_cached(cached_rgb, fit_groups, dev_groups, assessment_groups)

        reused_predictions = {}
        if domain is not None:
            cache = _reuse_domain_predictions(domain, args.domain_pilot.resolve(),
                args.domain_extraction.resolve(), checksum(args.audit), encoder_sha)
            if cache is not None:
                reused_predictions[domain["model_key"]] = cache
        missing = {key: record for key, record in target_records.items()
                   if key not in reused and key not in reused_predictions}
        models = {}
        for key, record in missing.items():
            model = build_model(record["config"]["arm"], record["config"]["profile"]).to(args.device).eval()
            model.load_state_dict(record["checkpoint"]["model_state"], strict=True)
            model.requires_grad_(False)
            models[key] = {"model": model, "normalization": record["checkpoint"]["normalization"]}
        encoded, tiny_sweeps = e006c_head._extract(args, cal_groups, assessment_groups, models,
            probe, tiny_path, capture=e005._capture_arm)
        split_rows = e006c_head._split_records(encoded,
            [sequence for group in fit_groups for sequence in group],
            [sequence for group in dev_groups for sequence in group],
            [sequence for group in assessment_groups for sequence in group])
        split_rows.update(reused)
        reference = split_rows["road-full-e11"]
        if "joint-domain-best-ce" in reused_predictions:
            reference_rows = (reference["training"] + reference["development"] + reference["assessment"])
            e005._same_tracks(reference_rows, reused_predictions["joint-domain-best-ce"]["rows"],
                              "adversarial zero-fit predictions")
        plan = e006c_head._load_saved_subset_plan(args.subset_plan, reference["training"],
            fit_groups, dev_groups, assessment_groups)
        for key, splits in split_rows.items():
            e007a._full_split(splits, audit)
            e005._same_tracks(reference["training"], splits["training"], f"{key} training")
            e005._same_tracks(reference["development"], splits["development"], f"{key} development")
            e005._same_tracks(reference["assessment"], splits["assessment"], f"{key} assessment")
            _check_features(key, splits, target_records[key])

        model_manifest = {}
        for key, record in target_records.items():
            base = {"source": record["source"], "arm": record["arm"],
                "selection": record["selection"], "checkpoint_path": record["path"],
                "checkpoint_sha256": record["sha256"], "state_sha256": record["state_sha256"],
                "epoch": record["checkpoint"]["epoch"], "head": {"weight": "model_state.head.weight",
                    "bias": "model_state.head.bias"}, "source_validation": record["source_validation"]}
            if key in reused_predictions:
                model_manifest[key] = base | {"predictions": {name: value for name, value in
                    reused_predictions[key].items() if name != "rows"},
                    "feature_origin": "reused matching zero-fit predictions", "zero_fit_only": True,
                    "source_run_status": record.get("source_run_status"), "censored": record.get("censored", False)}
                continue
            features = {}
            for split in ("training", "development", "assessment"):
                identity = {"experiment": "E006c-paper-min-ce", "checkpoint": key, "split": split,
                    "checkpoint_sha256": record["sha256"], "audit_sha256": checksum(args.audit),
                    "subset_plan_sha256": checksum(args.subset_plan), "representation": REPRESENTATION,
                    "normalization": "checkpoint source statistics", "dtype": "float32"}
                path = output / "features" / key / f"{split}.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                e003b_run._save_cache(path, split_rows[key][split], identity)
                features[split] = {"path": str(path.resolve()), "sha256": checksum(path),
                    "tracks": len(split_rows[key][split]), "identity": identity}
            model_manifest[key] = base | {"features": features,
                "feature_origin": "reused" if key in reused else "shared extraction",
                "source_run_status": record.get("source_run_status"), "censored": record.get("censored", False)}

        manifest = {"status": "complete", "experiment": "E006c-paper-min-ce",
            "kind": "minimum-CE source table and shared Euro-PVI extraction",
            "audit_sha256": checksum(args.audit), "subset_plan_sha256": checksum(args.subset_plan),
            "encoder_sha256": encoder_sha, "source_validation": source_table,
            "models": model_manifest, "target_model_keys": list(target_records),
            "reused_target_models": sorted(reused), "reused_prediction_models": sorted(reused_predictions),
            "shared_extracted_target_models": sorted(missing),
            "feature_encoder_extractions": 1 if missing else 0, "tiny_sweeps": tiny_sweeps,
            "held_out_tests": False}
        _write(output / "manifest.json", manifest)
        _write(output / "status.json", {"status": "complete", "target_models": len(model_manifest),
            "reused_target_models": sorted(reused), "held_out_tests": False})
        return manifest
    except BaseException as error:
        _write(output / "status.json", {"status": "failed", "experiment": "E006c-paper-min-ce",
            "failure": {"type": type(error).__name__, "message": str(error)}, "held_out_tests": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--training-root", type=Path, default=DEFAULT_TRAINING_ROOT)
    parser.add_argument("--road-cache", type=Path, help="Prepared ROAD cache override for source validation")
    parser.add_argument("--dataset", type=Path, default=e006c_head.DATASET)
    parser.add_argument("--audit", type=Path, default=e006c_head.AUDIT)
    parser.add_argument("--e006b-run", type=Path, default=e006c_head.E006B_RUN)
    parser.add_argument("--subset-plan", type=Path, default=e006c_head.DEFAULT_SUBSET_PLAN)
    parser.add_argument("--road-epoch11-run", type=Path, default=DEFAULT_ROAD_E11)
    parser.add_argument("--loki-epoch8-run", type=Path, default=DEFAULT_LOKI_E8)
    parser.add_argument("--plain-ce-run", type=Path, default=DEFAULT_PLAIN_E6)
    parser.add_argument("--domain-run", type=Path, default=DEFAULT_DOMAIN,
                        help="Full adversarial run; a valid best-ce is included when present")
    parser.add_argument("--domain-pilot", type=Path, default=DEFAULT_DOMAIN_PILOT)
    parser.add_argument("--domain-extraction", type=Path, default=DEFAULT_DOMAIN_EXTRACTION)
    parser.add_argument("--road-full-features", type=Path, default=DEFAULT_ROAD_FEATURES)
    parser.add_argument("--plain-features", type=Path, default=DEFAULT_PLAIN_FEATURES)
    parser.add_argument("--road-modality-features", type=Path, default=DEFAULT_ROAD_MODALITY_FEATURES)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--source-only", action="store_true", help="Write the ROAD/LOKI minimum-CE source table only")
    parser.add_argument("--output", type=Path, required=True)
    extract(parser.parse_args())


if __name__ == "__main__":
    main()
