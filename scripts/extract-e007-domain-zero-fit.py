#!/usr/bin/env python3
"""Export the E007 adversarial epoch-six predictions on the audited Euro-PVI tracks."""

import argparse
import json
from pathlib import Path

import torch

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.experiments import e004a_run, e006c_head
from pedestrian_behavior.models.e005 import build_model
from pedestrian_behavior.training import seed_run


RUN = "domain-adversarial-lambda03-e6-20261207-160922"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--dataset", type=Path, default=e006c_head.DATASET)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.outputs_root = args.outputs_root.resolve()
    args.device = "cuda"
    args.output.mkdir(parents=True)

    experiment_root = args.outputs_root / "experiments"
    run = experiment_root / "E007/runs" / RUN
    status = json.loads((run / "status.json").read_text())
    terminal = json.loads((run / "terminal-checkpoint.json").read_text())
    if (status["status"] != "complete" or terminal["epoch"] != 6 or terminal["path"] != "last.pt"
            or terminal["domain_head_in_checkpoint"]):
        raise ValueError("The completed E007 terminal checkpoint must be from epoch six")
    path = run / terminal["path"]
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if checkpoint["epoch"] != 6 or config["arm"] != "g-rgb-utonia" or config["source"] != "joint":
        raise ValueError("Unexpected E007 E005 model or checkpoint epoch")

    torch.set_num_threads(2)
    seed_run(0)
    model = build_model(config["arm"], config["profile"]).to(args.device).eval()
    model.load_state_dict(checkpoint["model_state"], strict=True)
    audit = experiment_root / "E006b/dataset-readiness-20261123/audit.json"
    anchor = experiment_root / "E006b/runs/euro-pvi-assessment-20261123-113400"
    _, calibration, _, _, assessment = e006c_head._check_audit(audit, args.dataset)
    _, _, probe, tiny_checkpoint, encoders = e006c_head._load_models(
        args.outputs_root, anchor, args.device, sources=())
    models = {"adversarial": {"model": model, "normalization": checkpoint["normalization"]}}
    predictions, sweeps = e006c_head._extract(args, calibration, assessment, models, probe, tiny_checkpoint)
    rows = predictions["adversarial"]["calibration"] + predictions["adversarial"]["assessment"]
    if len({row["locator"] for row in rows}) != len(rows) or len(rows) != 1000 \
            or sum(int(row["gt_valid"].sum()) for row in rows) != 15606:
        raise ValueError("Unexpected Euro-PVI prediction population")
    archive = args.output / "adversarial-predictions.npz"
    fields = ("locator", "archive", "group", "sequence", "frame_indices", "targets", "gt_valid", "source_flags")
    e004a_run._save_predictions(archive, [
        {key: row[key] for key in fields} | {"logits": row["source_logits"]} for row in rows])
    e006c_head._write(args.output / "provenance.json", {
        "status": "complete", "checkpoint": str(path), "checkpoint_sha256": checksum(path),
        "epoch": 6, "domain_head_in_checkpoint": False, "audit_sha256": checksum(audit),
        "encoder_sha256": encoders["encoder_sha256"], "prediction_sha256": checksum(archive),
        "tracks": len(rows), "gt_timesteps": 15606, "encoded_sweeps": sweeps})


if __name__ == "__main__":
    main()
