"""Cache the frozen ROAD epoch-11 representations for the E006c binary head."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import prediction_metrics
from pedestrian_behavior.experiments import e003b_run, e005_run, e005_transfer
from pedestrian_behavior.training import seed_run


SOURCE = "road-waymo"
RUN = Path("experiments/E005/runs/road-ce-e11-s0-20261127-144813")


def extract(root, output):
    run = root / RUN
    checkpoint_path = run / "last.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = json.loads((run / "config.json").read_text())
    if (json.loads((run / "status.json").read_text())["status"] != "complete"
            or checkpoint["epoch"] != 11 or config["source"] != SOURCE
            or config["arm"] != e005_run.DEFAULT_ARM
            or json.loads(json.dumps(checkpoint["config"])) != config):
        raise ValueError("Expected the completed E006c ROAD epoch-11 replay")

    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    seed_run(config["settings"]["seed"])
    prepared = e005_run.assembly(SimpleNamespace(
        outputs_root=root, source=SOURCE, arm=config["arm"], cache=Path(config["cache"]["path"]),
        aalto_fast=True, device="cuda"))
    checkpoint_sha = checksum(checkpoint_path)
    try:
        if (prepared["normalization"] != checkpoint["normalization"]
                or prepared["config"]["cache"]["manifest_sha256"] != config["cache"]["manifest_sha256"]
                or prepared["config"]["profile"] != config["profile"]):
            raise ValueError("ROAD features would use different normalization, cache, or model profile")
        model = prepared["build_model"]().to("cuda").eval()
        model.load_state_dict(checkpoint["model_state"], strict=True)
        expected = json.loads((run / "history.json").read_text())[-1]
        for split, count in (("validation", 1110), ("training", 4380)):
            dataset = prepared["dataset"](SOURCE, split)
            batches = prepared["batches"](dataset)
            print(f"Extracting {split} embeddings for {count} ROAD tracks", flush=True)
            rows = e005_transfer._extract_embedding_records(model, batches, "cuda", mode=None)
            if len(rows) != count or len({r["locator"] for r in rows}) != count:
                raise ValueError(f"Unexpected ROAD {split} track population")
            if split == "validation":
                metrics = prediction_metrics([row | {"logits": row["source_logits"]} for row in rows], 4)
                if not np.allclose([metrics["track_ce"], metrics["track_weighted"]["macro_f1"]],
                                   [expected["validation_ce"], expected["validation_f1"]],
                                   atol=1e-7, rtol=1e-7):
                    raise ValueError("Frozen ROAD source validation metrics did not replay")
            path = output / f"{split}.npz"
            identity = {"experiment": "E006c-binary-head", "checkpoint_sha256": checkpoint_sha,
                        "split": split}
            e003b_run._save_cache(path, rows, identity)
            print(f"Saved {path}", flush=True)
    finally:
        prepared["close"]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extract(args.outputs_root, args.output)
