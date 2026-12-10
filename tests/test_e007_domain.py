import unittest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from pedestrian_behavior.experiments import e005_run
from pedestrian_behavior.models import e005
from pedestrian_behavior.training import reload_checkpoint, save_checkpoint
from pedestrian_behavior.experiments import e007_domain_run
from pedestrian_behavior.experiments.e007_domain_run import (BASE_SETTINGS, ConditionalDomainHead,
                                                             DOMAIN_LAMBDA, TRAIN_EPOCHS, _frame_weights,
                                                             gradient_reversal_self_check, train_domain_epoch)


class DomainGradientSmokeTests(unittest.TestCase):
    def test_reversal_scales_only_feature_gradient(self):
        self.assertEqual(gradient_reversal_self_check(0.1)["status"], "passed")
        self.assertEqual(gradient_reversal_self_check(0.3)["status"], "passed")

    def test_domain_weights_balance_each_supported_track_class_cell(self):
        batch = {"targets": torch.tensor([[0, 0, 1, -100], [0, 1, 1, -100]]),
                 "gt_valid": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]], dtype=torch.bool),
                 "padding_mask": torch.tensor([[0, 0, 0, 1], [0, 0, 0, 1]], dtype=torch.bool),
                 "locators": ["road", "loki"]}
        indices, labels, weights, domains, mass = _frame_weights(
            batch, {"road": [2, 1, 0, 0], "loki": [1, 2, 0, 0]},
            {"road-waymo": [1, 1, 0, 0], "loki": [1, 1, 0, 0]}, [0, 1],
            {"road": "road-waymo", "loki": "loki"}, torch.device("cpu"))
        self.assertAlmostEqual(mass, 1.)
        for domain in (0, 1):
            for label in (0, 1):
                cell_weight = weights[(domains == domain) & (labels == label)].sum().item()
                self.assertAlmostEqual(cell_weight, .25)

    def test_epoch_after_gradient_probe_window_runs_without_probe_locals(self):
        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.final_norm = nn.LayerNorm(128)
                self.head = nn.Linear(128, 4)

            def forward(self, batch):
                return self.head(self.final_norm(batch["features"]))

        class Batches:
            def __iter__(self):
                yield [0, 1]

            def microbatches(self, _indices):
                yield {"features": torch.randn(2, 3, 128),
                       "targets": torch.tensor([[0, 0, 1], [0, 1, 1]]),
                       "gt_valid": torch.ones(2, 3, dtype=torch.bool),
                       "padding_mask": torch.zeros(2, 3, dtype=torch.bool),
                       "lengths": torch.tensor([3, 3]), "locators": ["road", "loki"]}

        model, head = TinyModel(), ConditionalDomainHead()
        optimizer = torch.optim.AdamW([{"params": model.parameters(), "lr": 3e-4},
                                       {"params": head.parameters(), "lr": 3e-4}], lr=3e-4)
        dataset = SimpleNamespace(_routes=[("road-waymo", 0), ("loki", 0)],
                                  entries=[{"locator": "road"}, {"locator": "loki"}])
        state = {"head": head}
        with TemporaryDirectory() as directory:
            result = train_domain_epoch(
                model, Batches(), optimizer, torch.device("cpu"), 1., step_offset=8,
                domain_head_state=state, dataset=dataset,
                source_by_locator={"road": "road-waymo", "loki": "loki"},
                support_cache={"road": [2, 1, 0, 0], "loki": [1, 2, 0, 0]},
                gradient_log=Path(directory) / "gradients.jsonl", peak_lr=3e-4,
                warmup_steps=100, domain_lambda=.3)
            self.assertEqual(result["optimizer_steps"], 1)
            self.assertEqual((Path(directory) / "gradients.jsonl").read_text(), "")

    def test_last_checkpoint_reloads_as_ordinary_e005_model_state(self):
        model = e005.build_model("g-rgb-utonia", e005_run.PROFILE)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "last.pt"
            save_checkpoint(path, model, {"epoch": 6})
            loaded = reload_checkpoint(path, e005.build_model("g-rgb-utonia", e005_run.PROFILE), "cpu")
            self.assertEqual(loaded["epoch"], 6)
            self.assertEqual(set(loaded["model_state"]), set(model.state_dict()))
            self.assertFalse(any("domain_head" in key for key in loaded["model_state"]))

    def test_best_ce_checkpoint_uses_mean_source_ce_and_keeps_earliest_tie(self):
        callback = e005_run._best_ce_checkpoint()
        model = nn.Linear(1, 1, bias=False)
        with TemporaryDirectory() as directory:
            rows = ((1, .6, .4), (2, .4, .4), (3, .5, .3), (4, .3, .5))
            for epoch, road_ce, loki_ce in rows:
                with torch.no_grad():
                    model.weight.fill_(epoch)
                callback(directory, model, {
                    "epoch": epoch,
                    "selection": {"epoch": 1 if epoch == 1 else 2,
                                  "f1": .7, "ce": .5 if epoch == 1 else .4},
                    "validation": {"track_ce": (road_ce + loki_ce) / 2,
                                   "val/road-waymo/track_ce": road_ce,
                                   "val/loki/track_ce": loki_ce},
                })

            loaded = reload_checkpoint(Path(directory) / "best-ce.pt", nn.Linear(1, 1, bias=False), "cpu")
            self.assertEqual(loaded["epoch"], 2)
            self.assertEqual(loaded["selection"], {"epoch": 2, "ce": .4})
            self.assertEqual(loaded["validation"]["val/road-waymo/track_ce"], .4)
            self.assertEqual(loaded["validation"]["val/loki/track_ce"], .4)
            self.assertEqual(loaded["model_state"]["weight"].item(), 2.)

    def test_cli_keeps_six_epoch_pilot_and_opts_into_e006a_budget(self):
        with TemporaryDirectory() as directory:
            outputs = Path(directory) / "outputs"
            run_root = outputs / "experiments/E007/runs"
            for label, full_training, epochs, patience in (
                    ("pilot", False, TRAIN_EPOCHS, TRAIN_EPOCHS),
                    ("full", True, BASE_SETTINGS["epochs"], BASE_SETTINGS["patience"])):
                output = run_root / label
                argv = ["train-e007-domain-adversarial.py", "--device", "cpu",
                        "--outputs-root", str(outputs), "--loki-cache", "loki-cache",
                        "--road-cache", "road-cache", "--joint-profile", "joint-profile.json",
                        "--output", str(output)]
                if full_training:
                    argv.append("--full-training")
                with patch.object(sys, "argv", argv), \
                        patch.object(e007_domain_run, "run_attempt") as run_attempt:
                    e007_domain_run.train_main()
                settings = run_attempt.call_args.kwargs["settings"]
                self.assertEqual(settings["epochs"], epochs)
                self.assertEqual(settings["patience"], patience)
                self.assertEqual(settings["seed"], 0)
                self.assertEqual(settings["domain_adversarial"]["lambda"], DOMAIN_LAMBDA)


if __name__ == "__main__":
    unittest.main()
