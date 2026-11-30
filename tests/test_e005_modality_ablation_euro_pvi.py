import csv
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate-e005-modality-ablation-euro-pvi.py"
SPEC = importlib.util.spec_from_file_location("e005_modality_ablation_euro_pvi", SCRIPT)
evaluator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluator)


class E005ModalityAblationEuroPVITest(unittest.TestCase):
    def sample(self):
        return {"flags": torch.tensor([[1., 1., 0.], [1., 0., 1.]]),
            "rgb_frames": ["rgb0", "rgb1"], "lidar_levels": (["lidar0", "lidar1"], []),
            "prediction_metadata": {"source_flags": {
                "rgb_valid": np.array([1, 0], dtype=bool),
                "lidar_valid": np.array([0, 1], dtype=bool)}}}

    def test_capture_inputs_drop_disabled_modalities_and_flags(self):
        geometry = evaluator._for_arm(self.sample(), SimpleNamespace(rgb=None, lidar=None))
        self.assertEqual(geometry["flags"].shape, (2, 1))
        self.assertNotIn("rgb_frames", geometry)
        self.assertNotIn("lidar_levels", geometry)
        self.assertEqual(geometry["prediction_metadata"]["source_flags"], {})

        rgb = evaluator._for_arm(self.sample(), SimpleNamespace(rgb=object(), lidar=None))
        self.assertEqual(rgb["flags"].shape, (2, 2))
        self.assertIn("rgb_frames", rgb)
        self.assertNotIn("lidar_levels", rgb)
        self.assertEqual(set(rgb["prediction_metadata"]["source_flags"]), {"rgb_valid"})

        lidar = evaluator._for_arm(self.sample(), SimpleNamespace(rgb=None, lidar=object()))
        self.assertEqual(lidar["flags"].shape, (2, 2))
        self.assertNotIn("rgb_frames", lidar)
        self.assertIn("lidar_levels", lidar)
        self.assertEqual(set(lidar["prediction_metadata"]["source_flags"]), {"lidar_valid"})

    def test_comparison_csv_aggregates_five_draws_and_preserves_budget(self):
        fixed = {"0.3": {"error": .1}, "0.6": {"error": .2}}
        historical = []
        for draw in range(5):
            historical.append({"source": "road-waymo", "arm": "g-rgb-utonia",
                "checkpoint_selection": "historical-best-f1", "budget": 100, "draw": draw,
                "source_validation": {"macro_f1": .7},
                "metrics": {"assessment_macro_f1": .5 + draw / 100,
                    "coverage_at_5pct_development_error": {"coverage": .3, "error": .04},
                    "assessment_error_at_fixed_coverage": fixed}})

        with TemporaryDirectory() as temp:
            path = Path(temp) / "comparison.csv"
            evaluator._write_comparison_csv(path, [], historical)
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["budget"], "100")
        self.assertEqual(rows[0]["n"], "5")
        self.assertAlmostEqual(float(rows[0]["assessment_macro_f1_mean"]), .52)
        self.assertAlmostEqual(float(rows[0]["error_30pct_mean"]), .1)


if __name__ == "__main__":
    unittest.main()
