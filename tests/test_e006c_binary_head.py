import importlib.util
from pathlib import Path
import unittest

import numpy as np


_SCRIPT = Path(__file__).parents[1] / "scripts" / "run-e006c-binary-head.py"
_SPEC = importlib.util.spec_from_file_location("e006c_binary_head", _SCRIPT)
binary_head = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(binary_head)


class E006cBinaryHeadTest(unittest.TestCase):
    def test_selective_metrics_weight_each_track_equally(self):
        predictions = [
            {"locator": "cross", "group": "cross", "logits": np.asarray([[0., 4.]]),
             "targets": np.asarray([1]), "gt_valid": np.asarray([True])},
            {"locator": "long", "group": "long",
             "logits": np.asarray([[0., 2.], [2., 0.], [2., 0.]]),
             "targets": np.asarray([0, 0, 0]), "gt_valid": np.asarray([True, True, True])},
        ]
        population = binary_head._binary_population(predictions)
        np.testing.assert_allclose(
            [population["weights"][population["track"] == i].sum() for i in range(2)], [1., 1.])
        measured = binary_head._accepted_metrics(population, [True, True, False, False])
        self.assertAlmostEqual(measured["coverage"], 2 / 3)
        self.assertAlmostEqual(measured["error"], .25)
        self.assertEqual(measured["classes"]["crossing"]["ground_truth_correctly_accepted_fraction"], 1.)
        self.assertEqual(measured["accepted_label_error_by_ground_truth_class"]["not_crossing"], 1.)
        self.assertAlmostEqual(measured["accepted_label_error_by_predicted_class"]["crossing"], .25)


if __name__ == "__main__":
    unittest.main()
