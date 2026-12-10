import importlib.util
from pathlib import Path
import unittest

import numpy as np


_SCRIPT = Path(__file__).parents[1] / "scripts" / "run-e006c-paper-min-ce.py"
_SPEC = importlib.util.spec_from_file_location("e006c_paper_min_ce", _SCRIPT)
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)


class E006cPaperMinCETest(unittest.TestCase):
    def test_minimum_ce_keeps_update_zero_and_earliest_exact_tie(self):
        history = [
            {"optimizer_step": 0, "validation_ce": .7},
            {"optimizer_step": 10, "validation_ce": .6},
            {"optimizer_step": 20, "validation_ce": .6},
        ]
        self.assertEqual(runner._select_min_ce(history)["optimizer_step"], 10)
        self.assertEqual(runner._select_min_ce([history[0]])["optimizer_step"], 0)

    def test_fold_subsets_are_remapped_to_the_models_own_features(self):
        fit = [{"locator": f"fit-{i}", "group": "fit", "features": np.asarray([[7.]])} for i in range(25)]
        dev = [{"locator": f"dev-{i}", "group": "dev", "features": np.asarray([[8.]])} for i in range(200)]
        evaluation = [{"locator": f"eval-{i}", "group": "eval", "features": np.asarray([[9.]])} for i in range(200)]
        model_rows = fit + dev + evaluation
        item = {"fold": {"evaluation_fold": 0, "validation_groups": ["dev"],
                          "evaluation_groups": ["eval"]},
            "subsets": {25: fit}}
        fit_rows, development, assessment = runner._model_fold_rows(model_rows, item, 25)
        self.assertEqual(float(fit_rows[0]["features"][0, 0]), 7.)
        self.assertEqual(len(development), 200)
        self.assertEqual(len(assessment), 200)
        self.assertTrue(all(float(row["features"][0, 0]) == 8. for row in development))
        self.assertTrue(all(float(row["features"][0, 0]) == 9. for row in assessment))


if __name__ == "__main__":
    unittest.main()
