import importlib.util
from pathlib import Path
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run-e006e-adaptation.py"
SPEC = importlib.util.spec_from_file_location("run_e006e_adaptation", SCRIPT)
e006e = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(e006e)


class E006eAdaptationTest(unittest.TestCase):
    def test_shared_update_checks_are_fixed_and_cover_1100(self):
        self.assertEqual(e006e.CHECKS[:6], (1, 5, 10, 25, 50, 100))
        self.assertEqual(e006e.CHECKS[-1], 1100)
        self.assertEqual(len(e006e.CHECKS), 16)

    def test_fixed_coverage_uses_equal_track_mass(self):
        def track(locator, confidences):
            logits = np.zeros((len(confidences), 4), dtype=np.float32)
            logits[:, 0] = confidences
            return {"locator": locator, "group": locator, "logits": logits,
                    "targets": np.zeros(len(confidences), dtype=np.int64),
                    "gt_valid": np.ones(len(confidences), dtype=bool)}

        result = e006e._fixed_coverage([
            track("long", [5.0, 4.0, 3.0]), track("short", [2.0]),
        ])
        # The three frames in `long` each have one third of that track's mass.
        self.assertAlmostEqual(result["0.3"]["coverage"], 1 / 3)
        self.assertAlmostEqual(result["0.6"]["coverage"], 1.0)
        self.assertEqual(result["0.3"]["error"], 0.0)


if __name__ == "__main__":
    unittest.main()
