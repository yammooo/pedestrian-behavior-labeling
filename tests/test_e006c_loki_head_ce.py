import importlib.util
from pathlib import Path
import unittest


_SCRIPT = Path(__file__).parents[1] / "scripts" / "replay-e006c-loki-head-ce.py"
_SPEC = importlib.util.spec_from_file_location("e006c_loki_head_ce", _SCRIPT)
replay = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(replay)


class E006cLokiHeadCEReplayTest(unittest.TestCase):
    def test_minimum_ce_tie_keeps_earliest_update(self):
        history = [
            {"optimizer_step": 0, "validation_ce": .8},
            {"optimizer_step": 10, "validation_ce": .7},
            {"optimizer_step": 20, "validation_ce": .7},
        ]
        self.assertEqual(replay._minimum_ce(history)["optimizer_step"], 10)

    def test_replay_history_checks_updates_and_validation_metrics(self):
        expected = [{"optimizer_step": 0, "validation_f1": .4, "validation_ce": .9}]
        replay._compare_history(expected, expected, 0)
        with self.assertRaises(ValueError):
            replay._compare_history(expected, [{**expected[0], "validation_ce": .91}], 0)


if __name__ == "__main__":
    unittest.main()
