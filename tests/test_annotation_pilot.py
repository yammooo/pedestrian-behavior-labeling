"""The timed queue, redaction, resume and final scoring share one fixture."""

import json
from pathlib import Path
import tempfile
import unittest

from pedestrian_behavior.inspection.annotation_pilot import Study


class AnnotationPilotTest(unittest.TestCase):
    def test_timing_resume_and_scoring(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "media").mkdir()
            tasks = []
            for key, practice, condition, labels in [
                ("p", True, "manual", [-1, -1]),
                ("m", False, "manual", [-1, -1]),
                ("a", False, "assisted", [0, -1]),
                ("s", False, "assisted", [0, 0]),
            ]:
                auto = -1 not in labels
                media = None if auto else key + ".mp4"
                if media:
                    (root / "media" / media).touch()
                tasks.append(dict(id=key, practice=practice, condition=condition, fold=0,
                                  group=key, pair="pair", locator="hidden-locator", initial=labels,
                                  auto=auto, media=media, reference=[0, 1]))
            (root / "manifest.json").write_text(json.dumps({"provenance": {}, "tasks": tasks}))
            now = 100
            study = Study(root, lambda: now)
            try:
                self.assertEqual(study.current()["phase"], "practice")
                self.assertNotIn("reference", study.current()["task"])
                self.assertNotIn("locator", study.current()["task"])
                self.assertIsNone(study.media_path("m.mp4"))
                with self.assertRaises(ValueError):
                    study.reports()
                study.change("ready", {"id": "p"})
                study.change("submit", {"id": "p", "labels": [0, 1]})
                self.assertEqual(study.current()["phase"], "study")
                self.assertEqual(study.current()["total"], 2)
                study.change("ready", {"id": "m"})
                now += 1_000
                with self.assertRaises(ValueError):
                    study.change("submit", {"id": "m", "labels": [-1, 1]})
                study.change("pause", {"id": "m", "labels": [-1, 1]})
            finally:
                study.close()

            now += 30_000
            study = Study(root, lambda: now)
            try:
                self.assertEqual(study.current()["task"]["active_ms"], 1_000)
                self.assertEqual(study.current()["task"]["labels"], [-1, 1])
                self.assertEqual(study.current()["task"]["state"], "paused")
                study.change("resume", {"id": "m"})
                now += 3_000
                submit = {"id": "m", "labels": [0, 1]}
                study.change("submit", submit)
                study.change("submit", submit)
                self.assertEqual(study.current()["task"]["initial"], [0, -1])
                study.change("ready", {"id": "a"})
                now += 2_000
                study.change("submit", {"id": "a", "labels": [0, 1]})
                self.assertEqual(study.current()["phase"], "done")
                result, practice = study.reports()
                self.assertEqual(len(practice["tracks"]), 1)
                self.assertEqual(result["tracks"][0]["elapsed_seconds"], 34.0)
                self.assertEqual(result["summary"]["manual"]["mean_human_seconds"], 4.0)
                self.assertEqual(result["summary"]["assisted"]["mean_human_seconds"], 1.0)
                self.assertEqual(result["summary"]["time_saved_percent"], 75.0)
                self.assertEqual(result["summary"]["assisted"]["error"], .25)
                self.assertEqual(result["summary"]["assisted"]["crossing_recall"], .5)
                self.assertEqual(result["summary"]["auto_accepted"]["error"], .5)
            finally:
                study.close()
