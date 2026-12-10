import unittest

import numpy as np

from pedestrian_behavior.data.bbox import box_geometry
from pedestrian_behavior.experiments.e006b_euro_pvi import _lidar_tokens, _model_xyz, sample_for


class EuroPVIFeatureAdapterTest(unittest.TestCase):
    def test_camera_axes_match_source_point_encoder(self):
        np.testing.assert_array_equal(_model_xyz(np.array([[2., 3., 7.]], dtype=np.float32)), [[7., -2., -3.]])

    def test_lidar_readout_keeps_20m_points_and_zeroes_unavailable_box_cue(self):
        features = np.zeros((2, 72), dtype=np.float16)
        coords = np.array([[10., 0., 0.], [20.01, 0., 0.]], dtype=np.float32)
        tokens = _lidar_tokens((features, coords), np.zeros(3), np.eye(4), np.eye(4), 72)
        self.assertEqual(tokens.shape, (1, 77))
        np.testing.assert_allclose(tokens[0, 72:], [.5, 0., 0., .25, 0.])

    def test_sample_matches_e005_collate_fields_and_geometry_width(self):
        corners = np.array([[.4, .5, .6, .8], [.41, .5, .61, .8]])
        bbox = box_geometry(corners, [0, 200_000], np.array([1, 1], dtype=np.uint8))
        record = {"baseline_values": np.zeros((2, 8)), "baseline_flags": np.ones((2, 4), dtype=bool),
                  "bbox": bbox, "rgb_valid": np.array([True, False]), "lidar_valid": np.array([False, True]),
                  "rgb_frames": [np.zeros((256, 772), np.float16), np.zeros((0, 772), np.float16)],
                  "stage3_frames": [np.zeros((0, 77), np.float16)] * 2,
                  "stage5_frames": [np.zeros((0, 221), np.float16)] * 2,
                  "targets": np.array([0, 1]), "gt_valid": np.array([True, True]),
                  "locator": "track", "archive": "annotation.json", "prediction_metadata": {"group": "train/0001"}}
        normalization = {"baseline": {"mean": [0.] * 8, "scale": [1.] * 8},
                         "bbox": {"mean": [0.] * 6, "scale": [1.] * 6}}
        sample = sample_for(record, normalization)
        self.assertEqual(tuple(sample["geometry"].shape), (2, 20))
        self.assertEqual(tuple(sample["flags"].shape), (2, 3))
        self.assertEqual(sample["archive"], "annotation.json")
        self.assertEqual(sample["flags"][:, 1:].tolist(), [[1., 0.], [0., 1.]])


if __name__ == "__main__":
    unittest.main()
