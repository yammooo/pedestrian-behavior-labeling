import unittest

import torch
from torch.nn.functional import cross_entropy

from pedestrian_behavior.experiments.e005_run import BRANCH_LOSS_WEIGHT, _branch_objective


class BranchSupervisionTest(unittest.TestCase):
    def test_auxiliary_ce_uses_observed_labels_and_equal_track_weight(self):
        targets = torch.tensor([[0, 1, -100], [2, -100, 3]])
        gt_valid = targets != -100
        padding = torch.tensor([[False, False, False], [False, False, True]])
        flags = torch.ones(2, 3, 3)
        flags[0, 1, 1] = 0
        flags[1, :2, 1:] = 0
        main, rgb, lidar = [torch.randn(2, 3, 4, requires_grad=True) for _ in range(3)]

        def model(batch, *, auxiliary):
            self.assertTrue(auxiliary)
            return main, rgb, lidar

        logits, main_ce, objective = _branch_objective(model, {"flags": flags}, targets, gt_valid, padding)
        self.assertIs(logits, main)
        expected_main = cross_entropy(main[0, :2], targets[0, :2]) + cross_entropy(main[1, :1], targets[1, :1])
        expected_aux = cross_entropy(rgb[0, :1], targets[0, :1]) + cross_entropy(lidar[0, :2], targets[0, :2])
        torch.testing.assert_close(main_ce.sum(), expected_main)
        torch.testing.assert_close(objective, expected_main + BRANCH_LOSS_WEIGHT * expected_aux)
        objective.backward()
        self.assertGreater(rgb.grad[0, 0].abs().sum().item(), 0)
        self.assertGreater(lidar.grad[0, :2].abs().sum().item(), 0)
        self.assertEqual(torch.count_nonzero(rgb.grad[0, 1:]).item(), 0)
        self.assertEqual(torch.count_nonzero(lidar.grad[0, 2:]).item(), 0)
        self.assertEqual(torch.count_nonzero(rgb.grad[1]).item(), 0)
        self.assertEqual(torch.count_nonzero(lidar.grad[1]).item(), 0)
