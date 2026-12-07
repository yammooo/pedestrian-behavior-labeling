import unittest

from pedestrian_behavior.experiments.e007_domain_run import gradient_reversal_self_check


class DomainGradientSmokeTests(unittest.TestCase):
    def test_reversal_scales_only_feature_gradient(self):
        self.assertEqual(gradient_reversal_self_check()["status"], "passed")


if __name__ == "__main__":
    unittest.main()
