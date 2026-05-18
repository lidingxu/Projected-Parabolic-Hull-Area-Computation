import os
import sys
import unittest

import numpy as np

EXPERIMENTS_DIR = os.path.dirname(os.path.dirname(__file__))
if EXPERIMENTS_DIR not in sys.path:
    sys.path.insert(0, EXPERIMENTS_DIR)

from image import classify_quadratic_image
from mccormick_compare import compare_instance, find_instance_for_subcase


class TestExperimentGeneratorsSandbox(unittest.TestCase):
    def test_reverse_sampler_finds_each_nonconvex_case(self):
        expected_shapes = {
            "4a": "parabola",
            "4b": "solid_parabolic_region",
            "6i-a": "parabola",
            "6i-b": "solid_parabolic_region",
            "6ii-a": "parabola",
            "6ii-b": "solid_parabolic_region",
        }
        for idx, (subcase, shape) in enumerate(expected_shapes.items()):
            with self.subTest(subcase=subcase):
                rng = np.random.default_rng(100 + idx)
                inst = find_instance_for_subcase(3, subcase, rng, max_tries=300)
                self.assertIsNotNone(inst)
                res = classify_quadratic_image(inst.Theta_1, inst.theta_1, inst.Theta_2, inst.theta_2)
                self.assertEqual(res.status, "nonconvex")
                self.assertEqual(res.shape_type, shape)
                self.assertLess(res.Delta, 0.0)

    def test_convex_sdp_generator_is_classified_convex(self):
        rng = np.random.default_rng(2024)
        inst = find_instance_for_subcase(3, "convex-sdp", rng)
        self.assertIsNotNone(inst)
        res = classify_quadratic_image(inst.Theta_1, inst.theta_1, inst.Theta_2, inst.theta_2)
        self.assertEqual(res.status, "convex")
        self.assertIsNotNone(res.sdp_formulation)

    def test_small_ratio_computation_returns_valid_ratio_when_available(self):
        rng = np.random.default_rng(321)
        inst = find_instance_for_subcase(3, "4b", rng, max_tries=300)
        self.assertIsNotNone(inst)
        row = compare_instance(inst)
        self.assertIsNotNone(row.get("rho"), row.get("reason"))
        self.assertGreaterEqual(row["rho"], -1e-8)
        self.assertLessEqual(row["rho"], 1.0 + 1e-6)


if __name__ == "__main__":
    unittest.main()
