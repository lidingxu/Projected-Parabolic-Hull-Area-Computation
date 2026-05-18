import os
import sys
import unittest

import numpy as np

EXPERIMENTS_DIR = os.path.dirname(os.path.dirname(__file__))
if EXPERIMENTS_DIR not in sys.path:
    sys.path.insert(0, EXPERIMENTS_DIR)

from image import classify_quadratic_image
from mccormick_compare import haar_orthogonal, reverse_canonical_transform


class TestAppendixCanonicalTheorems(unittest.TestCase):
    def assert_nonconvex_shape(self, res, shape_type, m_plus=None, delta_sign=None):
        self.assertEqual(res.status, "nonconvex")
        self.assertEqual(res.shape_type, shape_type)
        if m_plus is not None:
            self.assertEqual(res.m_plus, m_plus)
        if delta_sign == "negative":
            self.assertLess(res.Delta, 0.0)
        elif delta_sign == "zero":
            self.assertAlmostEqual(res.Delta, 0.0, places=8)

    def test_delta_negative_boundary_parabola(self):
        res = classify_quadratic_image(
            [[-1.0]], [0.0],
            [[0.0]], [1.0],
        )
        self.assert_nonconvex_shape(res, "parabola", m_plus=0, delta_sign="negative")
        self.assertAlmostEqual(res.t1, 0.0, places=8)
        self.assertNotAlmostEqual(res.t2, 0.0, places=8)

    def test_delta_negative_solid_parabolic_region(self):
        res = classify_quadratic_image(
            [[1.0, 0.0], [0.0, -1.0]], [0.0, 0.0],
            [[0.0, 0.0], [0.0, 0.0]], [0.0, 1.0],
        )
        self.assert_nonconvex_shape(res, "solid_parabolic_region", m_plus=1, delta_sign="negative")
        self.assertEqual(res.m_minus, 1)

    def test_delta_zero_plane_missing_line(self):
        res = classify_quadratic_image(
            [[1.0, 0.0], [0.0, -1.0]], [0.0, 0.0],
            [[0.0, 0.0], [0.0, 0.0]], [1.0, 1.0],
        )
        self.assert_nonconvex_shape(res, "punctured_plane_axis", m_plus=1, delta_sign="zero")
        self.assertNotAlmostEqual(res.t2, 0.0, places=8)

    def test_delta_zero_plane_missing_ray(self):
        res = classify_quadratic_image(
            np.diag([1.0, 1.0, -1.0]), [0.0, 0.0, 0.0],
            np.zeros((3, 3)), [1.0, 0.0, 1.0],
        )
        self.assert_nonconvex_shape(res, "plane_missing_negative_ray", m_plus=2, delta_sign="zero")
        self.assertNotAlmostEqual(res.t2, 0.0, places=8)

    def test_delta_positive_candidate_is_discarded(self):
        res = classify_quadratic_image(
            [[1.0, 0.0], [0.0, -1.0]], [0.0, 0.0],
            [[0.0, 0.0], [0.0, 0.0]], [1.0, 0.0],
        )
        self.assertEqual(res.status, "nonconvex")
        reasons = [r.get("discard_reason", "") for r in res.candidate_reports or []]
        self.assertTrue(any("Delta > 0" in reason or "t2 == 0" in reason for reason in reasons))

    def test_t2_zero_degenerate_line_is_convex(self):
        res = classify_quadratic_image(
            [[1.0, 0.0], [0.0, -1.0]], [0.0, 0.0],
            [[0.0, 0.0], [0.0, 0.0]], [0.0, 0.0],
        )
        self.assertEqual(res.status, "convex")
        reasons = [r.get("discard_reason", "") for r in res.candidate_reports or []]
        self.assertTrue(any("t2 == 0" in reason for reason in reasons))

    def test_common_kernel_linear_part_yields_convex_sdp_form(self):
        theta1 = [0.0, 0.0, 1.0]
        theta2 = [0.0, 1.0, 0.0]
        res = classify_quadratic_image(
            np.diag([1.0, -1.0, 0.0]), theta1,
            np.zeros((3, 3)), theta2,
        )
        self.assertEqual(res.status, "convex")
        self.assertIn("common kernel", res.reason)
        self.assertIsNotNone(res.sdp_formulation)

    def test_linearly_independent_quadratic_parts_are_convex(self):
        res = classify_quadratic_image(
            [[1.0, 0.0], [0.0, 0.0]], [0.0, 0.0],
            [[0.0, 0.0], [0.0, 1.0]], [0.0, 0.0],
        )
        self.assertEqual(res.status, "convex")
        self.assertIn("linearly independent", res.reason)
        self.assertIsNotNone(res.sdp_formulation)

    def test_reverse_canonical_transform_preserves_delta_negative_shape(self):
        rng = np.random.default_rng(7)
        n = 4
        m_plus = 2
        Delta = -1.25
        eta = 0.4
        R = haar_orthogonal(n, rng)
        D = haar_orthogonal(2, rng)
        Theta1, theta1, Theta2, theta2 = reverse_canonical_transform(n, m_plus, Delta, eta, R, D)
        res = classify_quadratic_image(Theta1, theta1, Theta2, theta2)
        self.assert_nonconvex_shape(res, "solid_parabolic_region", m_plus=m_plus, delta_sign="negative")
        self.assertAlmostEqual(abs(res.Delta), abs(Delta), places=7)

    def test_randomized_reverse_canonical_boundary_cases(self):
        for seed in range(20):
            with self.subTest(seed=seed):
                rng = np.random.default_rng(seed)
                n = int(rng.integers(2, 7))
                Delta = -float(rng.uniform(0.25, 3.0))
                R = haar_orthogonal(n, rng)
                D = haar_orthogonal(2, rng)
                Theta1, theta1, Theta2, theta2 = reverse_canonical_transform(n, 0, Delta, 0.0, R, D)
                res = classify_quadratic_image(Theta1, theta1, Theta2, theta2)
                self.assert_nonconvex_shape(res, "parabola", m_plus=0, delta_sign="negative")
                self.assertAlmostEqual(abs(res.Delta), abs(Delta), places=7)

    def test_randomized_reverse_canonical_solid_cases(self):
        for seed in range(20, 45):
            with self.subTest(seed=seed):
                rng = np.random.default_rng(seed)
                n = int(rng.integers(3, 8))
                m_plus = int(rng.integers(1, n))
                Delta = -float(rng.uniform(0.25, 3.0))
                eta = float(rng.uniform(0.0, 1.0))
                R = haar_orthogonal(n, rng)
                D = haar_orthogonal(2, rng)
                Theta1, theta1, Theta2, theta2 = reverse_canonical_transform(n, m_plus, Delta, eta, R, D)
                res = classify_quadratic_image(Theta1, theta1, Theta2, theta2)
                self.assert_nonconvex_shape(res, "solid_parabolic_region", m_plus=m_plus, delta_sign="negative")
                self.assertAlmostEqual(abs(res.Delta), abs(Delta), places=7)

    def test_randomized_convex_rejections_for_bad_delta_or_zero_t2(self):
        for seed in range(10):
            with self.subTest(seed=seed):
                rng = np.random.default_rng(1000 + seed)
                scale = float(rng.uniform(0.5, 2.0))
                Theta1 = scale * np.diag([1.0, -1.0])
                Theta2 = np.zeros((2, 2))
                theta1 = np.zeros(2)
                theta2 = np.zeros(2)
                res = classify_quadratic_image(Theta1, theta1, Theta2, theta2)
                self.assertEqual(res.status, "convex")
                reasons = [r.get("discard_reason", "") for r in res.candidate_reports or []]
                self.assertTrue(any("t2 == 0" in reason for reason in reasons))


if __name__ == "__main__":
    unittest.main()
