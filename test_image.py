import unittest

from image import classify_quadratic_image


class TestQuadraticImageClassifier(unittest.TestCase):
    def test_parabola_nonconvex(self):
        # F(x) = (-x^2, x), canonical parabola y1 = -y2^2.
        res = classify_quadratic_image(
            [[-1.0]], [0.0],
            [[0.0]], [1.0],
        )
        self.assertEqual(res.status, "nonconvex")
        self.assertEqual(res.shape_type, "parabola")
        self.assertEqual(res.m_plus, 0)
        self.assertAlmostEqual(res.Delta, -1.0)

    def test_solid_parabolic_nonconvex(self):
        # F(x1,x2) = (x1^2 - x2^2, x2), canonical solid y1 >= -y2^2.
        res = classify_quadratic_image(
            [[1.0, 0.0], [0.0, -1.0]], [0.0, 0.0],
            [[0.0, 0.0], [0.0, 0.0]], [0.0, 1.0],
        )
        self.assertEqual(res.status, "nonconvex")
        self.assertEqual(res.shape_type, "solid_parabolic_region")
        self.assertEqual(res.m_plus, 1)
        self.assertEqual(res.m_minus, 1)
        self.assertAlmostEqual(res.Delta, -1.0)

    def test_convex_linearly_independent_outputs_sdp(self):
        res = classify_quadratic_image(
            [[1.0, 0.0], [0.0, 0.0]], [0.0, 0.0],
            [[0.0, 0.0], [0.0, 1.0]], [0.0, 0.0],
        )
        self.assertEqual(res.status, "convex")
        self.assertIn("linearly independent", res.reason)
        self.assertIsNotNone(res.sdp_formulation)
        self.assertEqual(res.sdp_formulation["variables"]["X"], "symmetric 2 x 2 matrix")
        self.assertIn("positive semidefinite", res.sdp_formulation["psd_constraint"])

    def test_discarded_direction_but_opposite_certifies(self):
        # One candidate has Delta > 0 or t2 = 0; the opposite orientation certifies.
        res = classify_quadratic_image(
            [[1.0, 0.0], [0.0, -1.0]], [0.0, 0.0],
            [[0.0, 0.0], [0.0, 0.0]], [1.0, 0.0],
        )
        self.assertEqual(res.status, "nonconvex")
        reasons = [r.get("discard_reason", "") for r in res.candidate_reports or []]
        self.assertTrue(any("Delta > 0" in r or "t2 == 0" in r for r in reasons))


if __name__ == "__main__":
    unittest.main()
