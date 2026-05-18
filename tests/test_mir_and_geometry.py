import math
import os
import sys
import unittest

import numpy as np

EXPERIMENTS_DIR = os.path.dirname(os.path.dirname(__file__))
if EXPERIMENTS_DIR not in sys.path:
    sys.path.insert(0, EXPERIMENTS_DIR)

from mccormick_compare import (
    apex_canonical,
    bowl_function,
    classify_subcase,
    half_space_line_through_point_parallel,
    half_space_through_two_points_excluding,
    is_recession_ray,
    ray_directions_canonical,
    ray_intersection_with_bowl,
)


class TestMirAndParabolicGeometry(unittest.TestCase):
    def test_mir_inequality_valid_on_simple_mixed_integer_set(self):
        pi0 = 2.4
        floor_pi0 = math.floor(pi0)
        f0 = pi0 - floor_pi0
        for y1 in range(-3, 8):
            for y2 in np.linspace(0.0, 8.0, 41):
                if y1 <= pi0 + y2 + 1e-12:
                    self.assertLessEqual(y1, floor_pi0 + y2 / (1.0 - f0) + 1e-12)

    def test_mir_cut_can_separate_point_in_k_not_in_hull(self):
        pi0 = 2.4
        floor_pi0 = math.floor(pi0)
        f0 = pi0 - floor_pi0
        y1, y2 = 2.3, 0.1
        self.assertLessEqual(y1 - y2, pi0)
        self.assertGreaterEqual(y2, 0.0)
        self.assertGreater(y1, floor_pi0 + y2 / (1.0 - f0))

    def test_containment_boundary_and_solid_subcases(self):
        Delta = -1.0
        c = np.zeros(2)
        phi1 = 0.0
        phi2 = -10.0
        angle = 0.65
        D = np.array([
            [math.cos(math.pi - angle), math.sin(math.pi - angle)],
            [math.cos(math.pi + angle), math.sin(math.pi + angle)],
        ])
        self.assertEqual(classify_subcase(D, c, Delta, phi1, phi2, m_plus=0), "4a")
        self.assertEqual(classify_subcase(D, c, Delta, phi1, phi2, m_plus=1), "4b")

    def test_interior_apex_two_secant_subcases(self):
        Delta = -1.0
        D = np.eye(2)
        c = np.zeros(2)
        phi1 = 2.0
        phi2 = 1.0
        apex = apex_canonical(D, c, phi1, phi2)
        self.assertLess(bowl_function(apex, Delta), 0.0)
        r1, r2 = ray_directions_canonical(D)
        self.assertFalse(is_recession_ray(r1))
        self.assertFalse(is_recession_ray(r2))
        self.assertTrue(ray_intersection_with_bowl(apex, r1, Delta))
        self.assertTrue(ray_intersection_with_bowl(apex, r2, Delta))
        self.assertEqual(classify_subcase(D, c, Delta, phi1, phi2, m_plus=0), "6i-a")
        self.assertEqual(classify_subcase(D, c, Delta, phi1, phi2, m_plus=1), "6i-b")

    def test_interior_apex_recession_ray_subcases(self):
        Delta = -1.0
        D = np.array([[-1.0, 0.0], [0.0, 1.0]])
        c = np.zeros(2)
        phi1 = -2.0
        phi2 = 1.0
        apex = apex_canonical(D, c, phi1, phi2)
        self.assertLess(bowl_function(apex, Delta), 0.0)
        r1, r2 = ray_directions_canonical(D)
        self.assertTrue(is_recession_ray(r1))
        self.assertFalse(is_recession_ray(r2))
        self.assertTrue(ray_intersection_with_bowl(apex, r2, Delta))
        self.assertEqual(classify_subcase(D, c, Delta, phi1, phi2, m_plus=0), "6ii-a")
        self.assertEqual(classify_subcase(D, c, Delta, phi1, phi2, m_plus=1), "6ii-b")

    def test_chord_halfspace_excludes_apex_and_contains_mid_arc_point(self):
        Delta = -1.0
        apex = np.array([-1.0, -1.0])
        v1 = apex + 2.0 * np.array([1.0, 0.0])
        v2 = apex + 2.0 * np.array([0.0, 1.0])
        hp = half_space_through_two_points_excluding(v1, v2, apex)
        a, b, c = hp
        self.assertGreater(a * apex[0] + b * apex[1], c)
        mid_arc = np.array([-0.25, 0.5])
        self.assertLessEqual(a * mid_arc[0] + b * mid_arc[1], c + 1e-12)

    def test_recession_halfspace_excludes_apex(self):
        apex = np.array([1.0, -1.0])
        point = np.array([0.0, 0.0])
        direction = np.array([-1.0, 0.0])
        a, b, c = half_space_line_through_point_parallel(point, direction, apex)
        self.assertGreater(a * apex[0] + b * apex[1], c)
        branch_point = np.array([-2.0, 0.0])
        self.assertLessEqual(a * branch_point[0] + b * branch_point[1], c + 1e-12)


if __name__ == "__main__":
    unittest.main()
