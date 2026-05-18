import os
import sys
import unittest

import numpy as np

EXPERIMENTS_DIR = os.path.dirname(os.path.dirname(__file__))
if EXPERIMENTS_DIR not in sys.path:
    sys.path.insert(0, EXPERIMENTS_DIR)

from mccormick_compare import (
    half_space_line_through_point_parallel,
    half_space_through_two_points_excluding,
    ray_intersection_with_bowl,
)


DELTA = -1.0
TOL = 1e-9


def q(y):
    return float(y[0] - y[1] ** 2 / DELTA)


def boundary_point(t):
    return np.array([t * t / DELTA, t], dtype=float)


def in_bowl(y, tol=TOL):
    return q(y) <= tol


def in_exterior(y, tol=TOL):
    return q(y) >= -tol


def in_cone(y, apex, r1, r2, tol=TOL):
    lam = np.linalg.solve(np.column_stack([r1, r2]), y - apex)
    return bool(np.all(lam >= -tol))


def in_halfspace(y, hp, tol=TOL):
    a, b, c = hp
    return a * y[0] + b * y[1] <= c + tol


class TestParabolicHullSampling(unittest.TestCase):
    def assert_boundary_source_in_formula(self, formula, apex, r1, r2, ts):
        for t in ts:
            y = boundary_point(t)
            if in_cone(y, apex, r1, r2):
                self.assertTrue(formula(y), msg=f"boundary point {y} failed")

    def assert_solid_source_in_formula(self, formula, apex, r1, r2, points):
        for y in points:
            if in_cone(y, apex, r1, r2) and in_exterior(y):
                self.assertTrue(formula(y), msg=f"solid source point {y} failed")

    def test_containment_boundary_hull_is_parabolic_bowl(self):
        apex = np.array([3.0, 0.0])
        r1 = np.array([-1.0, 1.0])
        r2 = np.array([-1.0, -1.0])
        formula = in_bowl
        self.assert_boundary_source_in_formula(formula, apex, r1, r2, np.linspace(-4.0, 4.0, 81))
        self.assertTrue(formula(np.array([-1.0, 0.0])))
        self.assertFalse(formula(np.array([0.5, 0.0])))

    def test_containment_solid_hull_is_simplicial_cone(self):
        apex = np.array([3.0, 0.0])
        r1 = np.array([-1.0, 1.0])
        r2 = np.array([-1.0, -1.0])
        formula = lambda y: in_cone(y, apex, r1, r2)
        points = [np.array([2.0, 0.0]), np.array([0.0, 1.0]), np.array([-2.0, -1.0])]
        self.assert_solid_source_in_formula(formula, apex, r1, r2, points)
        self.assertTrue(formula(np.array([-1.0, 0.0])))
        self.assertFalse(formula(np.array([4.0, 0.0])))

    def test_noninterior_boundary_hull_is_cone_intersect_bowl(self):
        apex = np.array([1.0, -1.0])
        r1 = np.array([-1.0, 0.0])
        r2 = np.array([0.0, 1.0])
        formula = lambda y: in_cone(y, apex, r1, r2) and in_bowl(y)
        self.assertGreaterEqual(q(apex), 0.0)
        self.assert_boundary_source_in_formula(formula, apex, r1, r2, np.linspace(-1.0, 3.0, 81))
        self.assertTrue(formula(np.array([-1.0, 0.5])))
        self.assertFalse(formula(np.array([0.5, 0.0])))
        self.assertFalse(formula(np.array([-1.0, -2.0])))

    def test_noninterior_solid_hull_is_simplicial_cone(self):
        apex = np.array([1.0, -1.0])
        r1 = np.array([-1.0, 0.0])
        r2 = np.array([0.0, 1.0])
        formula = lambda y: in_cone(y, apex, r1, r2)
        points = [np.array([0.5, -0.5]), np.array([0.0, 2.0]), np.array([-3.0, 1.0])]
        self.assert_solid_source_in_formula(formula, apex, r1, r2, points)
        self.assertTrue(formula(np.array([-1.0, 0.0])))
        self.assertFalse(formula(np.array([2.0, 0.0])))

    def test_interior_two_secant_boundary_hull_is_bowl_chord_cut(self):
        apex = np.array([-2.0, -1.0])
        r1 = np.array([1.0, 0.0])
        r2 = np.array([0.0, 1.0])
        self.assertLess(q(apex), 0.0)
        v1 = apex + min(ray_intersection_with_bowl(apex, r1, DELTA)) * r1
        v2 = apex + min(ray_intersection_with_bowl(apex, r2, DELTA)) * r2
        hp = half_space_through_two_points_excluding(v1, v2, apex)
        formula = lambda y: in_bowl(y) and in_halfspace(y, hp)
        self.assert_boundary_source_in_formula(formula, apex, r1, r2, np.linspace(-1.0, 1.0, 81))
        self.assertTrue(formula(np.array([-1.0, 0.0])))
        self.assertFalse(formula(apex))

    def test_interior_two_secant_solid_hull_is_cone_chord_cut(self):
        apex = np.array([-2.0, -1.0])
        r1 = np.array([1.0, 0.0])
        r2 = np.array([0.0, 1.0])
        v1 = apex + min(ray_intersection_with_bowl(apex, r1, DELTA)) * r1
        v2 = apex + min(ray_intersection_with_bowl(apex, r2, DELTA)) * r2
        hp = half_space_through_two_points_excluding(v1, v2, apex)
        formula = lambda y: in_cone(y, apex, r1, r2) and in_halfspace(y, hp)
        points = [np.array([0.5, -1.0]), np.array([-2.0, 1.5]), np.array([0.0, 1.0])]
        self.assert_solid_source_in_formula(formula, apex, r1, r2, points)
        self.assertTrue(formula(np.array([-1.0, 0.0])))
        self.assertFalse(formula(apex))

    def test_interior_recession_boundary_hull_is_bowl_ray_cut(self):
        apex = np.array([-2.0, -1.0])
        r_rec = np.array([-1.0, 0.0])
        r_cross = np.array([0.0, 1.0])
        self.assertLess(q(apex), 0.0)
        v = apex + min(ray_intersection_with_bowl(apex, r_cross, DELTA)) * r_cross
        hp = half_space_line_through_point_parallel(v, r_rec, apex)
        formula = lambda y: in_bowl(y) and in_halfspace(y, hp)
        self.assert_boundary_source_in_formula(formula, apex, r_rec, r_cross, np.linspace(0.0, 4.0, 81))
        self.assertTrue(formula(np.array([-3.0, 1.5])))
        self.assertFalse(formula(apex))

    def test_interior_recession_solid_hull_is_cone_ray_cut(self):
        apex = np.array([-2.0, -1.0])
        r_rec = np.array([-1.0, 0.0])
        r_cross = np.array([0.0, 1.0])
        v = apex + min(ray_intersection_with_bowl(apex, r_cross, DELTA)) * r_cross
        hp = half_space_line_through_point_parallel(v, r_rec, apex)
        formula = lambda y: in_cone(y, apex, r_rec, r_cross) and in_halfspace(y, hp)
        points = [np.array([-4.0, 1.5]), np.array([-1.5, 2.0]), np.array([-2.0, 3.0])]
        self.assert_solid_source_in_formula(formula, apex, r_rec, r_cross, points)
        self.assertTrue(formula(np.array([-3.0, 1.5])))
        self.assertFalse(formula(apex))


if __name__ == "__main__":
    unittest.main()
