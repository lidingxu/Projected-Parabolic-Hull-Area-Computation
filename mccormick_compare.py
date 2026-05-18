#!/usr/bin/env python3
"""
Projected RLT vs. parabolic-hull volume comparison.

For two nonconvex quadratics F(x) = (x^T Theta_i x + theta_i^T x), i=1,2,
over the box [0,1]^n, we compare the parabolic convex hull H_par = cl conv(Y_P)
with the projection of the first-level box RLT relaxation H_rlt onto the
range space (y_1, y_2).

Metric:
    rho = vol(H_par intersect H_rlt) / vol(H_rlt).

Subcases covered:
    - Theorem 4 (Containment Case):
        4a:  S = bd(C),       C subset K_P.
        4b:  S = cl(C^c),     C subset K_P.
    - Theorem 6 (Interior-Apex Case):
        6i-a:  case (i),  S = bd(C).
        6i-b:  case (i),  S = cl(C^c).
        6ii-a: case (ii), S = bd(C).
        6ii-b: case (ii), S = cl(C^c).

n in {3, 4, 5, 6, 7, 8}, 5 instances per (n, subcase).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cvxpy as cp
import numpy as np
from pyscipopt import Model, quicksum
from scipy.spatial import ConvexHull
from shapely.geometry import Polygon

import image  # local: experiments/image.py

DEFAULT_SEED = 1
DEFAULT_N = [3, 4, 5, 6, 7, 8]
DEFAULT_SUBCASES = ["4a", "4b", "6i-a", "6i-b", "6ii-a", "6ii-b", "convex-sdp"]


# --- 2D polygon geometry: areas and clipping --------------------------------

def polygon_area(pts: np.ndarray) -> float:
    """Shoelace area of a 2D polygon given counter-clockwise (or any) order."""
    if len(pts) < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def clip_convex_polygon(subject: np.ndarray, half_planes: List[Tuple[float, float, float]]) -> np.ndarray:
    """Sutherland-Hodgman clipping of a convex polygon by half-planes.

    Each half-plane is represented as (a, b, c) meaning a*x + b*y <= c.
    Returns vertex array (m, 2)."""
    poly = subject.copy()
    for a, b, c in half_planes:
        if len(poly) == 0:
            return poly
        new_poly: List[np.ndarray] = []
        m = len(poly)
        for i in range(m):
            P = poly[i]
            Pn = poly[(i + 1) % m]
            inside_P = a * P[0] + b * P[1] <= c + 1e-12
            inside_Pn = a * Pn[0] + b * Pn[1] <= c + 1e-12
            if inside_P:
                new_poly.append(P)
                if not inside_Pn:
                    # exit edge: compute intersection
                    new_poly.append(_segment_halfplane_intersection(P, Pn, a, b, c))
            else:
                if inside_Pn:
                    new_poly.append(_segment_halfplane_intersection(P, Pn, a, b, c))
        poly = np.asarray(new_poly) if new_poly else np.zeros((0, 2))
    return poly


def _segment_halfplane_intersection(P: np.ndarray, Pn: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Intersect segment P->Pn with the line a*x + b*y = c."""
    dP = a * P[0] + b * P[1] - c
    dPn = a * Pn[0] + b * Pn[1] - c
    denom = dP - dPn
    if abs(denom) < 1e-15:
        return P
    t = dP / denom
    return P + t * (Pn - P)


def order_ccw(pts: np.ndarray) -> np.ndarray:
    """Order 2D points counter-clockwise around their centroid."""
    if len(pts) < 3:
        return pts
    centroid = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    order = np.argsort(angles)
    return pts[order]


def as_polygon(pts: np.ndarray) -> Polygon:
    """Convert points to a valid Shapely polygon; returns empty polygon if degenerate."""
    if len(pts) < 3:
        return Polygon()
    poly = Polygon(order_ccw(pts))
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly


# --- RLT polytope --------------------------------------------------------

def upper_idx_map(n: int) -> Dict[Tuple[int, int], int]:
    """Map (i, j) with i <= j to flattened upper-triangular index."""
    idx: Dict[Tuple[int, int], int] = {}
    k = 0
    for i in range(n):
        for j in range(i, n):
            idx[(i, j)] = k
            k += 1
    return idx


def build_mccormick(n: int) -> Tuple[np.ndarray, np.ndarray, Dict[Tuple[int, int], int]]:
    """Return (A, b) with A z <= b describing the first-level box RLT polytope on [0,1]^n.

    Variable layout: z = (x_1, ..., x_n, X_{ij} for i <= j).
    """
    xidx = upper_idx_map(n)
    n_X = len(xidx)
    n_var = n + n_X
    rows: List[Tuple[np.ndarray, float]] = []

    def emit(coeffs: Dict[int, float], rhs: float) -> None:
        row = np.zeros(n_var)
        for k, v in coeffs.items():
            row[k] = v
        rows.append((row, rhs))

    def Xpos(i: int, j: int) -> int:
        if i > j:
            i, j = j, i
        return n + xidx[(i, j)]

    # Box bounds: 0 <= x_i <= 1
    for i in range(n):
        emit({i: -1.0}, 0.0)  # -x_i <= 0
        emit({i: 1.0}, 1.0)   # x_i <= 1

    # Diagonal X_{ii} = x_i^2 envelopes on [0, 1]
    for i in range(n):
        emit({Xpos(i, i): -1.0}, 0.0)                      # X_{ii} >= 0
        emit({i: 2.0, Xpos(i, i): -1.0}, 1.0)              # X_{ii} >= 2 x_i - 1
        emit({i: -1.0, Xpos(i, i): 1.0}, 0.0)              # X_{ii} <= x_i

    # Off-diagonal X_{ij} = x_i x_j envelopes on [0, 1]^2
    for i in range(n):
        for j in range(i + 1, n):
            emit({Xpos(i, j): -1.0}, 0.0)                          # X_{ij} >= 0
            emit({i: 1.0, j: 1.0, Xpos(i, j): -1.0}, 1.0)          # X_{ij} >= x_i + x_j - 1
            emit({i: -1.0, Xpos(i, j): 1.0}, 0.0)                  # X_{ij} <= x_i
            emit({j: -1.0, Xpos(i, j): 1.0}, 0.0)                  # X_{ij} <= x_j

    A = np.array([r[0] for r in rows])
    b = np.array([r[1] for r in rows])
    return A, b, xidx


def y_coefficients(Theta: np.ndarray, theta: np.ndarray, n: int, xidx: Dict[Tuple[int, int], int]) -> np.ndarray:
    """Return c such that y = c^T z, with z = (x, vec(X_upper))."""
    n_X = len(xidx)
    c = np.zeros(n + n_X)
    for i in range(n):
        c[i] = theta[i]
    for (i, j), k in xidx.items():
        if i == j:
            c[n + k] = Theta[i, i]
        else:
            # <Theta, X> = sum Theta_{ij} X_{ij} over full matrix; with X symmetric and stored
            # only upper, we get 2 * Theta_{ij} for i < j.
            c[n + k] = 2.0 * Theta[i, j]
    return c


def project_mccormick(A: np.ndarray, b: np.ndarray, c1: np.ndarray, c2: np.ndarray, n_dirs: int = 360) -> np.ndarray:
    """Compute support points of the projection { (c1·z, c2·z) : A z <= b } via SCIP LPs."""
    n_var = A.shape[1]
    model = Model()
    model.hideOutput()
    z_vars = [model.addVar(lb=None, ub=None, vtype="C", name=f"z_{j}") for j in range(n_var)]
    for i in range(A.shape[0]):
        nz = np.flatnonzero(np.abs(A[i]) > 1e-15)
        model.addCons(quicksum(float(A[i, j]) * z_vars[j] for j in nz) <= float(b[i]))

    obj = quicksum(0.0 * z_vars[j] for j in range(n_var))
    model.setObjective(obj, "maximize")
    model.setParam("display/verblevel", 0)

    pts = []
    for k in range(n_dirs):
        ang = 2 * np.pi * k / n_dirs
        cdir = np.cos(ang) * c1 + np.sin(ang) * c2
        model.freeTransform()
        obj = quicksum(float(cdir[j]) * z_vars[j] for j in range(n_var) if abs(cdir[j]) > 1e-15)
        model.setObjective(obj, "maximize")
        model.optimize()
        if model.getStatus() == "optimal":
            sol = model.getBestSol()
            z = np.array([model.getSolVal(sol, var) for var in z_vars])
            pts.append((float(c1 @ z), float(c2 @ z)))
    return np.asarray(pts)


def hull_polygon_from_points(pts: np.ndarray) -> np.ndarray:
    if len(pts) < 3:
        return np.zeros((0, 2))
    try:
        hull = ConvexHull(pts)
    except Exception:
        return np.zeros((0, 2))
    return pts[hull.vertices]


def H_mc_polygon(Theta1: np.ndarray, theta1: np.ndarray, Theta2: np.ndarray, theta2: np.ndarray, phi1: float, phi2: float, n: int) -> np.ndarray:
    A, b, xidx = build_mccormick(n)
    c1 = y_coefficients(Theta1, theta1, n, xidx)
    c2 = y_coefficients(Theta2, theta2, n, xidx)
    pts = project_mccormick(A, b, c1, c2, n_dirs=360)
    poly = hull_polygon_from_points(pts)
    if len(poly) < 3:
        return np.zeros((0, 2))
    # Intersect with K_P = {y_1 >= -phi1, y_2 >= -phi2}
    half_planes = [(-1.0, 0.0, phi1), (0.0, -1.0, phi2)]
    return clip_convex_polygon(poly, half_planes)


def project_convex_sdp(Theta1: np.ndarray, theta1: np.ndarray, Theta2: np.ndarray, theta2: np.ndarray, phi1: float, phi2: float, n_dirs: int = 180) -> np.ndarray:
    """Approximate the convex joint-range SDP lift intersected with K_P by support SDP sampling.

    The SDP is the closed Shor lift:
        [[X, x], [x^T, 1]] >= 0,
        y_i = <Theta_i, X> + theta_i^T x,
        phi_i + y_i >= 0.
    """
    n = Theta1.shape[0]
    X = cp.Variable((n, n), symmetric=True)
    x = cp.Variable(n)
    y1 = cp.trace(Theta1 @ X) + theta1 @ x
    y2 = cp.trace(Theta2 @ X) + theta2 @ x
    one = np.ones((1, 1))
    psd = cp.bmat([[X, cp.reshape(x, (n, 1), order="C")], [cp.reshape(x, (1, n), order="C"), one]])
    constraints = [psd >> 0, phi1 + y1 >= 0, phi2 + y2 >= 0]
    pts = []
    for k in range(n_dirs):
        ang = 2 * np.pi * k / n_dirs
        obj = cp.Maximize(np.cos(ang) * y1 + np.sin(ang) * y2)
        prob = cp.Problem(obj, constraints)
        try:
            prob.solve(solver=cp.SCS, verbose=False, eps=1e-5, max_iters=20000)
        except Exception:
            continue
        if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            pts.append((float(y1.value), float(y2.value)))
    return np.asarray(pts)


def H_sdp_polygon(Theta1: np.ndarray, theta1: np.ndarray, Theta2: np.ndarray, theta2: np.ndarray, phi1: float, phi2: float) -> np.ndarray:
    pts = project_convex_sdp(Theta1, theta1, Theta2, theta2, phi1, phi2)
    return hull_polygon_from_points(pts)


# --- Parabolic hull H_par per case ----------------------------------------

def parabolic_arc(y2_lo: float, y2_hi: float, Delta: float, samples: int = 400) -> np.ndarray:
    ys = np.linspace(y2_lo, y2_hi, samples)
    xs = ys * ys / Delta
    return np.column_stack((xs, ys))


def transform_canonical_to_original(pts_tilde: np.ndarray, D: np.ndarray, c: np.ndarray) -> np.ndarray:
    return (pts_tilde + c) @ D.T  # since y = D (y_tilde + c) = D y_tilde + D c


def K_tilde_P_halfplanes(D: np.ndarray, c: np.ndarray, phi1: float, phi2: float) -> List[Tuple[float, float, float]]:
    """K_P in canonical coords: a_i^T y_tilde <= -tilde_phi_i.

    From phi_i + (D y_tilde + D c)_i >= 0:
        D[i,:] · y_tilde >= -phi_i - (D c)_i
    i.e.,  -D[i,:] · y_tilde <= phi_i + (D c)_i
    """
    Dc = D @ c
    return [
        (-D[0, 0], -D[0, 1], phi1 + Dc[0]),
        (-D[1, 0], -D[1, 1], phi2 + Dc[1]),
    ]


def apex_canonical(D: np.ndarray, c: np.ndarray, phi1: float, phi2: float) -> np.ndarray:
    """Apex of K_P in original coords is y' = (-phi1, -phi2). Convert to canonical."""
    y_apex_orig = np.array([-phi1, -phi2])
    return D.T @ y_apex_orig - c


def ray_directions_canonical(D: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Boundary ray directions of K_P in canonical coords."""
    return D[0, :].copy(), D[1, :].copy()


def bowl_function(y_tilde: np.ndarray, Delta: float) -> float:
    return float(y_tilde[0] - y_tilde[1] ** 2 / Delta)


def ray_intersection_with_bowl(apex: np.ndarray, direction: np.ndarray, Delta: float, lam_max: float = 1e6) -> List[float]:
    """Return non-negative roots lambda of q(apex + lam * direction) = 0."""
    # (a1 + lam d1) - (a2 + lam d2)^2 / Delta = 0
    a1, a2 = float(apex[0]), float(apex[1])
    d1, d2 = float(direction[0]), float(direction[1])
    A = -(d2 * d2) / Delta
    B = d1 - 2 * a2 * d2 / Delta
    C = a1 - (a2 * a2) / Delta
    if abs(A) < 1e-14:
        if abs(B) < 1e-14:
            return []
        lam = -C / B
        return [lam] if lam >= -1e-12 else []
    disc = B * B - 4 * A * C
    if disc < -1e-12:
        return []
    disc = max(disc, 0.0)
    sq = math.sqrt(disc)
    lams = [(-B - sq) / (2 * A), (-B + sq) / (2 * A)]
    return [lam for lam in lams if lam >= -1e-9 and lam <= lam_max]


def is_recession_ray(direction: np.ndarray, tol: float = 1e-9) -> bool:
    return abs(direction[1]) <= tol and direction[0] < -tol


def half_space_through_two_points_excluding(p1: np.ndarray, p2: np.ndarray, exclude: np.ndarray) -> Tuple[float, float, float]:
    """Half-plane bounded by the line p1-p2, oriented to exclude `exclude`.

    Returns (a, b, c) with a*x + b*y <= c containing all points NOT on the apex side.
    """
    n = np.array([p2[1] - p1[1], -(p2[0] - p1[0])])  # normal to the line
    rhs = float(n @ p1)
    if float(n @ exclude) <= rhs:
        # apex satisfies <n, ·> <= rhs, so the chord-side that excludes it is <n, ·> >= rhs
        return (-float(n[0]), -float(n[1]), -rhs)
    return (float(n[0]), float(n[1]), rhs)


def half_space_line_through_point_parallel(point: np.ndarray, direction: np.ndarray, exclude: np.ndarray) -> Tuple[float, float, float]:
    """Half-plane bounded by line through `point` parallel to `direction`, excluding `exclude`."""
    p2 = point + direction
    return half_space_through_two_points_excluding(point, p2, exclude)


def classify_subcase(D: np.ndarray, c: np.ndarray, Delta: float, phi1: float, phi2: float, m_plus: int, tol: float = 1e-7) -> str:
    """Classify which subcase of Theorems 4/6 the configuration falls into.

    Returns one of:
        '4a', '4b', '6i-a', '6i-b', '6ii-a', '6ii-b', or 'other'.
    """
    apex = apex_canonical(D, c, phi1, phi2)
    r1, r2 = ray_directions_canonical(D)
    q_apex = bowl_function(apex, Delta)
    rec1 = is_recession_ray(r1)
    rec2 = is_recession_ray(r2)

    # Containment test: bowl C ⊆ K_P.
    # Necessary: (-1, 0) ∈ rec(K_P) i.e., <a_i, (-1,0)> >= 0 with a_i = D[i, :].
    # i.e., -D[0,0] >= 0 and -D[1,0] >= 0  → D[0,0] <= 0 and D[1,0] <= 0.
    contain_recession = D[0, 0] <= tol and D[1, 0] <= tol
    # Sufficient additional: every point on the parabola y_2 → ±∞ also in K_P.
    # Take a parabola sample at large |y_2| and verify both inequalities.
    if contain_recession:
        big = 1e3
        on_parabola = np.array([big * big / Delta, big])
        if (apex_in_KP_canonical(D, c, phi1, phi2, on_parabola) and
            apex_in_KP_canonical(D, c, phi1, phi2, np.array([big * big / Delta, -big]))):
            shape_kind = "boundary" if m_plus == 0 else "solid"
            return "4a" if shape_kind == "boundary" else "4b"
    # Interior-apex tests
    if q_apex < -tol:
        # apex strictly inside the bowl
        # Determine case (i) or (ii)
        n_rec = int(rec1) + int(rec2)
        if n_rec == 0:
            shape_kind = "boundary" if m_plus == 0 else "solid"
            return "6i-a" if shape_kind == "boundary" else "6i-b"
        if n_rec == 1:
            shape_kind = "boundary" if m_plus == 0 else "solid"
            return "6ii-a" if shape_kind == "boundary" else "6ii-b"
    return "other"


def apex_in_KP_canonical(D: np.ndarray, c: np.ndarray, phi1: float, phi2: float, y_tilde: np.ndarray) -> bool:
    """Check whether y_tilde lies in K_P (canonical), i.e., (D y_tilde + D c)_i + phi_i >= 0."""
    y_orig = D @ y_tilde + D @ c
    return (phi1 + y_orig[0] >= -1e-9) and (phi2 + y_orig[1] >= -1e-9)


def H_par_canonical(D: np.ndarray, c: np.ndarray, Delta: float, phi1: float, phi2: float, subcase: str, parabola_samples: int = 400, L_max: float = 50.0) -> np.ndarray:
    """Build H_par in canonical coordinates as a 2D polygon."""
    apex = apex_canonical(D, c, phi1, phi2)
    r1, r2 = ray_directions_canonical(D)
    half_planes_KP = K_tilde_P_halfplanes(D, c, phi1, phi2)

    if subcase in ("4a", "6i-a", "6ii-a"):
        # boundary case: hull is C ∩ (K_P or H_chord/H_v)
        # Build C as a polygon: closed parabolic bowl, clipped by K_P.
        # Since C is unbounded, build a finite "frame" first.
        y2_range = _frame_y2_range(D, c, phi1, phi2, Delta, L_max)
        arc = parabolic_arc(y2_range[0], y2_range[1], Delta, samples=parabola_samples)
        # The bowl is below the parabola. Close with a far-down rectangle.
        far_low = arc[:, 0].min() - 5 * (abs(arc[:, 0].min()) + L_max)
        bowl_pts = np.vstack([arc, [arc[-1, 0], arc[-1, 1]], [far_low, arc[-1, 1]], [far_low, arc[0, 1]], [arc[0, 0], arc[0, 1]]])
        # Use shoelace via explicit closure: create polygon from arc + outer corners
        bowl_pts = _build_bowl_polygon(arc, frame_far=far_low)
        bowl_clipped = clip_convex_polygon(bowl_pts, half_planes_KP)
    if subcase in ("4b", "6i-b", "6ii-b"):
        # solid case: hull is K_P (clipped if interior apex)
        # Will be filled below per subcase.
        pass

    if subcase == "4a":
        # H_par = C, but in our K_P the relevant region is C ∩ K_P.
        # Theorem 4a: conv(Y_P) = C. We treat the relevant restriction within K_P.
        return order_ccw(_build_bowl_polygon(parabolic_arc(*_frame_y2_range(D, c, phi1, phi2, Delta, L_max), Delta=Delta), frame_far=None))

    if subcase == "4b":
        # H_par = K_P (cone clipped to a frame)
        return order_ccw(_K_P_polygon(D, c, phi1, phi2, Delta, L_max))

    if subcase in ("6i-a", "6i-b"):
        v_lams = []
        for r in (r1, r2):
            roots = ray_intersection_with_bowl(apex, r, Delta)
            if not roots:
                return np.zeros((0, 2))
            v_lams.append(min(roots))
        v1 = apex + v_lams[0] * r1
        v2 = apex + v_lams[1] * r2
        chord_hp = half_space_through_two_points_excluding(v1, v2, apex)
        if subcase == "6i-a":
            # H_par = C ∩ chord half-plane, and within K_P.
            # Build C ∩ K_P and clip by chord.
            arc = parabolic_arc(min(v1[1], v2[1]) - L_max/10.0, max(v1[1], v2[1]) + L_max/10.0, Delta)
            bowl = _build_bowl_polygon(arc, frame_far=None)
            poly = clip_convex_polygon(bowl, half_planes_KP + [chord_hp])
            return poly
        else:
            poly = clip_convex_polygon(_K_P_polygon(D, c, phi1, phi2, Delta, L_max), [chord_hp])
            return poly

    if subcase in ("6ii-a", "6ii-b"):
        # Identify recession ray vs. crossing ray.
        if is_recession_ray(r1):
            r_rec, r_cross = r1, r2
        else:
            r_rec, r_cross = r2, r1
        roots = ray_intersection_with_bowl(apex, r_cross, Delta)
        if not roots:
            return np.zeros((0, 2))
        v = apex + min(roots) * r_cross
        v_hp = half_space_line_through_point_parallel(v, r_rec, apex)
        if subcase == "6ii-a":
            arc = parabolic_arc(min(apex[1], v[1]) - L_max/10.0, max(apex[1], v[1]) + L_max/10.0, Delta)
            bowl = _build_bowl_polygon(arc, frame_far=None)
            return clip_convex_polygon(bowl, half_planes_KP + [v_hp])
        else:
            return clip_convex_polygon(_K_P_polygon(D, c, phi1, phi2, Delta, L_max), [v_hp])

    return np.zeros((0, 2))


def _frame_y2_range(D: np.ndarray, c: np.ndarray, phi1: float, phi2: float, Delta: float, L_max: float = 50.0) -> Tuple[float, float]:
    apex = apex_canonical(D, c, phi1, phi2)
    return (apex[1] - L_max, apex[1] + L_max)


def _K_P_polygon(D: np.ndarray, c: np.ndarray, phi1: float, phi2: float, Delta: float, L_max: float = 50.0) -> np.ndarray:
    """Polygonal frame for the cone K_P in canonical coordinates."""
    apex = apex_canonical(D, c, phi1, phi2)
    r1, r2 = ray_directions_canonical(D)
    pts = np.array([apex, apex + L_max * r1, apex + L_max * (r1 + r2), apex + L_max * r2])
    return pts


def _build_bowl_polygon(arc: np.ndarray, frame_far: Optional[float]) -> np.ndarray:
    """Approximate the bowl C = {y_1 <= y_2^2/Delta} as a closed polygon.

    The arc is the parabola sampled in increasing y_2. We close downward (in y_1) at frame_far.
    """
    y2_lo = arc[0, 1]
    y2_hi = arc[-1, 1]
    if frame_far is None:
        frame_far = arc[:, 0].min() - 50.0
    pts = np.vstack([arc, [[frame_far, y2_hi]], [[frame_far, y2_lo]]])
    return pts


# --- Instance generation -------------------------------------------------

@dataclass
class Instance:
    n: int
    subcase: str
    Theta_1: List[List[float]]
    theta_1: List[float]
    Theta_2: List[List[float]]
    theta_2: List[float]
    phi_1: float
    phi_2: float
    seed: int


def haar_orthogonal(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample an n-by-n Haar-distributed orthogonal matrix via QR with sign correction."""
    G = rng.normal(size=(n, n))
    Q, R = np.linalg.qr(G)
    d = np.sign(np.diag(R))
    d[d == 0] = 1.0
    return Q * d


def hyperbolic_boost(n: int, idx_pos: int, idx_neg: int, eta: float) -> np.ndarray:
    """Symmetric hyperbolic boost mixing dims (idx_pos, idx_neg) by rapidity eta."""
    L = np.eye(n)
    c = math.cosh(eta)
    s = math.sinh(eta)
    L[idx_pos, idx_pos] = c
    L[idx_neg, idx_neg] = c
    L[idx_pos, idx_neg] = s
    L[idx_neg, idx_pos] = s
    return L


def reverse_canonical_transform(
    n: int,
    m_plus: int,
    Delta: float,
    eta: float,
    R: np.ndarray,
    D: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reverse the appendix canonical transformation to construct an instance.

    Steps (each inverting one piece of the appendix forward reduction):
      (a) seed in canonical input coordinates with spine
          diag(1,...,1,-1,0,...,0) (m_plus 1's, one -1, n-m_plus-1 zeros) for f_1
          and linear part t2 e_{m_plus+1} for f_2, where t2 = sqrt(-Delta);
      (b) Step-3 hyperbolic boost in the (m_plus-1, m_plus) active pair by
          rapidity eta (only when m_plus >= 1; the spine is invariant under
          this boost while the linear part picks up a positive-axis component);
      (c) Step-1+3 orthogonal rotation R in input space (Haar on O(n));
      (d) output orthogonal rotation D (Haar on O(2)).
    """
    diag = np.zeros(n)
    diag[:m_plus] = 1.0
    diag[m_plus] = -1.0
    spine_canonical = np.diag(diag)

    t2 = math.sqrt(-Delta)
    theta_canonical = np.zeros(n)
    theta_canonical[m_plus] = t2

    if m_plus >= 1 and abs(eta) > 1e-12:
        L_inv = hyperbolic_boost(n, m_plus - 1, m_plus, -eta)
        theta_canonical = L_inv @ theta_canonical

    spine_orig = R @ spine_canonical @ R.T
    theta_orig = R @ theta_canonical

    Theta_1 = D[0, 0] * spine_orig
    Theta_2 = D[1, 0] * spine_orig
    theta_1 = D[0, 1] * theta_orig
    theta_2 = D[1, 1] * theta_orig

    return Theta_1, theta_1, Theta_2, theta_2


def sample_D_for_subcase(subcase: str, rng: np.random.Generator) -> np.ndarray:
    """Subcase-aware sampling of the output orthogonal map D in O(2)."""
    if subcase.startswith("6ii"):
        sign_other = float(rng.choice([-1.0, 1.0]))
        if rng.choice([True, False]):
            return np.array([[-1.0, 0.0], [0.0, sign_other]])
        return np.array([[0.0, sign_other], [-1.0, 0.0]])
    if subcase.startswith("4"):
        center = math.pi + float(rng.uniform(-0.3, 0.3))
        half = float(rng.uniform(0.5, 1.0))
        r1 = np.array([math.cos(center - half), math.sin(center - half)])
        r2 = np.array([math.cos(center + half), math.sin(center + half)])
        return np.array([r1, r2])
    return haar_orthogonal(2, rng)


def make_convex_sdp_instance(n: int, rng: np.random.Generator, source_seed: Optional[int] = None) -> Instance:
    """Construct a convex joint-range instance using linearly independent PSD forms."""
    A = rng.normal(size=(n, n))
    Q, _ = np.linalg.qr(A)
    vals1 = np.linspace(1.0, 2.0, n)
    vals2 = np.linspace(2.0, 1.0, n)
    Theta_1 = Q @ np.diag(vals1) @ Q.T
    Theta_2 = Q @ np.diag(vals2) @ Q.T
    theta_1 = 0.1 * rng.normal(size=n)
    theta_2 = 0.1 * rng.normal(size=n)
    return Instance(
        n=n,
        subcase="convex-sdp",
        Theta_1=Theta_1.tolist(), theta_1=theta_1.tolist(),
        Theta_2=Theta_2.tolist(), theta_2=theta_2.tolist(),
        phi_1=0.0, phi_2=0.0,
        seed=int(source_seed) if source_seed is not None else int(rng.integers(0, 2**31 - 1)),
    )


def find_instance_for_subcase(
    n: int,
    subcase: str,
    rng: np.random.Generator,
    max_tries: int = 200,
    source_seed: Optional[int] = None,
) -> Optional[Instance]:
    """Sample a nonconvex instance via the reverse canonical transformation
    and reject when the resulting (Delta, D, c, phi, m_plus) does not realize
    the requested subcase."""
    if subcase == "convex-sdp":
        return make_convex_sdp_instance(n, rng, source_seed=source_seed)

    if subcase.endswith("-a") or subcase == "4a":
        m_plus = 0
    else:
        m_plus = int(rng.integers(1, n))

    for _ in range(max_tries):
        Delta = float(rng.uniform(-2.0, -0.5))
        eta = float(rng.uniform(0.0, 1.0)) if m_plus >= 1 else 0.0
        R = haar_orthogonal(n, rng)
        D = sample_D_for_subcase(subcase, rng)
        phi_1 = float(rng.uniform(-2.0, 2.0))
        phi_2 = float(rng.uniform(-2.0, 2.0))

        Theta_1, theta_1, Theta_2, theta_2 = reverse_canonical_transform(
            n, m_plus, Delta, eta, R, D
        )
        res = image.classify_quadratic_image(Theta_1, theta_1, Theta_2, theta_2)
        if res.status != "nonconvex" or res.Delta is None or res.Delta >= -1e-9:
            continue
        D_actual = np.array(res.D)
        c_actual = np.array(res.c)
        m_actual = int(res.m_plus) if res.m_plus is not None else m_plus
        actual = classify_subcase(
            D_actual, c_actual, float(res.Delta), phi_1, phi_2, m_actual
        )
        if actual == subcase:
            return Instance(
                n=n, subcase=subcase,
                Theta_1=Theta_1.tolist(), theta_1=theta_1.tolist(),
                Theta_2=Theta_2.tolist(), theta_2=theta_2.tolist(),
                phi_1=phi_1, phi_2=phi_2,
                seed=int(source_seed) if source_seed is not None else int(rng.integers(0, 2**31 - 1)),
            )
    return None


# --- Main comparison driver ----------------------------------------------

def compare_instance(inst: Instance) -> Dict[str, Any]:
    n = inst.n
    Theta_1 = np.array(inst.Theta_1)
    theta_1 = np.array(inst.theta_1)
    Theta_2 = np.array(inst.Theta_2)
    theta_2 = np.array(inst.theta_2)
    phi_1 = inst.phi_1
    phi_2 = inst.phi_2

    H_mc_orig = H_mc_polygon(Theta_1, theta_1, Theta_2, theta_2, phi_1, phi_2, n)

    if len(H_mc_orig) < 3:
        return {"instance": asdict(inst), "rho": None, "reason": "empty RLT polygon"}

    if inst.subcase == "convex-sdp":
        H_tight_orig = H_sdp_polygon(Theta_1, theta_1, Theta_2, theta_2, phi_1, phi_2)
        Delta = None
        tight_name = "sdp"
        if len(H_tight_orig) < 3:
            return {"instance": asdict(inst), "rho": None, "reason": "empty SDP polygon"}
    else:
        res = image.classify_quadratic_image(Theta_1, theta_1, Theta_2, theta_2)
        D = np.array(res.D)
        c = np.array(res.c)
        Delta = float(res.Delta)
        tight_name = "parabolic"

        # Map H_mc_orig to canonical coords to choose a finite frame enclosing H_mc.
        # Original y = D y_tilde + D c => y_tilde = D.T y - c.
        H_mc_tilde = (H_mc_orig - D @ c) @ D
        apex_tilde = apex_canonical(D, c, phi_1, phi_2)
        dists = np.linalg.norm(H_mc_tilde - apex_tilde, axis=1)
        L_max = max(50.0, float(np.max(dists)) * 2.0)
        H_par_tilde = H_par_canonical(D, c, Delta, phi_1, phi_2, inst.subcase, L_max=L_max)
        if len(H_par_tilde) < 3:
            return {"instance": asdict(inst), "rho": None, "reason": "empty parabolic polygon"}
        H_tight_orig = transform_canonical_to_original(H_par_tilde, D, c)

    poly_tight = as_polygon(H_tight_orig)
    poly_mc = as_polygon(H_mc_orig)

    area_mc = float(poly_mc.area)
    if area_mc < 1e-12:
        return {"instance": asdict(inst), "rho": None, "reason": "zero RLT area"}

    inter = poly_tight.intersection(poly_mc)
    area_inter = float(inter.area)
    rho = area_inter / area_mc
    return {
        "instance": asdict(inst),
        "tight_set": tight_name,
        "Delta": Delta,
        "area_mc": area_mc,
        "area_tight": float(poly_tight.area),
        "area_inter": area_inter,
        "rho": rho,
    }


def polygon_to_halfplanes(poly: np.ndarray) -> List[Tuple[float, float, float]]:
    """Convert a convex polygon (CCW) to halfplane representation a*x + b*y <= c."""
    poly = order_ccw(poly)
    half_planes: List[Tuple[float, float, float]] = []
    m = len(poly)
    for i in range(m):
        P, Pn = poly[i], poly[(i + 1) % m]
        edge = Pn - P
        n_vec = np.array([edge[1], -edge[0]])  # outward normal for CCW polygon
        c = float(n_vec @ P)
        half_planes.append((float(n_vec[0]), float(n_vec[1]), c))
    return half_planes


def stable_subcase_hash(subcase: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(subcase))


def run_grid(n_values: List[int], subcases: List[str], n_per: int, base_seed: int = DEFAULT_SEED) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for n in n_values:
        for subcase in subcases:
            accepted = 0
            attempts = 0
            while accepted < n_per and attempts < 200:
                attempts += 1
                seed = base_seed + 10000 * n + 100 * stable_subcase_hash(subcase) + attempts
                rng = np.random.default_rng(seed)
                inst = find_instance_for_subcase(n, subcase, rng, source_seed=seed)
                if inst is None:
                    continue
                row = compare_instance(inst)
                if row.get("rho") is None:
                    continue
                results.append({"n": n, "subcase": subcase, "trial": accepted, "seed": seed, **row})
                rho = row["rho"]
                print(f"[n={n} subcase={subcase} k={accepted}] rho = {rho:.4f}")
                accepted += 1
            if accepted < n_per:
                print(f"[n={n} subcase={subcase}] only accepted {accepted}/{n_per} after {attempts} attempts")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results_mccormick.json"))
    parser.add_argument("--n", type=int, nargs="+", default=DEFAULT_N)
    parser.add_argument("--subcases", nargs="+", default=DEFAULT_SUBCASES)
    parser.add_argument("--per", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    results = run_grid(args.n, args.subcases, args.per, args.seed)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
