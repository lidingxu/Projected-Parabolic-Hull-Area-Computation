#!/usr/bin/env python3
"""
Classify the joint range of two inhomogeneous quadratic functions

    F(x) = (x^T Theta1 x + theta1^T x,
            x^T Theta2 x + theta2^T x)

according to the constructive classification used in v3/main.tex.

If the joint range is nonconvex, the script returns an explicit canonical
shape and the affine reconstruction

    F(R^n) = D (S_tilde + c),

where D = [d, d_perp]. If the range is convex, the script returns the
closed Shor SDP lift of the convex joint range.

CLI input is JSON:
{
  "Theta1": [[...]],
  "Theta2": [[...]],
  "theta1": [...],
  "theta2": [...]
}
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ShapeResult:
    status: str
    reason: str
    shape_type: Optional[str] = None
    canonical_shape: Optional[str] = None
    d: Optional[List[float]] = None
    d_perp: Optional[List[float]] = None
    D: Optional[List[List[float]]] = None
    c: Optional[List[float]] = None
    m_plus: Optional[int] = None
    m_minus: Optional[int] = None
    Delta: Optional[float] = None
    t1: Optional[float] = None
    t2: Optional[float] = None
    candidate_reports: Optional[List[Dict[str, Any]]] = None
    sdp_formulation: Optional[Dict[str, Any]] = None


def _as_symmetric_matrix(a: Any, name: str, tol: float) -> np.ndarray:
    mat = np.asarray(a, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"{name} must be a square matrix")
    if not np.allclose(mat, mat.T, atol=tol):
        raise ValueError(f"{name} must be symmetric")
    return 0.5 * (mat + mat.T)


def _as_vector(v: Any, n: int, name: str) -> np.ndarray:
    vec = np.asarray(v, dtype=float).reshape(-1)
    if vec.shape != (n,):
        raise ValueError(f"{name} must have length {n}")
    return vec


def _nullspace(mat: np.ndarray, tol: float) -> np.ndarray:
    if mat.size == 0:
        return np.eye(mat.shape[1])
    _, s, vh = np.linalg.svd(mat, full_matrices=True)
    rank = int(np.sum(s > tol))
    return vh[rank:].T.copy()


def _matrix_dependence_direction(A1: np.ndarray, A2: np.ndarray, tol: float) -> Optional[np.ndarray]:
    # d2 A1 = d1 A2  <=>  [-vec(A2), vec(A1)] [d1, d2]^T = 0.
    M = np.column_stack((-A2.reshape(-1), A1.reshape(-1)))
    ns = _nullspace(M, tol)
    if ns.shape[1] == 0:
        return None
    d = ns[:, 0]
    norm = np.linalg.norm(d)
    if norm <= tol:
        return None
    return d / norm


def _orthonormal_completion(cols: List[np.ndarray], n: int, tol: float) -> List[np.ndarray]:
    basis: List[np.ndarray] = []
    for col in cols:
        v = np.asarray(col, dtype=float).reshape(n).copy()
        for b in basis:
            v -= np.dot(b, v) * b
        nv = np.linalg.norm(v)
        if nv > tol:
            basis.append(v / nv)
    for i in range(n):
        v = np.eye(n)[:, i]
        for b in basis:
            v -= np.dot(b, v) * b
        nv = np.linalg.norm(v)
        if nv > tol:
            basis.append(v / nv)
        if len(basis) == n:
            break
    return basis


def _diagonalizing_columns(Q: np.ndarray, tol: float) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    vals, vecs = np.linalg.eigh(Q)
    pos: List[np.ndarray] = []
    neg: List[np.ndarray] = []
    zero: List[np.ndarray] = []
    for val, vec in zip(vals, vecs.T):
        if val > tol:
            pos.append(vec / np.sqrt(val))
        elif val < -tol:
            neg.append(vec / np.sqrt(-val))
        else:
            zero.append(vec)
    return pos, neg, zero


def _format_float(x: float, tol: float) -> float:
    if abs(x) < tol:
        return 0.0
    return float(x)


def _sdp_formulation(A1: np.ndarray, A2: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> Dict[str, Any]:
    n = A1.shape[0]
    return {
        "meaning": "closed Shor SDP lift of the convex joint range",
        "set": "closure({(y1,y2): exists X in S^n, x in R^n, [[X,x],[x^T,1]] >= 0, y_i = <Theta_i,X> + theta_i^T x})",
        "psd_constraint": "[[X, x], [x^T, 1]] is positive semidefinite",
        "variables": {"X": f"symmetric {n} x {n} matrix", "x": f"R^{n}", "y": "R^2"},
        "equations": [
            "y1 = trace(Theta1 @ X) + theta1^T x",
            "y2 = trace(Theta2 @ X) + theta2^T x",
        ],
        "Theta1": A1.tolist(),
        "Theta2": A2.tolist(),
        "theta1": b1.tolist(),
        "theta2": b2.tolist(),
    }


def _convex_result(reason: str, A1: np.ndarray, A2: np.ndarray, b1: np.ndarray, b2: np.ndarray, candidate_reports: Optional[List[Dict[str, Any]]] = None) -> ShapeResult:
    return ShapeResult(
        status="convex",
        reason=reason,
        sdp_formulation=_sdp_formulation(A1, A2, b1, b2),
        candidate_reports=candidate_reports,
    )


def _candidate_shape(
    A1: np.ndarray,
    A2: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    d: np.ndarray,
    common_kernel: np.ndarray,
    tol: float,
) -> Tuple[Optional[ShapeResult], Dict[str, Any]]:
    n = A1.shape[0]
    d = d / np.linalg.norm(d)
    d_perp = np.array([-d[1], d[0]], dtype=float)
    Q = d[0] * A1 + d[1] * A2

    pos_cols, neg_cols, zero_cols = _diagonalizing_columns(Q, tol)
    m_plus = len(pos_cols)
    m_minus = len(neg_cols)
    report: Dict[str, Any] = {
        "d": d.tolist(),
        "m_plus": m_plus,
        "m_minus": m_minus,
    }

    if m_minus != 1:
        report["discard_reason"] = "m_minus != 1"
        return None, report

    # Use positive columns, then the unique negative column, then remaining zero/kernel columns.
    active_cols = pos_cols + neg_cols
    all_cols = _orthonormal_completion(active_cols + zero_cols, n, tol)
    U = np.column_stack(all_cols)

    alpha_vec = d[0] * b1 + d[1] * b2
    beta_vec = d[0] * b2 - d[1] * b1
    alpha = np.array([np.dot(alpha_vec, U[:, i]) for i in range(n)])
    beta = np.array([np.dot(beta_vec, U[:, i]) for i in range(n)])

    neg_idx = m_plus
    alpha_pos = alpha[:m_plus]
    beta_pos = beta[:m_plus]
    alpha_neg = alpha[neg_idx]
    beta_neg = beta[neg_idx]

    c_d = 0.25 * (alpha_neg**2 - float(np.dot(alpha_pos, alpha_pos)))
    c_perp = 0.5 * (beta_neg * alpha_neg - float(np.dot(beta_pos, alpha_pos)))

    if m_plus == 0:
        t1 = 0.0
        t2 = float(beta_neg)
        Delta = -t2**2
    else:
        beta_plus_norm = float(np.linalg.norm(beta_pos))
        Delta = beta_plus_norm**2 - beta_neg**2
        if Delta > tol:
            t1 = float(np.sqrt(max(Delta, 0.0)))
            t2 = 0.0
        elif Delta < -tol:
            t1 = 0.0
            t2 = float(np.sign(beta_neg) * np.sqrt(max(-Delta, 0.0)))
            if abs(t2) <= tol:
                t2 = float(np.sqrt(max(-Delta, 0.0)))
        else:
            t1 = beta_plus_norm
            t2 = float(beta_neg)
            Delta = 0.0

    report.update({
        "Delta": _format_float(float(Delta), tol),
        "t1": _format_float(float(t1), tol),
        "t2": _format_float(float(t2), tol),
        "c": [_format_float(float(c_d), tol), _format_float(float(c_perp), tol)],
    })

    if Delta > tol or abs(t2) <= tol:
        report["discard_reason"] = "Delta > 0 or t2 == 0, so condition (b4) fails"
        return None, report

    if Delta < -tol:
        if m_plus == 0:
            shape_type = "parabola"
            canonical = "S_tilde = {(y1,y2): y1 = y2^2 / Delta}, with Delta < 0"
        else:
            shape_type = "solid_parabolic_region"
            canonical = "S_tilde = {(y1,y2): y1 >= y2^2 / Delta}, with Delta < 0"
    else:
        if m_plus == 1:
            shape_type = "punctured_plane_axis"
            canonical = "S_tilde = R^2 \\ {(y1,0): y1 != 0}"
        else:
            shape_type = "plane_missing_negative_ray"
            canonical = "S_tilde = R^2 \\ {(y1,0): y1 < 0}"

    D = np.column_stack((d, d_perp))
    result = ShapeResult(
        status="nonconvex",
        reason="candidate direction satisfies m_minus = 1, Delta <= 0, and t2 != 0",
        shape_type=shape_type,
        canonical_shape=canonical,
        d=[_format_float(float(x), tol) for x in d],
        d_perp=[_format_float(float(x), tol) for x in d_perp],
        D=[[_format_float(float(x), tol) for x in row] for row in D.tolist()],
        c=[_format_float(float(c_d), tol), _format_float(float(c_perp), tol)],
        m_plus=m_plus,
        m_minus=m_minus,
        Delta=_format_float(float(Delta), tol),
        t1=_format_float(float(t1), tol),
        t2=_format_float(float(t2), tol),
    )
    return result, report


def classify_quadratic_image(
    Theta1: Any,
    theta1: Any,
    Theta2: Any,
    theta2: Any,
    tol: float = 1e-9,
) -> ShapeResult:
    A1 = _as_symmetric_matrix(Theta1, "Theta1", tol)
    A2 = _as_symmetric_matrix(Theta2, "Theta2", tol)
    n = A1.shape[0]
    if A2.shape != (n, n):
        raise ValueError("Theta2 must have the same shape as Theta1")
    b1 = _as_vector(theta1, n, "theta1")
    b2 = _as_vector(theta2, n, "theta2")

    if np.linalg.norm(A1, ord="fro") <= tol and np.linalg.norm(A2, ord="fro") <= tol:
        return _convex_result("Theta1 = Theta2 = 0, so F is affine", A1, A2, b1, b2)

    d0 = _matrix_dependence_direction(A1, A2, tol)
    if d0 is None:
        return _convex_result("Theta1 and Theta2 are linearly independent", A1, A2, b1, b2)

    common_kernel = _nullspace(np.vstack((A1, A2)), tol)
    if common_kernel.shape[1] > 0:
        if np.linalg.norm(common_kernel.T @ b1) > 10 * tol or np.linalg.norm(common_kernel.T @ b2) > 10 * tol:
            return _convex_result("linear part is nonzero on common kernel", A1, A2, b1, b2)

    reports: List[Dict[str, Any]] = []
    first_nonconvex: Optional[ShapeResult] = None
    for d in (d0, -d0):
        result, report = _candidate_shape(A1, A2, b1, b2, d, common_kernel, tol)
        reports.append(report)
        if result is not None and first_nonconvex is None:
            first_nonconvex = result

    if first_nonconvex is not None:
        first_nonconvex.candidate_reports = reports
        return first_nonconvex

    return _convex_result(
        "neither candidate direction certifies nonconvexity",
        A1,
        A2,
        b1,
        b2,
        candidate_reports=reports,
    )


def classify_from_dict(data: Dict[str, Any], tol: float = 1e-9) -> ShapeResult:
    return classify_quadratic_image(
        data["Theta1"],
        data.get("theta1", data.get("linear1")),
        data["Theta2"],
        data.get("theta2", data.get("linear2")),
        tol=tol,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify the image of two inhomogeneous quadratics.")
    parser.add_argument("json_file", help="Path to JSON input")
    parser.add_argument("--tol", type=float, default=1e-9)
    args = parser.parse_args()

    with open(args.json_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    result = classify_from_dict(data, tol=args.tol)
    print(json.dumps(asdict(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
