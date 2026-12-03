# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import numpy as np

D4_NAMES = (
    "identity", "rotate90", "rotate180", "rotate270",
    "reflect_rows", "reflect_rows_rotate90",
    "reflect_rows_rotate180", "reflect_rows_rotate270",
)


def d4_grid_views(grid: np.ndarray):
    """Yield the eight equivalent row/column indexings of a square grid."""
    arr = np.asarray(grid)
    if arr.ndim < 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected a square grid array, got {arr.shape}")
    for k, name in enumerate(D4_NAMES[:4]):
        yield name, np.rot90(arr, k=k, axes=(0, 1))
    reflected = np.flip(arr, axis=0)
    for k, name in enumerate(D4_NAMES[4:]):
        yield name, np.rot90(reflected, k=k, axes=(0, 1))


def grid_residuals_in_cell_units(predicted_xy: np.ndarray, reference_xy: np.ndarray) -> np.ndarray:
    """Convert per-point pixel residuals into local (column,row) cell units.

    The 2x2 local Jacobian is formed from the predicted image-space derivatives
    with respect to column and row indices. Solving it point-by-point accounts
    for perspective, skew, lens distortion, and non-square cell pitch; dividing
    by one scalar median pitch does not.
    """
    pred = np.asarray(predicted_xy, dtype=np.float64)
    ref = np.asarray(reference_xy, dtype=np.float64)
    if pred.ndim != 3 or pred.shape != ref.shape or pred.shape[-1] != 2 or pred.shape[0] != pred.shape[1]:
        raise ValueError(f"Expected matching N×N×2 grids, got {pred.shape} and {ref.shape}")
    n = pred.shape[0]
    if n < 2 or not np.isfinite(pred).all() or not np.isfinite(ref).all():
        raise ValueError("Grid coordinates must be finite and at least 2x2")

    d_col = np.empty_like(pred)
    d_row = np.empty_like(pred)
    d_col[:, 1:-1] = (pred[:, 2:] - pred[:, :-2]) * 0.5
    d_col[:, 0] = pred[:, 1] - pred[:, 0]
    d_col[:, -1] = pred[:, -1] - pred[:, -2]
    d_row[1:-1] = (pred[2:] - pred[:-2]) * 0.5
    d_row[0] = pred[1] - pred[0]
    d_row[-1] = pred[-1] - pred[-2]

    residual = pred - ref
    out = np.zeros((n, n, 2), dtype=np.float64)
    for r in range(n):
        for c in range(n):
            # Columns of J are the projected column and row basis vectors.
            jac = np.column_stack((d_col[r, c], d_row[r, c]))
            if not np.isfinite(jac).all() or abs(float(np.linalg.det(jac))) < 1e-8:
                out[r, c] = np.linalg.pinv(jac, rcond=1e-8) @ residual[r, c]
            else:
                out[r, c] = np.linalg.solve(jac, residual[r, c])
    return out


def d4_aligned_grid_error(predicted_xy: np.ndarray, reference_xy: np.ndarray) -> dict:
    """Return raw and best D4-aligned pixel and physically normalized cell errors.

    The best symmetry minimizes cell-space RMSE, which is invariant to the local
    row/column pitch ratio. Pixel RMSE is retained as an additional diagnostic.
    The returned aligned reference is a new array view suitable for downstream
    pointwise diagnostics.
    """
    pred = np.asarray(predicted_xy, dtype=np.float64)
    ref = np.asarray(reference_xy, dtype=np.float64)
    if pred.ndim != 3 or ref.shape != pred.shape or pred.shape[-1] != 2 or pred.shape[0] != pred.shape[1]:
        raise ValueError(f"Expected matching N×N×2 grids, got {pred.shape} and {ref.shape}")
    raw_pixel = np.linalg.norm(pred - ref, axis=2)
    raw_cell_vec = grid_residuals_in_cell_units(pred, ref)
    raw_cell = np.linalg.norm(raw_cell_vec, axis=2)
    best = None
    for name, candidate_view in d4_grid_views(ref):
        candidate = np.asarray(candidate_view, dtype=np.float64)
        pixel_errors = np.linalg.norm(pred - candidate, axis=2)
        cell_vectors = grid_residuals_in_cell_units(pred, candidate)
        cell_errors = np.linalg.norm(cell_vectors, axis=2)
        cell_rmse = float(np.sqrt(np.mean(cell_errors ** 2)))
        pixel_rmse = float(np.sqrt(np.mean(pixel_errors ** 2)))
        key = (cell_rmse, pixel_rmse)
        if best is None or key < best["key"]:
            best = {
                "key": key, "rmse": pixel_rmse,
                "median": float(np.median(pixel_errors)),
                "p90": float(np.percentile(pixel_errors, 90)),
                "cell_rmse": cell_rmse,
                "cell_median": float(np.median(cell_errors)),
                "cell_p90": float(np.percentile(cell_errors, 90)),
                "cell_errors": cell_errors,
                "cell_vectors": cell_vectors,
                "transform": name,
                "aligned_reference_xy": candidate,
            }
    assert best is not None
    return {
        "raw_rmse": float(np.sqrt(np.mean(raw_pixel ** 2))),
        "raw_cell_rmse": float(np.sqrt(np.mean(raw_cell ** 2))),
        "rmse": best["rmse"], "median": best["median"], "p90": best["p90"],
        "cell_rmse": best["cell_rmse"], "cell_median": best["cell_median"],
        "cell_p90": best["cell_p90"], "cell_errors": best["cell_errors"],
        "cell_vectors": best["cell_vectors"],
        "transform": best["transform"],
        "aligned_reference_xy": best["aligned_reference_xy"],
    }


def d4_corner_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean corner distance after matching clockwise perimeter order by D4."""
    aa = np.asarray(a, dtype=np.float64).reshape(4, 2)
    bb = np.asarray(b, dtype=np.float64).reshape(4, 2)
    orders = (
        (0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2),
        (0, 3, 2, 1), (3, 2, 1, 0), (2, 1, 0, 3), (1, 0, 3, 2),
    )
    return min(float(np.mean(np.linalg.norm(aa - bb[list(order)], axis=1)))
               for order in orders)


def deduplicate_d4_hypotheses(candidates, *, absolute_tolerance_px: float = 1.25,
                               relative_tolerance_cells: float = 0.08):
    """Keep the highest-scoring representative of each physical D4 lattice.

    Candidates are ``(score, points, params, info)`` tuples sorted by descending
    score (or are sorted here). ``info`` must contain clockwise perimeter corners
    in ``fitted_grid_corners_canvas_xy`` and may contain the local projected cell
    step as ``minimum_projected_step_px``. A translated lattice is not equivalent:
    only rotations/reflections of the same four physical corners are deduplicated.

    Returns ``(unique_candidates, duplicate_diagnostics)``. This is deliberately
    shared by the production detector and audit tooling so evaluation and
    ambiguity arbitration cannot disagree about D4 equivalence.
    """
    ordered = sorted(candidates, key=lambda item: float(item[0]), reverse=True)
    unique = []
    duplicates = []
    for candidate in ordered:
        info = candidate[3]
        corners = np.asarray(info.get("fitted_grid_corners_canvas_xy"), dtype=np.float64)
        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            # A candidate without valid physical corners cannot safely be merged.
            unique.append(candidate)
            continue
        step = max(1.0, float(info.get("minimum_projected_step_px", 0.0)))
        match = None
        for kept_index, kept in enumerate(unique):
            kept_corners = np.asarray(kept[3].get("fitted_grid_corners_canvas_xy"), dtype=np.float64)
            if kept_corners.shape != (4, 2) or not np.isfinite(kept_corners).all():
                continue
            kept_step = max(1.0, float(kept[3].get("minimum_projected_step_px", 0.0)))
            tolerance = max(float(absolute_tolerance_px),
                            float(relative_tolerance_cells) * min(step, kept_step))
            distance = d4_corner_distance(corners, kept_corners)
            if distance <= tolerance:
                match = (kept_index, distance, tolerance)
                break
        if match is None:
            unique.append(candidate)
        else:
            kept_index, distance, tolerance = match
            duplicates.append({
                "duplicate_score": float(candidate[0]),
                "kept_score": float(unique[kept_index][0]),
                "d4_corner_distance_px": float(distance),
                "tolerance_px": float(tolerance),
                "duplicate_seed_source": info.get("seed_source"),
                "kept_seed_source": unique[kept_index][3].get("seed_source"),
            })
    return unique, duplicates
