# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from itertools import combinations

from .data import INPUT_SIZE, letterbox_rgb, map_points_to_canvas
from image_utils import remap_rgb_no_reflection
from .model import load_grid_checkpoint
from go_vision.color import convert_input_color
from .symmetry import d4_corner_distance, deduplicate_d4_hypotheses
from grid_peak_policy import grid_peak_budget

SIZE_OPTIONS = (9, 13, 19)
RECTIFIED_SIZE = 512
RECTIFIED_FIRST = 68.0
RECTIFIED_LAST = 444.0


def _brown_distort(points, k1, k2, p1, p2, center=256.0, scale=256.0):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    x = (pts[:, 0] - center) / scale
    y = (pts[:, 1] - center) / scale
    r2 = x*x + y*y
    radial = 1.0 + k1*r2 + k2*r2*r2
    xd = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x)
    yd = y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y
    return np.stack((xd*scale + center, yd*scale + center), axis=1)


def _project_homography(params, rc):
    # rc columns are (column index, row index).
    h = np.asarray([[params[0], params[1], params[2]],
                    [params[3], params[4], params[5]],
                    [params[6], params[7], 1.0]], dtype=np.float64)
    src = np.asarray(rc, dtype=np.float64).reshape(-1, 2)
    aug = np.column_stack((src, np.ones(len(src))))
    proj = aug @ h.T
    den = np.where(np.abs(proj[:, 2]) < 1e-8, np.sign(proj[:, 2]) * 1e-8 + 1e-8, proj[:, 2])
    return proj[:, :2] / den[:, None]


def _distorted_project(params, rc):
    ideal = _project_homography(params[:8], rc)
    k1, k2, p1, p2 = params[8:12]
    return _brown_distort(ideal, k1, k2, p1, p2)


def _robust_grid_residual_cutoff(errors: np.ndarray, rows: np.ndarray,
                                 cols: np.ndarray, observed: np.ndarray) -> float:
    """Return an adaptive pixel threshold for rejecting isolated bad grid matches.

    The cutoff uses median/MAD residual statistics and is bounded by a fraction
    of the observed grid pitch. That keeps the threshold useful across 9x9,
    13x13, and 19x19 boards without letting a few large residuals inflate it.
    """
    errors = np.asarray(errors, dtype=np.float64).reshape(-1)
    valid = np.isfinite(errors)
    if not valid.any():
        return 4.0
    clean = errors[valid]
    med = float(np.median(clean))
    mad = float(np.median(np.abs(clean - med)))
    robust_cutoff = med + 3.5 * 1.4826 * mad

    # Estimate grid pitch from known adjacent row/column assignments. This is
    # resistant to occasional positional outliers because it takes the median.
    cells: dict[tuple[int, int], np.ndarray] = {}
    for row, col, xy in zip(rows, cols, observed):
        cells[(int(row), int(col))] = np.asarray(xy, dtype=np.float64)
    steps = []
    for (row, col), xy in cells.items():
        for neighbor in ((row, col + 1), (row + 1, col)):
            if neighbor in cells:
                distance = float(np.linalg.norm(cells[neighbor] - xy))
                if np.isfinite(distance) and distance > 1.0:
                    steps.append(distance)
    if steps:
        pitch = float(np.median(steps))
    else:
        finite_xy = np.asarray(observed, dtype=np.float64)
        if len(finite_xy) >= 2:
            nearest, _ = cKDTree(finite_xy).query(finite_xy, k=2, workers=1)
            nearest = nearest[:, 1]
            nearest = nearest[np.isfinite(nearest) & (nearest > 1.0)]
            pitch = float(np.median(nearest)) if len(nearest) else 20.0
        else:
            pitch = 20.0
    # Grid pitches on the normalized 512px canvas are normally ~20px (19x19)
    # to ~47px (9x9). Allow enough slack for imperfect detections while keeping
    # the robust threshold far smaller than a one-cell association error.
    # The historical 3.5px floor exceeded the entire cell pitch for small
    # 19x19 boards. That made a one-cell association error count as an inlier.
    # Adapt the floor to the median adjacent-cell distance instead.
    lower = max(0.75, min(3.5, 0.40 * pitch))
    upper = max(lower, min(8.0, 0.22 * pitch))
    return float(min(upper, max(lower, robust_cutoff)))


def _fit_mask_is_viable(mask: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> bool:
    mask = np.asarray(mask, dtype=bool)
    return (int(mask.sum()) >= max(10, int(np.ceil(0.55 * len(mask))))
            and len(np.unique(rows[mask])) >= 4
            and len(np.unique(cols[mask])) >= 4)


def fit_distortion_aware_grid(points):
    """Robustly fit lattice->image homography plus Brown-Conrady lens terms.

    `points` contains row/col assignments and image coordinates in the 512px
    model canvas. OpenCV RANSAC supplies a resistant projective initialization;
    bounded, soft-L1 nonlinear fitting then estimates perspective and lens terms.
    A median/MAD residual filter removes isolated bad associations (including a
    roughly 10% outlier tail in tested cases), and the model is refit on inliers.

    `reprojection_rmse_px` is intentionally the inlier-only RMSE used for fit
    acceptance/scoring. The all-point RMSE is reported separately so outliers
    remain visible in diagnostics instead of making a good robust fit fail.
    """
    if len(points) < 12:
        raise ValueError(f"Only {len(points)} grid intersections were detected; need at least 12 for automatic calibration")
    rows = np.asarray([p["row"] for p in points], dtype=np.int32)
    cols = np.asarray([p["col"] for p in points], dtype=np.int32)
    observed = np.asarray([[p["x"], p["y"]] for p in points], dtype=np.float64)
    if not np.isfinite(observed).all():
        raise ValueError("Detected grid points contain non-finite image coordinates")
    if len(np.unique(rows)) < 4 or len(np.unique(cols)) < 4:
        raise ValueError("Detected points do not span enough rows/columns to calibrate the board")
    lattice = np.column_stack((cols, rows)).astype(np.float32)
    h0, ransac_mask = cv2.findHomography(lattice, observed.astype(np.float32), cv2.RANSAC, 5.0)
    if h0 is None or not np.isfinite(h0).all() or abs(float(h0[2, 2])) < 1e-9:
        raise ValueError("Could not fit an initial projective grid mapping")
    h0 = h0 / h0[2, 2]
    p0 = np.asarray([h0[0, 0], h0[0, 1], h0[0, 2], h0[1, 0], h0[1, 1], h0[1, 2],
                     h0[2, 0], h0[2, 1], 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    confidence = np.asarray([max(0.05, float(p.get("confidence", 1.0))) for p in points], dtype=np.float64)
    confidence = np.sqrt(confidence / max(float(confidence.max()), 1e-8))

    def residual(params, active_mask):
        active_mask = np.asarray(active_mask, dtype=bool)
        pred = _distorted_project(params, lattice[active_mask])
        data_resid = ((pred - observed[active_mask]) * confidence[active_mask, None]).reshape(-1)
        # Mild regularization discourages implausibly large distortion when the
        # detected grid has little curvature evidence (for example a narrow crop).
        reg = np.asarray([params[8] * 0.8, params[9] * 0.25,
                          params[10] * 1.5, params[11] * 1.5])
        # Keep the radial mapping one-to-one over the supported image radii.
        r2 = np.linspace(0.0, 1.5625, 10)
        k1, k2 = float(params[8]), float(params[9])
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        derivative = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2 * r2
        physical = np.concatenate((
            np.maximum(0.0, 0.35 - radial) * 30.0,
            np.maximum(0.0, 0.06 - derivative) * 40.0,
        ))
        return np.concatenate((data_resid, reg, physical))

    lo = np.asarray([-np.inf]*8 + [-0.48, -0.12, -0.04, -0.04], dtype=np.float64)
    hi = np.asarray([ np.inf]*8 + [ 0.25,  0.22,  0.04,  0.04], dtype=np.float64)

    def optimize(active_mask, initial_params):
        return least_squares(lambda params: residual(params, active_mask), initial_params,
                             bounds=(lo, hi), loss="soft_l1", f_scale=2.0,
                             max_nfev=180, x_scale="jac")

    all_mask = np.ones(len(points), dtype=bool)
    result = optimize(all_mask, p0)
    pred = _distorted_project(result.x, lattice)
    errors = np.linalg.norm(pred - observed, axis=1)
    cutoff = _robust_grid_residual_cutoff(errors, rows, cols, observed)
    inliers = np.isfinite(errors) & (errors <= cutoff)
    if not _fit_mask_is_viable(inliers, rows, cols):
        raise ValueError(
            f"Robust grid fit found only {int(inliers.sum())}/{len(points)} inliers "
            f"at a {cutoff:.1f}px cutoff; points do not provide reliable two-dimensional support")

    # The common case has no residual outliers and needs only one nonlinear fit.
    # Refit on robust inliers only when the residual check actually finds outliers.
    if not inliers.all():
        result = optimize(inliers, result.x)
        pred = _distorted_project(result.x, lattice)
        errors = np.linalg.norm(pred - observed, axis=1)
        refined_cutoff = _robust_grid_residual_cutoff(errors, rows, cols, observed)
        refined_inliers = np.isfinite(errors) & (errors <= refined_cutoff)
        if _fit_mask_is_viable(refined_inliers, rows, cols):
            if not np.array_equal(refined_inliers, inliers):
                result = optimize(refined_inliers, result.x)
                pred = _distorted_project(result.x, lattice)
                errors = np.linalg.norm(pred - observed, axis=1)
            cutoff = refined_cutoff
            inliers = np.isfinite(errors) & (errors <= cutoff)
        else:
            # Keep the previously viable mask/cutoff as the diagnostic set; the
            # parameter vector still came from its inlier-only refit.
            inliers = np.isfinite(errors) & (errors <= cutoff)

    if not _fit_mask_is_viable(inliers, rows, cols):
        raise ValueError("Robust distortion fit lost sufficient inlier coverage after refinement")
    inlier_errors = errors[inliers]
    rmse = float(np.sqrt(np.mean(inlier_errors**2)))
    all_rmse = float(np.sqrt(np.mean(errors**2)))
    params = result.x
    h = np.asarray([[params[0], params[1], params[2]],
                    [params[3], params[4], params[5]],
                    [params[6], params[7], 1.0]], dtype=np.float64)
    ransac_inlier_count = int(np.asarray(ransac_mask, dtype=bool).sum()) if ransac_mask is not None else len(points)
    return h, {"k1": float(params[8]), "k2": float(params[9]),
               "p1": float(params[10]), "p2": float(params[11]),
               "reprojection_rmse_px": rmse,
               "inlier_reprojection_rmse_px": rmse,
               "all_points_reprojection_rmse_px": all_rmse,
               "points_used": len(points),
               "points_inlier": int(inliers.sum()),
               "points_outlier": int((~inliers).sum()),
               "inlier_fraction": float(inliers.mean()),
               "inlier_threshold_px": float(cutoff),
               "median_reprojection_error_px": float(np.median(errors)),
               "inlier_median_reprojection_error_px": float(np.median(inlier_errors)),
               "p90_reprojection_error_px": float(np.percentile(errors, 90)),
               "point_inlier_mask": inliers.tolist(),
               "point_reprojection_errors_px": errors.astype(float).tolist(),
               "ransac_inlier_points": ransac_inlier_count,
               "ransac_inlier_fraction": float(ransac_inlier_count / len(points)),
               "optimizer_success": bool(result.success),
               "optimizer_message": str(result.message)}


def _extract_heatmap_peaks(probability: np.ndarray, threshold: float = 0.035,
                           max_peaks: int = 722, nms_radius: float = 2.0):
    """Extract subpixel heatmap maxima without consulting row/column regressors.

    Returned coordinates are in the 256x256 heatmap coordinate system. Non-maximum
    suppression keeps one candidate per small response blob while preserving close
    but distinct neighboring intersections even on 19x19 boards. Production
    callers pass the board-aware max(2*N^2, 162) budget explicitly; 722 is the
    safe fallback when a caller has not supplied a board size.
    """
    prob = np.asarray(probability, dtype=np.float32)
    if prob.ndim != 2 or not np.isfinite(prob).all() or prob.size == 0:
        return np.empty((0, 2), np.float32), np.empty((0,), np.float32), {
            "heatmap_max_probability": 0.0, "raw_local_maxima": 0, "nms_peaks": 0,
            "peak_threshold": float(threshold)}
    pmax = float(prob.max())
    # Keep the peak floor relative to the strongest response while retaining a
    # modest absolute floor to reject background noise in weak heatmaps.
    peak_floor = max(0.015, min(float(threshold), pmax * 0.06))
    dilated = cv2.dilate(prob, np.ones((3, 3), np.uint8))
    mask = (prob >= dilated - 1e-7) & (prob >= peak_floor)
    ys, xs = np.where(mask)
    if not len(xs):
        return np.empty((0, 2), np.float32), np.empty((0,), np.float32), {
            "heatmap_max_probability": pmax, "raw_local_maxima": 0, "nms_peaks": 0,
            "peak_threshold": float(peak_floor)}
    values = prob[ys, xs]
    order = np.argsort(values)[::-1]
    accepted_xy: list[tuple[float, float]] = []
    accepted_conf: list[float] = []
    radius2 = float(nms_radius) ** 2
    # Exact spatial-hash acceleration of the previous greedy NMS. Buckets hold
    # the accepted subpixel centroids because the legacy suppression comparison
    # is against those centroids, not the integer peak locations. With bucket
    # width equal to the radius, only the 3x3 neighboring buckets can suppress
    # the current integer candidate; ordering and decisions remain unchanged.
    cell = max(float(nms_radius), 1.0)
    buckets: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for oi in order:
        x, y = int(xs[oi]), int(ys[oi])
        bx = int(np.floor(x / cell)); by = int(np.floor(y / cell))
        suppressed = False
        for yy in range(by - 1, by + 2):
            for xx in range(bx - 1, bx + 2):
                for ax, ay in buckets.get((xx, yy), ()):
                    if (ax - x) * (ax - x) + (ay - y) * (ay - y) < radius2:
                        suppressed = True
                        break
                if suppressed:
                    break
            if suppressed:
                break
        if suppressed:
            continue
        conf = float(prob[y, x])
        y0, y1 = max(0, y - 1), min(prob.shape[0], y + 2)
        x0, x1 = max(0, x - 1), min(prob.shape[1], x + 2)
        patch = prob[y0:y1, x0:x1]
        weights = np.maximum(patch - max(peak_floor * 0.5, conf * 0.55), 0.0)
        if float(weights.sum()) > 1e-9:
            gy, gx = np.mgrid[y0:y1, x0:x1]
            xf = float((gx * weights).sum() / weights.sum())
            yf = float((gy * weights).sum() / weights.sum())
        else:
            xf, yf = float(x), float(y)
        accepted_xy.append((xf, yf))
        accepted_conf.append(conf)
        cbx = int(np.floor(xf / cell)); cby = int(np.floor(yf / cell))
        buckets.setdefault((cbx, cby), []).append((xf, yf))
        if len(accepted_xy) >= int(max_peaks):
            break
    return np.asarray(accepted_xy, dtype=np.float32), np.asarray(accepted_conf, dtype=np.float32), {
        "heatmap_max_probability": pmax, "raw_local_maxima": int(len(xs)),
        "nms_peaks": len(accepted_xy), "peak_threshold": float(peak_floor),
        "nms_radius_heatmap_px": float(nms_radius)}


def _grid_coordinates(board_size: int) -> np.ndarray:
    rr, cc = np.mgrid[0:board_size, 0:board_size]
    return np.column_stack((cc.reshape(-1), rr.reshape(-1))).astype(np.float64)


def _homography_params_from_matrix(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h, dtype=np.float64)
    if h.shape != (3, 3) or not np.isfinite(h).all() or abs(float(h[2, 2])) < 1e-10:
        raise ValueError("Invalid homography hypothesis")
    h = h / h[2, 2]
    return np.asarray([h[0, 0], h[0, 1], h[0, 2], h[1, 0], h[1, 1], h[1, 2],
                       h[2, 0], h[2, 1], 0.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _projected_min_grid_step(projected: np.ndarray, board_size: int) -> float:
    grid = np.asarray(projected, dtype=np.float64).reshape(board_size, board_size, 2)
    steps = []
    if board_size > 1:
        steps.extend(np.linalg.norm(np.diff(grid, axis=1), axis=2).reshape(-1).tolist())
        steps.extend(np.linalg.norm(np.diff(grid, axis=0), axis=2).reshape(-1).tolist())
    good = np.asarray(steps, dtype=np.float64)
    good = good[np.isfinite(good) & (good > 0)]
    return float(np.percentile(good, 10)) if len(good) else 0.0


def _local_grid_spacing(projected: np.ndarray, board_size: int) -> np.ndarray:
    """Estimate each intersection's local cell pitch in distorted image pixels."""
    grid = np.asarray(projected, dtype=np.float64).reshape(board_size, board_size, 2)
    total = np.zeros((board_size, board_size), dtype=np.float64)
    count = np.zeros((board_size, board_size), dtype=np.float64)
    if board_size > 1:
        horizontal = np.linalg.norm(np.diff(grid, axis=1), axis=2)
        total[:, :-1] += horizontal; total[:, 1:] += horizontal
        count[:, :-1] += 1.0; count[:, 1:] += 1.0
        vertical = np.linalg.norm(np.diff(grid, axis=0), axis=2)
        total[:-1, :] += vertical; total[1:, :] += vertical
        count[:-1, :] += 1.0; count[1:, :] += 1.0
    valid = total[(count > 0) & np.isfinite(total) & (total > 0)] / count[(count > 0) & np.isfinite(total) & (total > 0)]
    fallback = float(np.median(valid)) if len(valid) else max(_projected_min_grid_step(projected, board_size), 1.0)
    spacing = np.divide(total, count, out=np.full_like(total, fallback), where=count > 0)
    spacing[~np.isfinite(spacing) | (spacing < 1.0)] = max(fallback, 1.0)
    return spacing.reshape(-1)


def _polygon_signed_distances(points: np.ndarray, polygon: np.ndarray | None) -> np.ndarray:
    """Signed Euclidean distance to a polygon: positive inside, negative outside."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if polygon is None:
        return np.full(len(pts), np.inf, dtype=np.float32)
    poly = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if len(poly) < 3 or not np.isfinite(poly).all():
        raise ValueError("ROI polygon must contain at least three finite points")
    contour = poly.reshape(-1, 1, 2)
    return np.asarray([
        cv2.pointPolygonTest(contour, (float(x), float(y)), True)
        for x, y in pts
    ], dtype=np.float32)


def _shift_lattice_params(params: np.ndarray, delta_col: int, delta_row: int,
                          scale_col: float = 1.0, scale_row: float = 1.0) -> np.ndarray:
    """Create an alternative discrete lattice phase without losing its camera model.

    The returned mapping sends grid (col,row) to the former mapping at
    (scale_col * (col + delta_col), scale_row * (row + delta_row)). Unit scales
    test pure integer translations. Slightly smaller scales also test the case
    where a false outside edge expanded a hull by one or two apparent line
    intervals, making the initial corner-to-corner pitch too large as well as
    assigning the wrong origin. Distortion coefficients remain fixed.
    """
    original = np.asarray(params, dtype=np.float64).reshape(12)
    if not (np.isfinite(scale_col) and np.isfinite(scale_row)
            and 0.5 <= float(scale_col) <= 1.25
            and 0.5 <= float(scale_row) <= 1.25):
        raise ValueError("Lattice phase scale must be finite and within [0.5, 1.25]")
    h = np.asarray([[original[0], original[1], original[2]],
                    [original[3], original[4], original[5]],
                    [original[6], original[7], 1.0]], dtype=np.float64)
    phase_transform = np.asarray([[float(scale_col), 0.0, float(scale_col) * float(delta_col)],
                                  [0.0, float(scale_row), float(scale_row) * float(delta_row)],
                                  [0.0, 0.0, 1.0]], dtype=np.float64)
    shifted_h = h @ phase_transform
    if abs(float(shifted_h[2, 2])) < 1e-10:
        raise ValueError("Integer phase shift made the homography singular")
    shifted_h /= shifted_h[2, 2]
    shifted = _homography_params_from_matrix(shifted_h)
    shifted[8:12] = original[8:12]
    return shifted


def phase_search_specs(board_size: int):
    """Return the production decoder's discrete origin/pitch alternatives.

    Keep this list in one callable location so offline training preprocessing and
    real-photo inference evaluate exactly the same integer shifts and bounded
    pitch contractions. The identity phase is intentionally added by callers.
    """
    n = int(board_size)
    if n not in (9, 13, 19):
        raise ValueError(f"Unsupported board size for phase search: {n}")
    compact_offsets = (-1, 0, 1)
    pitch_scales = (1.0, (n - 1) / float(n), (n - 1) / float(n + 1))
    specs = set()
    for delta_row in (-2, -1, 0, 1, 2):
        for delta_col in (-2, -1, 0, 1, 2):
            if delta_row != 0 or delta_col != 0:
                specs.add((delta_col, delta_row, 1.0, 1.0))
    for delta_row in compact_offsets:
        for delta_col in compact_offsets:
            for scale_row in pitch_scales:
                for scale_col in pitch_scales:
                    if delta_row == 0 and delta_col == 0 and scale_row == 1.0 and scale_col == 1.0:
                        continue
                    if scale_row == 1.0 and scale_col == 1.0:
                        continue
                    specs.add((delta_col, delta_row, scale_col, scale_row))
    return tuple(sorted(specs, key=lambda spec: (spec[3] != 1.0 or spec[2] != 1.0,
                                                 abs(spec[0]) + abs(spec[1]),
                                                 spec[1], spec[0], spec[2], spec[3])))

def _sample_gray(gray: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinearly sample a grayscale image at floating-point xy coordinates."""
    pts = np.asarray(xy, dtype=np.float32).reshape(-1, 2)
    map_x = pts[:, 0].reshape(-1, 1)
    map_y = pts[:, 1].reshape(-1, 1)
    return cv2.remap(gray, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).reshape(-1).astype(np.float32)


def _grid_line_evidence(params: np.ndarray, board_size: int,
                        scoring_rgb: np.ndarray | None) -> dict:
    """Score repeated dark grid-line segments between adjacent predicted points.

    At each cell interval, compare image luminance on the predicted line with
    nearby parallel samples. A false wooden edge can mimic one column, but the
    horizontal grid lines should not continue across the wooden margin between
    that edge and the actual first grid column. Interval-level aggregation makes
    this signal more useful for integer-origin comparison than a global edge sum.
    """
    if scoring_rgb is None:
        return {"available": False, "score": None}
    image = np.asarray(scoring_rgb)
    if image.shape != (INPUT_SIZE, INPUT_SIZE, 3):
        return {"available": False, "score": None,
                "reason": "scoring image is not the 512x512 model canvas"}
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grid_rc = _grid_coordinates(board_size)
    predicted = _distorted_project(np.asarray(params, dtype=np.float64), grid_rc)
    if not np.isfinite(predicted).all():
        return {"available": False, "score": None, "reason": "non-finite projected grid"}
    spacing = _local_grid_spacing(predicted, board_size).reshape(board_size, board_size)
    t = np.asarray([0.25, 0.50, 0.75], dtype=np.float64)

    def interval_matrix(horizontal: bool) -> np.ndarray:
        records = []
        if horizontal:
            for row in range(board_size):
                for col in range(board_size - 1):
                    records.append((col, row, 1.0, 0.0,
                                    0.5 * (spacing[row, col] + spacing[row, col + 1])))
            matrix_shape = (board_size, board_size - 1)
        else:
            for row in range(board_size - 1):
                for col in range(board_size):
                    records.append((col, row, 0.0, 1.0,
                                    0.5 * (spacing[row, col] + spacing[row + 1, col])))
            matrix_shape = (board_size - 1, board_size)
        if not records:
            return np.zeros(matrix_shape, dtype=np.float32)
        rc_all = []
        tangent_plus = []
        tangent_minus = []
        offsets = []
        for col, row, dc, dr, pitch in records:
            for fraction in t:
                rc = np.asarray([col + dc * fraction, row + dr * fraction], dtype=np.float64)
                rc_all.append(rc)
                tangent_plus.append(rc + np.asarray([dc, dr]) * 0.04)
                tangent_minus.append(rc - np.asarray([dc, dr]) * 0.04)
                offsets.append(float(np.clip(0.10 * pitch, 0.9, 2.5)))
        center_xy = _distorted_project(params, np.asarray(rc_all))
        plus_xy = _distorted_project(params, np.asarray(tangent_plus))
        minus_xy = _distorted_project(params, np.asarray(tangent_minus))
        tangent = plus_xy - minus_xy
        tangent_norm = np.linalg.norm(tangent, axis=1)
        tangent_norm = np.maximum(tangent_norm, 1e-6)
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0])) / tangent_norm[:, None]
        offset_arr = np.asarray(offsets, dtype=np.float32)[:, None]
        center_luma = _sample_gray(gray, center_xy).reshape(-1, 3)
        plus_luma = _sample_gray(gray, center_xy + normal * offset_arr).reshape(-1, 3)
        minus_luma = _sample_gray(gray, center_xy - normal * offset_arr).reshape(-1, 3)
        contrast = 0.5 * (plus_luma + minus_luma) - center_luma
        mean_contrast = np.mean(contrast, axis=1)
        # Positive contrast means the predicted centerline is darker than both
        # flanks. The scale is deliberately broad to tolerate weak grid printing.
        support = np.clip((mean_contrast - 1.5) / 24.0, 0.0, 1.0)
        return support.reshape(matrix_shape).astype(np.float32)

    horizontal_support = interval_matrix(True)
    vertical_support = interval_matrix(False)
    # One score per interval between columns and between rows, averaged across
    # the perpendicular direction. A false margin interval should be consistently
    # weak across many rows/columns, unlike a locally occluded piece of real grid.
    interval_scores = np.concatenate((horizontal_support.mean(axis=0),
                                      vertical_support.mean(axis=1)))
    mean_interval = float(np.mean(interval_scores)) if len(interval_scores) else 0.0
    weakest_interval = float(np.min(interval_scores)) if len(interval_scores) else 0.0
    lower_quartile = float(np.percentile(interval_scores, 25)) if len(interval_scores) else 0.0
    score = float(np.clip(0.55 * mean_interval + 0.30 * weakest_interval
                          + 0.15 * lower_quartile, 0.0, 1.0))
    return {"available": True, "score": score,
            "mean_interval_support": mean_interval,
            "weakest_interval_support": weakest_interval,
            "lower_quartile_interval_support": lower_quartile,
            "horizontal_interval_support": horizontal_support.mean(axis=0).astype(float).tolist(),
            "vertical_interval_support": vertical_support.mean(axis=1).astype(float).tolist(),
            "interpretation": "contrast evidence is supporting evidence only; stones, shadows, glare, and weak printing can reduce it"}


def _roi_lattice_diagnostics(predicted: np.ndarray, board_size: int,
                             roi_polygon_canvas: np.ndarray | None) -> dict:
    """Measure candidate-grid containment relative to its local distorted cell pitch."""
    if roi_polygon_canvas is None:
        return {"available": False, "penalty": 0.0, "hard_violation": False,
                "hard_violation_enforced": False}
    signed = _polygon_signed_distances(predicted, roi_polygon_canvas)
    spacing = _local_grid_spacing(predicted, board_size)
    outside_units = np.maximum(0.0, -signed / np.maximum(spacing, 1.0))
    corner_indices = np.asarray([0, board_size - 1,
                                 board_size * (board_size - 1), board_size * board_size - 1], dtype=int)
    corner_outside = outside_units[corner_indices]
    max_corner = float(np.max(corner_outside)) if len(corner_outside) else 0.0
    max_outside = float(np.max(outside_units)) if len(outside_units) else 0.0
    far_fraction = float(np.mean(outside_units > 1.15)) if len(outside_units) else 0.0
    # Report substantial leakage for diagnostics, but do not use it as a whole-
    # lattice veto. Matching is already restricted point-by-point below.
    hard_violation = bool(max_corner > 1.15 or far_fraction > 0.20)
    mean_outside = float(np.mean(np.clip(outside_units, 0.0, 1.0))) if len(outside_units) else 0.0
    outside_fraction = float(np.mean(signed < 0.0)) if len(signed) else 0.0
    penalty = 0.34 * mean_outside + 0.12 * outside_fraction + 0.08 * min(max_corner, 1.0)
    return {"available": True, "penalty": float(penalty),
            "hard_violation": hard_violation,
            "hard_violation_enforced": False,
            "max_corner_leakage_cells": max_corner,
            "max_grid_point_leakage_cells": max_outside,
            "outside_grid_point_fraction": outside_fraction,
            "points_beyond_1_15_cells_fraction": far_fraction,
            "mean_outside_distance_cells_capped_at_1": mean_outside,
            "max_allowed_corner_leakage_cells": 1.15}


def _connected_peak_components(points: np.ndarray, confidence: np.ndarray,
                              cutoff: float, radius: float) -> list[np.ndarray]:
    """Small dependency-free DBSCAN-like connected components for peak clouds."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    confidence = np.asarray(confidence, dtype=np.float32).reshape(-1)
    source_ids = np.flatnonzero(confidence >= float(cutoff))
    if len(source_ids) == 0:
        return []
    subset = points[source_ids]
    tree = cKDTree(subset.astype(np.float64))
    neighbors = tree.query_ball_point(subset, r=float(radius), workers=1)
    visited = np.zeros(len(subset), dtype=bool)
    components = []
    for seed in range(len(subset)):
        if visited[seed]:
            continue
        queue = [seed]
        visited[seed] = True
        component = []
        while queue:
            current = queue.pop()
            component.append(current)
            for other in neighbors[current]:
                if not visited[other]:
                    visited[other] = True
                    queue.append(int(other))
        components.append(source_ids[np.asarray(component, dtype=np.int32)])
    return components


def _grid_corner_hypotheses(peak_xy: np.ndarray, peak_conf: np.ndarray, board_size: int,
                            max_hull_vertices: int = 20):
    """Build global-board quadrilaterals from spatially coherent heatmap clusters.

    A raw convex hull over *all* heatmap peaks is unsafe: a few strong background
    responses can become false corners and create a huge, incorrect lattice. We
    first cluster peaks spatially, then build hulls at several confidence cutoffs.
    Each candidate is later scored against all expected grid locations.
    Coordinates are in the full 512-square model canvas.
    """
    peak_xy = np.asarray(peak_xy, dtype=np.float32).reshape(-1, 2)
    peak_conf = np.asarray(peak_conf, dtype=np.float32).reshape(-1)
    if len(peak_xy) < 4:
        return []
    max_conf = float(peak_conf.max())
    robust_mask = peak_conf >= max(0.12, max_conf * 0.18)
    robust_points = peak_xy[robust_mask]
    if len(robust_points) >= 5:
        near_dist, _ = cKDTree(robust_points.astype(np.float64)).query(robust_points, k=2, workers=1)
        nearest = near_dist[:, 1]
        nearest = nearest[np.isfinite(nearest) & (nearest > 1.0)]
        median_step = float(np.median(nearest)) if len(nearest) else 20.0
    else:
        median_step = 20.0
    cluster_radius = float(np.clip(median_step * 1.75, 10.0, 48.0))
    min_cluster = max(12, int(np.ceil(board_size * board_size * 0.08)))
    hull_sets = []
    seen_hulls = set()
    cluster_counts = []
    for frac, floor in ((0.35, 0.12), (0.25, 0.08), (0.17, 0.055), (0.10, 0.035)):
        cutoff = max(float(floor), max_conf * frac)
        components = _connected_peak_components(peak_xy, peak_conf, cutoff, cluster_radius)
        cluster_counts.append({"cutoff": cutoff, "component_sizes": sorted((len(c) for c in components), reverse=True)[:8]})
        for ids in components:
            if len(ids) < min_cluster:
                continue
            component = peak_xy[ids]
            hull = cv2.convexHull(component.reshape(-1, 1, 2)).reshape(-1, 2)
            if len(hull) < 4:
                continue
            if len(hull) > max_hull_vertices:
                perimeter = cv2.arcLength(hull.reshape(-1, 1, 2), True)
                simplified = cv2.approxPolyDP(hull.reshape(-1, 1, 2),
                                             max(1.0, 0.018 * perimeter), True).reshape(-1, 2)
                if 4 <= len(simplified) <= max_hull_vertices:
                    hull = simplified
            if len(hull) > max_hull_vertices:
                # Use perimeter-spaced vertices, not confidence-ranked vertices, so
                # all four sides remain represented.
                ids2 = np.linspace(0, len(hull) - 1, max_hull_vertices).round().astype(int)
                hull = hull[ids2]
            sig = tuple(sorted((int(round(float(x))), int(round(float(y)))) for x, y in hull))
            if sig not in seen_hulls:
                seen_hulls.add(sig)
                hull_sets.append(hull)

    # Also add global confidence-tier hulls. A DBSCAN-like cluster can split a
    # perfectly regular grid into several pieces because adjacent intersections
    # are farther apart than the radius used to connect duplicate heatmap peaks.
    # That happened in the supplied diagnostic: the component hulls contained
    # mid-edge peaks, but the four true board corners belonged to separate groups.
    # Global hulls let the lattice scorer consider the actual outer corners while
    # retaining component hulls as alternatives when background peaks are outliers.
    global_hull_diagnostics = []
    for frac, floor in ((0.35, 0.12), (0.25, 0.08), (0.17, 0.055), (0.10, 0.035)):
        cutoff = max(float(floor), max_conf * frac)
        subset = peak_xy[peak_conf >= cutoff]
        info = {"cutoff": cutoff, "global_peak_count": int(len(subset)), "global_hull_vertices": 0}
        if len(subset) >= min_cluster:
            hull = cv2.convexHull(subset.reshape(-1, 1, 2)).reshape(-1, 2)
            if len(hull) > max_hull_vertices:
                perimeter = cv2.arcLength(hull.reshape(-1, 1, 2), True)
                simplified = cv2.approxPolyDP(hull.reshape(-1, 1, 2),
                                             max(1.0, 0.012 * perimeter), True).reshape(-1, 2)
                if 4 <= len(simplified) <= max_hull_vertices:
                    hull = simplified
            if len(hull) > max_hull_vertices:
                ids2 = np.linspace(0, len(hull) - 1, max_hull_vertices).round().astype(int)
                hull = hull[ids2]
            info["global_hull_vertices"] = int(len(hull))
            if len(hull) >= 4:
                sig = tuple(sorted((int(round(float(x))), int(round(float(y)))) for x, y in hull))
                if sig not in seen_hulls:
                    seen_hulls.add(sig)
                    hull_sets.append(hull)
        global_hull_diagnostics.append(info)

    canonical = np.asarray([[0, 0], [board_size - 1, 0],
                            [board_size - 1, board_size - 1], [0, board_size - 1]], dtype=np.float32)
    grid_rc = _grid_coordinates(board_size)
    hypotheses = []
    seen_quads = set()
    for hull in hull_sets:
        if len(hull) < 4:
            continue
        for inds in combinations(range(len(hull)), 4):
            quad = np.asarray(hull[list(inds)], dtype=np.float32)
            center = quad.mean(axis=0)
            angles = np.arctan2(quad[:, 1] - center[1], quad[:, 0] - center[0])
            quad = quad[np.argsort(angles)]
            area = abs(float(cv2.contourArea(quad.reshape(-1, 1, 2))))
            if area < 0.008 * 512.0 * 512.0 or area > 0.88 * 512.0 * 512.0:
                continue
            sig = tuple(sorted((int(round(float(x))), int(round(float(y)))) for x, y in quad))
            if sig in seen_quads:
                continue
            seen_quads.add(sig)
            try:
                h = cv2.getPerspectiveTransform(canonical, quad)
                hparams = _homography_params_from_matrix(h)
                projected = _project_homography(hparams[:8], grid_rc)
            except (ValueError, cv2.error, np.linalg.LinAlgError):
                continue
            if not np.isfinite(projected).all():
                continue
            inside = ((projected[:, 0] >= 0) & (projected[:, 0] <= 512)
                      & (projected[:, 1] >= 0) & (projected[:, 1] <= 512))
            if float(inside.mean()) < 0.94:
                continue
            step = _projected_min_grid_step(projected, board_size)
            if not (2.5 <= step <= 160.0):
                continue
            hypotheses.append((hparams, quad))
    return hypotheses, {"cluster_radius_canvas_px": cluster_radius,
                        "hull_candidate_sets": len(hull_sets),
                        "peak_cluster_trials": cluster_counts,
                        "global_hull_trials": global_hull_diagnostics,
                        "min_cluster_peaks": min_cluster}


def _score_lattice(params: np.ndarray, grid_rc: np.ndarray, board_size: int,
                   tree: cKDTree, peak_conf: np.ndarray, coordinate_scale: float = 1.0,
                   roi_polygon_canvas: np.ndarray | None = None,
                   scoring_rgb: np.ndarray | None = None,
                   score_lines: bool = True):
    """Score a full-board hypothesis with *one-to-one* peak support.

    A previous version queried the nearest peak independently for every grid
    intersection. On a tiny/bunched 19x19 hypothesis, one peak could therefore
    count as support for several neighboring intersections, inflating coverage.
    Here we build only local peak/intersection edges, then greedily accept the
    lowest-cost edges subject to each peak and each grid cell being used once.
    """
    predicted = _distorted_project(params, grid_rc)
    if not np.isfinite(predicted).all():
        return -1e9, {"support_fraction": 0.0, "matched_points": 0,
                      "mean_nearest_distance_px": None}
    inside = ((predicted[:, 0] >= 0) & (predicted[:, 0] <= 512)
              & (predicted[:, 1] >= 0) & (predicted[:, 1] <= 512))
    if float(inside.mean()) < 0.94:
        return -1e9, {"support_fraction": float(inside.mean()), "matched_points": 0,
                      "mean_nearest_distance_px": None}

    min_step = _projected_min_grid_step(predicted, board_size)
    if not (2.5 <= min_step <= 160):
        return -1e9, {"support_fraction": 0.0, "matched_points": 0,
                      "mean_nearest_distance_px": None, "minimum_projected_step_px": min_step}
    coordinate_scale = max(1.0, float(coordinate_scale))
    # The crop is magnified for the network, then points are mapped back into
    # full-frame canvas coordinates. Matching tolerance must follow that inverse
    # coordinate transform rather than retaining a 3px floor on tiny boards.
    radius = float(np.clip(min_step * 0.40, max(0.75, 1.5 / coordinate_scale), 12.0))
    peak_xy = np.asarray(tree.data, dtype=np.float64).reshape(-1, 2)
    peak_conf = np.asarray(peak_conf, dtype=np.float64).reshape(-1)
    roi_diag = _roi_lattice_diagnostics(predicted, board_size, roi_polygon_canvas)
    # Keep the diagnostic contract explicit even when downstream tests or
    # custom instrumentation replace the geometry diagnostic helper.
    roi_diag.setdefault("hard_violation_enforced", False)
    # The click polygon is an approximate sharp-region envelope, not a hard
    # board boundary. Do not veto an otherwise plausible lattice because curved
    # edge intersections or one corner project beyond it. The point-to-peak loop
    # below already excludes matches farther than 1.15 local cells outside the
    # ROI, and the continuous ROI penalty still affects ranking. This preserves
    # support from the interior of very oblique / mildly distorted boards.
    local_spacing = _local_grid_spacing(predicted, board_size)
    roi_peak_distances = _polygon_signed_distances(peak_xy, roi_polygon_canvas) if roi_polygon_canvas is not None else None
    roi_pred_distances = _polygon_signed_distances(predicted, roi_polygon_canvas) if roi_polygon_canvas is not None else None
    neighborhoods = tree.query_ball_point(predicted, r=radius, workers=1)

    # Sparse edge list, sorted from best geometric/confidence match to worst.
    # Outside-ROI peaks remain eligible only within the bounded soft band; the
    # farther outside they lie, the less useful they are as evidence.
    edges = []
    for grid_idx, peak_ids in enumerate(neighborhoods):
        pred_leak = (max(0.0, -float(roi_pred_distances[grid_idx]))
                     / max(float(local_spacing[grid_idx]), 1.0)) if roi_pred_distances is not None else 0.0
        if pred_leak > 1.15:
            continue
        for peak_idx in peak_ids:
            peak_leak = (max(0.0, -float(roi_peak_distances[peak_idx]))
                         / max(float(local_spacing[grid_idx]), 1.0)) if roi_peak_distances is not None else 0.0
            if peak_leak > 1.15:
                continue
            d = float(np.linalg.norm(predicted[grid_idx] - peak_xy[peak_idx]))
            cost = (d / max(radius, 1e-8)
                    + 0.08 * (1.0 - float(peak_conf[peak_idx]))
                    + 0.18 * peak_leak + 0.12 * pred_leak)
            edges.append((cost, grid_idx, int(peak_idx), d, peak_leak, pred_leak))
    edges.sort(key=lambda item: item[0])
    used_grid, used_peaks, matches = set(), set(), []
    match_leakage = {}
    for _cost, grid_idx, peak_idx, distance, peak_leak, pred_leak in edges:
        if grid_idx in used_grid or peak_idx in used_peaks:
            continue
        used_grid.add(grid_idx)
        used_peaks.add(peak_idx)
        matches.append((grid_idx, peak_idx, distance))
        match_leakage[grid_idx] = (float(peak_leak), float(pred_leak))

    expected = max(1, len(predicted))
    matched_n = len(matches)
    coverage = float(matched_n / expected)
    # Missing intersections contribute zero affinity, rather than borrowing the
    # confidence of an already-used neighboring peak.
    affinity_sum = 0.0
    dist_penalty_sum = 3.0 * (expected - matched_n)
    matched_distances = []
    occupied_zones = set()
    corner_zones = {(0, 0), (0, 2), (2, 0), (2, 2)}
    occupied_corner_zones = set()
    matched_outside_peak_units = []
    matched_outside_grid_units = []
    for grid_idx, peak_idx, distance in matches:
        conf = float(peak_conf[peak_idx])
        peak_leak, pred_leak = match_leakage.get(grid_idx, (0.0, 0.0))
        outside_weight = max(0.20, 1.0 - 0.42 * max(peak_leak, pred_leak))
        affinity_sum += conf * outside_weight * np.exp(-0.5 * (distance / max(radius * 0.72, 1e-5)) ** 2)
        dist_penalty_sum += min(distance / max(radius, 1e-8), 3.0) + 0.20 * max(peak_leak, pred_leak)
        matched_distances.append(distance)
        matched_outside_peak_units.append(peak_leak)
        matched_outside_grid_units.append(pred_leak)
        col, row = grid_rc[grid_idx]
        zone = (min(2, int(row * 3 // board_size)), min(2, int(col * 3 // board_size)))
        occupied_zones.add(zone)
        if zone in corner_zones:
            occupied_corner_zones.add(zone)

    mean_affinity = float(affinity_sum / expected)
    mean_dist_clipped = float(dist_penalty_sum / expected)
    zone_fraction = len(occupied_zones) / 9.0
    corner_zone_fraction = len(occupied_corner_zones) / 4.0
    score = (2.0 * coverage + mean_affinity - 0.08 * mean_dist_clipped
             + 0.20 * zone_fraction + 0.08 * corner_zone_fraction)
    if roi_diag.get("available"):
        score -= float(roi_diag.get("penalty", 0.0))

    line_diag = _grid_line_evidence(params, board_size, scoring_rgb) if score_lines else {"available": False, "score": None}
    # Line evidence is deliberately secondary to heatmap support. Its weakest
    # interval component helps catch a false outer column: a wooden edge can
    # imitate vertical intersections, but horizontal grid lines do not continue
    # through the wood margin between that edge and the true first column.
    line_score = line_diag.get("score")
    if line_score is not None:
        score += 0.45 * float(line_score)

    # Extremely close projected neighbors are below the detector's useful spatial
    # resolution (the heatmap itself is 256x256 and NMS radius is 2 heatmap px).
    # Penalize these fits so an upscaled ROI hypothesis is preferred when available.
    effective_model_step = min_step * coordinate_scale
    low_spacing_penalty = 0.25 * max(0.0, 4.5 - effective_model_step)
    score -= min(0.5, low_spacing_penalty)

    # Report distortion parameters sitting at optimizer limits as a warning signal
    # for over-flexible/poorly identified camera fits, with a modest model penalty.
    distortion_ranges = ((-0.48, 0.25), (-0.12, 0.22), (-0.04, 0.04), (-0.04, 0.04))
    distortion_names = ("k1", "k2", "p1", "p2")
    bound_hits = []
    for name, value, (lo, hi) in zip(distortion_names, params[8:12], distortion_ranges):
        if min(abs(float(value) - lo), abs(float(value) - hi)) <= 0.015 * (hi - lo):
            bound_hits.append(name)
    score -= 0.10 * len(bound_hits)

    nearest_distances, _nearest = tree.query(predicted, k=1, workers=1)
    return score, {
        "support_fraction": coverage,
        "mean_affinity": mean_affinity,
        "mean_nearest_distance_px": float(np.mean(nearest_distances)),
        "median_nearest_distance_px": float(np.median(nearest_distances)),
        "mean_matched_distance_px": float(np.mean(matched_distances)) if matched_distances else None,
        "median_matched_distance_px": float(np.median(matched_distances)) if matched_distances else None,
        "matched_points": int(matched_n),
        "match_radius_px": radius,
        "minimum_projected_step_px": min_step,
        "effective_model_step_px": effective_model_step,
        "effective_heatmap_step_px": effective_model_step / 2.0,
        "coordinate_scale": coordinate_scale,
        "spatial_zone_count": len(occupied_zones),
        "spatial_zone_fraction": float(zone_fraction),
        "occupied_corner_zone_count": len(occupied_corner_zones),
        "distortion_bound_hits": bound_hits,
        "low_spacing_penalty": float(min(0.5, low_spacing_penalty)),
        "roi_containment": roi_diag,
        "mean_matched_peak_leakage_cells": float(np.mean(matched_outside_peak_units)) if matched_outside_peak_units else 0.0,
        "mean_matched_grid_leakage_cells": float(np.mean(matched_outside_grid_units)) if matched_outside_grid_units else 0.0,
        "grid_line_evidence": line_diag,
    }


def _refine_lattice_hypothesis(initial_params: np.ndarray, initial_score: float,
                               grid_rc: np.ndarray, board_size: int,
                               peak_xy_canvas: np.ndarray, peak_conf: np.ndarray,
                               tree: cKDTree, max_refinements: int = 3,
                               coordinate_scale: float = 1.0,
                               roi_polygon_canvas: np.ndarray | None = None,
                               scoring_rgb: np.ndarray | None = None):
    """Refine one complete-grid hypothesis and score it against all heatmap peaks."""
    params = np.asarray(initial_params, dtype=np.float64).copy()
    last_fit_info = None
    matched = []
    for iteration in range(max(1, int(max_refinements))):
        projected = _distorted_project(params, grid_rc)
        matched, _radius = _greedy_lattice_matches(
            projected, peak_xy_canvas, peak_conf, board_size,
            radius_factor=0.52 if iteration == 0 else 0.40,
            radius_min=max(0.75, 1.5 / max(1.0, coordinate_scale)),
            radius_max=16.0 if iteration == 0 else 12.0,
            coordinate_scale=coordinate_scale,
            roi_polygon_canvas=roi_polygon_canvas)
        rows = {point["row"] for point in matched}
        cols = {point["col"] for point in matched}
        min_fit = max(12, int(np.ceil(board_size * board_size * 0.16)))
        if len(matched) < min_fit or len(rows) < 4 or len(cols) < 4:
            return None
        try:
            fitted_h, fit_info = fit_distortion_aware_grid(matched)
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            return None
        params = _homography_params_from_matrix(fitted_h)
        params[8:12] = [fit_info[key] for key in ("k1", "k2", "p1", "p2")]
        last_fit_info = fit_info

    if last_fit_info is None:
        return None
    projected = _distorted_project(params, grid_rc)
    matched, _radius = _greedy_lattice_matches(projected, peak_xy_canvas, peak_conf,
                                                board_size, radius_factor=0.40,
                                                radius_min=max(0.75, 1.5 / max(1.0, coordinate_scale)),
                                                radius_max=12.0,
                                                coordinate_scale=coordinate_scale,
                                                roi_polygon_canvas=roi_polygon_canvas)
    rows = {point["row"] for point in matched}
    cols = {point["col"] for point in matched}
    score, support_diag = _score_lattice(params, grid_rc, board_size, tree, peak_conf,
                                         coordinate_scale=coordinate_scale,
                                         roi_polygon_canvas=roi_polygon_canvas,
                                         scoring_rgb=scoring_rgb)
    fit_rmse = float(last_fit_info.get("reprojection_rmse_px", 1e6))
    score -= 0.035 * min(fit_rmse, 30.0)
    score += 0.14 * min(len(rows), len(cols)) / float(board_size)
    if len(matched) < max(12, int(np.ceil(board_size * board_size * 0.16))):
        score -= 0.8
    compact_fit_keys = (
        "points_used", "points_inlier", "points_outlier", "inlier_fraction",
        "inlier_threshold_px", "inlier_reprojection_rmse_px",
        "all_points_reprojection_rmse_px", "median_reprojection_error_px",
        "inlier_median_reprojection_error_px", "p90_reprojection_error_px",
        "ransac_inlier_points", "ransac_inlier_fraction", "optimizer_success",
    )
    compact_fit = {key: last_fit_info[key] for key in compact_fit_keys if key in last_fit_info}
    info = {"score": float(score), "initial_score": float(initial_score),
            "matched_points": len(matched), "row_span": len(rows), "column_span": len(cols),
            "fit_rmse_px": fit_rmse, "fit_diagnostics": compact_fit, **support_diag,
            "distortion": {k: float(params[i]) for i, k in enumerate(("k1", "k2", "p1", "p2"), start=8)}}
    corners_rc = grid_rc[[0, board_size - 1, board_size * board_size - 1,
                          board_size * (board_size - 1)]]
    info["fitted_grid_corners_canvas_xy"] = _distorted_project(params, corners_rc).round(2).tolist()
    info["parameters"] = params.copy()
    matched_xy = np.asarray([[float(point["x"]), float(point["y"])] for point in matched], dtype=np.float64).reshape(-1, 2)
    matched_rc = np.asarray([[float(point["col"]), float(point["row"])] for point in matched], dtype=np.float64).reshape(-1, 2)
    if len(matched):
        fit_pred = _distorted_project(params, matched_rc)
        fit_errors = np.linalg.norm(fit_pred - matched_xy, axis=1)
    else:
        fit_errors = np.empty((0,), dtype=np.float64)
    fit_threshold = float(last_fit_info.get("inlier_threshold_px", 3.5))
    fit_inlier_mask = np.isfinite(fit_errors) & (fit_errors <= fit_threshold)
    info["matched_peak_xy"] = matched_xy.tolist()
    info["inlier_matched_peak_xy"] = matched_xy[fit_inlier_mask].tolist()
    info["fit_outlier_peak_xy"] = matched_xy[~fit_inlier_mask].tolist()
    info["matched_grid_rc"] = [[int(point["row"]), int(point["col"])] for point in matched]
    return score, matched, params, info

def _greedy_lattice_matches(predicted: np.ndarray, peak_xy: np.ndarray, peak_conf: np.ndarray,
                            board_size: int, radius_factor: float = 0.45,
                            radius_min: float = 3.0, radius_max: float = 13.0,
                            coordinate_scale: float = 1.0,
                            roi_polygon_canvas: np.ndarray | None = None):
    """One-to-one greedy association from lattice predictions to image peaks."""
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1, 2)
    peak_xy = np.asarray(peak_xy, dtype=np.float64).reshape(-1, 2)
    peak_conf = np.asarray(peak_conf, dtype=np.float64).reshape(-1)
    if len(predicted) == 0 or len(peak_xy) == 0:
        return [], 0.0
    min_step = _projected_min_grid_step(predicted, board_size)
    radius = float(np.clip(min_step * radius_factor,
                           max(float(radius_min), 0.75 / max(1.0, float(coordinate_scale))), radius_max))
    distances = np.linalg.norm(predicted[:, None, :] - peak_xy[None, :, :], axis=2)
    rrcc = [(r, c) for r in range(board_size) for c in range(board_size)]
    pairs = np.argwhere(distances <= radius)
    if not len(pairs):
        return [], radius
    if roi_polygon_canvas is not None:
        local_spacing = _local_grid_spacing(predicted, board_size)
        pred_signed = _polygon_signed_distances(predicted, roi_polygon_canvas)
        peak_signed = _polygon_signed_distances(peak_xy, roi_polygon_canvas)
        keep = []
        for gi, pj in pairs:
            pitch = max(float(local_spacing[int(gi)]), 1.0)
            pred_leak = max(0.0, -float(pred_signed[int(gi)])) / pitch
            peak_leak = max(0.0, -float(peak_signed[int(pj)])) / pitch
            keep.append(pred_leak <= 1.15 and peak_leak <= 1.15)
        pairs = pairs[np.asarray(keep, dtype=bool)]
        if not len(pairs):
            return [], radius
        leakage = np.asarray([
            max(0.0, -float(peak_signed[int(pj)]), -float(pred_signed[int(gi)]))
            / max(float(local_spacing[int(gi)]), 1.0)
            for gi, pj in pairs
        ], dtype=np.float64)
    else:
        leakage = np.zeros(len(pairs), dtype=np.float64)
    costs = (distances[pairs[:, 0], pairs[:, 1]] / max(radius, 1e-6)
             + 0.08 * (1.0 - peak_conf[pairs[:, 1]]) + 0.18 * leakage)
    order = np.argsort(costs)
    used_grid, used_peak, matches = set(), set(), []
    for pi in order:
        gi, pj = int(pairs[pi, 0]), int(pairs[pi, 1])
        if gi in used_grid or pj in used_peak:
            continue
        used_grid.add(gi); used_peak.add(pj)
        row, col = rrcc[gi]
        dist = float(distances[gi, pj])
        matches.append({"row": row, "col": col,
                        "x": float(peak_xy[pj, 0]), "y": float(peak_xy[pj, 1]),
                        "confidence": float(max(0.02, peak_conf[pj] * np.exp(-0.5 * (dist / max(radius, 1e-6)) ** 2))),
                        "heatmap_confidence": float(peak_conf[pj]),
                        "assignment_distance_px": dist})
    return matches, radius


def decode_heatmap_global_lattice(probability: np.ndarray, board_size: int,
                                  peak_xy_canvas: np.ndarray | None = None,
                                  peak_confidence: np.ndarray | None = None,
                                  max_refinements: int = 3,
                                  coordinate_scale: float = 1.0,
                                  roi_polygon_canvas: np.ndarray | None = None,
                                  scoring_rgb: np.ndarray | None = None,
                                  peak_meta: dict | None = None,
                                  peak_threshold: float = 0.035,
                                  peak_budget: int | None = None):
    """Infer a full grid using one-to-one matching and competing lattice hypotheses.

    The first pass proposes quads from all heatmap peaks and scores each grid
    using unique peak/intersection correspondences. After fitting the best initial
    candidates, a second proposal pass builds quads from *unassigned residual peaks*.
    Those candidates are still scored against the complete peak set, preventing a
    background-only lattice from winning merely because it fits its own subset.
    This is a model-comparison diagnostic, not a blind fit to residuals alone.
    """
    if board_size not in SIZE_OPTIONS:
        raise ValueError(f"Unsupported board size {board_size}; expected one of {SIZE_OPTIONS}")
    # Normal production calls let the decoder extract its own candidates. When
    # the caller already extracted a threshold/budget-specific candidate list,
    # accept that list and its diagnostics directly. This is important for
    # controlled threshold/candidate-budget experiments and avoids a redundant
    # second peak-extraction pass with silently different defaults.
    if peak_xy_canvas is None or peak_confidence is None or peak_meta is None:
        extracted_xy_hm, extracted_conf, extracted_meta = _extract_heatmap_peaks(
            probability, threshold=float(peak_threshold),
            max_peaks=int(peak_budget or grid_peak_budget(board_size)))
        if peak_xy_canvas is None:
            peak_xy_canvas = extracted_xy_hm * 2.0
        else:
            peak_xy_canvas = np.asarray(peak_xy_canvas, dtype=np.float32).reshape(-1, 2)
        if peak_confidence is None:
            peak_conf = extracted_conf
        else:
            peak_conf = np.asarray(peak_confidence, dtype=np.float32).reshape(-1)
        if peak_meta is None:
            peak_meta = extracted_meta
    else:
        peak_xy_canvas = np.asarray(peak_xy_canvas, dtype=np.float32).reshape(-1, 2)
        peak_conf = np.asarray(peak_confidence, dtype=np.float32).reshape(-1)
        if peak_meta is None:
            peak_meta = {
                "heatmap_max_probability": float(np.max(probability)) if np.size(probability) else 0.0,
                "raw_local_maxima": None,
                "nms_peaks": int(len(peak_xy_canvas)),
                "peak_threshold": float(peak_threshold),
                "note": "candidate metadata supplied externally",
            }
    if len(peak_xy_canvas) != len(peak_conf):
        raise ValueError("Peak coordinates and confidence arrays must have equal length")
    diagnostics = {**peak_meta, "board_size": int(board_size),
                   "decoder": "heatmap_global_lattice_hypotheses_unique_support_residual_seeded",
                   "candidate_quad_count": 0, "refined_hypothesis_count": 0,
                   "residual_seed_candidate_count": 0, "residual_peaks_after_provisional_fit": 0,
                   "selected_score": None, "grid_support_fraction": 0.0,
                   "matched_intersections": 0, "row_span": 0, "column_span": 0,
                   "top_hypotheses": [], "top_refined_hypotheses": []}
    if len(peak_xy_canvas) < 12:
        diagnostics["failure"] = "too_few_heatmap_peaks"
        return [], diagnostics

    hull_hypotheses, hull_diagnostics = _grid_corner_hypotheses(peak_xy_canvas, peak_conf, board_size)
    diagnostics["hull_diagnostics"] = hull_diagnostics
    diagnostics["candidate_quad_count"] = len(hull_hypotheses)
    if not hull_hypotheses:
        diagnostics["failure"] = "no_valid_convex_quadrilateral_from_heatmap_peaks"
        return [], diagnostics

    grid_rc = _grid_coordinates(board_size)
    tree = cKDTree(peak_xy_canvas.astype(np.float64))
    quick_scored = []
    seen_signatures = set()

    def add_hypotheses(hypotheses, source):
        added = 0
        for hparams_canvas, quad in hypotheses:
            try:
                score, diag = _score_lattice(hparams_canvas, grid_rc, board_size, tree, peak_conf,
                                             coordinate_scale=coordinate_scale,
                                             roi_polygon_canvas=roi_polygon_canvas,
                                             scoring_rgb=None, score_lines=False)
            except (ValueError, cv2.error, np.linalg.LinAlgError):
                continue
            if score <= -1e8:
                continue
            sig = tuple(sorted((int(round(float(x))), int(round(float(y)))) for x, y in quad))
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)
            quick_scored.append((score, hparams_canvas, diag, quad, source))
            added += 1
        return added

    add_hypotheses(hull_hypotheses, "all_peaks")
    quick_scored.sort(key=lambda item: item[0], reverse=True)
    diagnostics["top_hypotheses"] = [
        {"initial_score": float(score), "support_fraction": float(diag.get("support_fraction", 0.0)),
         "matched_points": int(diag.get("matched_points", 0)),
         "mean_nearest_distance_px": diag.get("mean_nearest_distance_px"),
         "spatial_zone_fraction": diag.get("spatial_zone_fraction", 0.0),
         "occupied_corner_zone_count": diag.get("occupied_corner_zone_count", 0),
         "minimum_projected_step_px": diag.get("minimum_projected_step_px"),
         "seed_source": source,
         "quad_canvas_xy": np.asarray(quad).round(2).tolist()}
        for score, _initial, diag, quad, source in quick_scored[:8]
    ]
    if not quick_scored:
        diagnostics["failure"] = "all_quadrilateral_hypotheses_failed_geometry_checks"
        return [], diagnostics

    # First refine a handful from the full peak set to identify provisional inliers.
    refined_candidates = []
    def refine_entries(entries, limit):
        added = 0
        for initial_score, initial_params, _initial_diag, _quad, source in entries[:limit]:
            result = _refine_lattice_hypothesis(initial_params, initial_score, grid_rc,
                                                 board_size, peak_xy_canvas, peak_conf,
                                                 tree, max_refinements=max_refinements,
                                                 coordinate_scale=coordinate_scale,
                                                 roi_polygon_canvas=roi_polygon_canvas,
                                                 scoring_rgb=scoring_rgb)
            if result is None:
                continue
            score, matched, params, info = result
            info["seed_source"] = source
            refined_candidates.append((score, matched, params, info))
            added += 1
        return added

    first_refined_count = refine_entries(quick_scored, 8)
    if not refined_candidates:
        diagnostics["refined_hypothesis_count"] = first_refined_count
        diagnostics["failure"] = "no_hypothesis_had_enough_consistent_grid_matches"
        return [], diagnostics
    refined_candidates.sort(key=lambda item: item[0], reverse=True)
    provisional = refined_candidates[0]

    # Use peaks not assigned by the provisional best as extra *seeds* for new
    # candidate quads. Importantly, every residual-seeded candidate is rescored
    # against all original peaks, so it must explain the full evidence better.
    provisional_all_xy = np.asarray(provisional[3].get("matched_peak_xy", []), dtype=np.float64).reshape(-1, 2)
    provisional_inlier_xy = np.asarray(provisional[3].get("inlier_matched_peak_xy", []), dtype=np.float64).reshape(-1, 2)
    if len(provisional_all_xy):
        _dist_all, all_matched_ids = tree.query(provisional_all_xy, k=1, workers=1)
        all_matched_ids = set(np.asarray(all_matched_ids, dtype=int).tolist())
    else:
        all_matched_ids = set()
    if len(provisional_inlier_xy):
        _dist, inlier_ids = tree.query(provisional_inlier_xy, k=1, workers=1)
        used_inlier_ids = set(np.asarray(inlier_ids, dtype=int).tolist())
    else:
        used_inlier_ids = set()
    residual_ids = np.asarray([i for i in range(len(peak_xy_canvas)) if i not in used_inlier_ids], dtype=int)
    diagnostics["residual_peaks_after_provisional_fit"] = int(len(residual_ids))
    diagnostics["residual_peak_sources"] = {
        "assigned_but_fit_rejected": int(len(all_matched_ids - used_inlier_ids)),
        "not_assigned_to_provisional_grid": int(len(set(range(len(peak_xy_canvas))) - all_matched_ids)),
        "total_seed_peaks": int(len(residual_ids)),
    }
    residual_added = 0
    minimum_residual_peaks = max(12, int(np.ceil(board_size * board_size * 0.08)))
    if len(residual_ids) >= minimum_residual_peaks:
        residual_hulls, residual_hull_diag = _grid_corner_hypotheses(
            peak_xy_canvas[residual_ids], peak_conf[residual_ids], board_size)
        diagnostics["residual_hull_diagnostics"] = residual_hull_diag
        residual_added = add_hypotheses(residual_hulls, "provisional_residual_peaks")
        # Re-evaluate after adding residual-seeded hypotheses; fit only the most
        # promising new candidates, and compare their final score with prior fits.
        residual_entries = [entry for entry in quick_scored if entry[4] == "provisional_residual_peaks"]
        residual_entries.sort(key=lambda item: item[0], reverse=True)
        # Keep a modest CPU budget, but let a residual-seeded alternative compete.
        refine_entries(residual_entries[:6], 4)
    diagnostics["residual_seed_candidate_count"] = int(residual_added)

    # Explicitly compare nearby integer phases of the best continuous geometries.
    # The source fit's projective transform supplies the local lattice spacing;
    # composing with integer translations evaluates whether a neighboring row/
    # column window explains the heatmap and the actual image line structure better.
    phase_search_diag = {"performed": False, "source_hypotheses": 0,
                         "coarse_candidates_generated": 0, "coarse_offsets_scored": 0,
                         "line_rescored_candidate_count": 0, "refined_offset_count": 0,
                         "offsets": [], "offset_range": [-2, 2],
                         "pitch_scale_factors_tested": []}
    if refined_candidates:
        refined_candidates.sort(key=lambda item: item[0], reverse=True)
        phase_sources = refined_candidates[:2]
        # Pure integer shifts handle an origin ambiguity when the pitch is right.
        # A false edge can also become a hull endpoint, stretching the provisional
        # pitch. The bounded contraction factors below test whether the apparent
        # grid spans one or two extra line intervals. Full image-line evidence is
        # evaluated only for the best quick-scored alternatives to cap CPU cost.
        phase_specs = phase_search_specs(board_size)
        pitch_scales = (1.0, (board_size - 1) / float(board_size),
                        (board_size - 1) / float(board_size + 1))
        quick_phases = []
        seen_phase_seeds = set()
        generated = 0
        for source_rank, source_item in enumerate(phase_sources):
            _source_score, _source_points, source_params, _source_info = source_item
            for delta_col, delta_row, scale_col, scale_row in phase_specs:
                generated += 1
                try:
                    shifted_params = _shift_lattice_params(
                        source_params, delta_col, delta_row, scale_col=scale_col, scale_row=scale_row)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                shifted_corners = _distorted_project(
                    shifted_params,
                    grid_rc[[0, board_size - 1, board_size * board_size - 1,
                             board_size * (board_size - 1)]])
                if not np.isfinite(shifted_corners).all():
                    continue
                signature = tuple(np.round(shifted_corners.reshape(-1), 1).tolist())
                if signature in seen_phase_seeds:
                    continue
                seen_phase_seeds.add(signature)
                quick_score, quick_info = _score_lattice(
                    shifted_params, grid_rc, board_size, tree, peak_conf,
                    coordinate_scale=coordinate_scale,
                    roi_polygon_canvas=roi_polygon_canvas,
                    scoring_rgb=None, score_lines=False)
                if quick_score <= -1e8:
                    continue
                quick_info.update({"phase_offset_columns": int(delta_col),
                                   "phase_offset_rows": int(delta_row),
                                   "phase_scale_columns": float(scale_col),
                                   "phase_scale_rows": float(scale_row),
                                   "phase_source_rank": int(source_rank)})
                quick_phases.append((float(quick_score), shifted_params, quick_info,
                                     int(delta_col), int(delta_row), float(scale_col),
                                     float(scale_row), int(source_rank)))
        quick_phases.sort(key=lambda item: item[0], reverse=True)
        # Keep a diverse enough list for grid-line evidence to compare same-coverage
        # phases, but avoid dozens of full-image sampling passes on a CPU laptop.
        shortlist = quick_phases[:16]
        coarse_phases = []
        for _quick_score, shifted_params, quick_info, delta_col, delta_row, scale_col, scale_row, source_rank in shortlist:
            line_score, line_info = _score_lattice(
                shifted_params, grid_rc, board_size, tree, peak_conf,
                coordinate_scale=coordinate_scale,
                roi_polygon_canvas=roi_polygon_canvas,
                scoring_rgb=scoring_rgb, score_lines=True)
            if line_score <= -1e8:
                continue
            line_info.update({"phase_offset_columns": int(delta_col),
                              "phase_offset_rows": int(delta_row),
                              "phase_scale_columns": float(scale_col),
                              "phase_scale_rows": float(scale_row),
                              "phase_source_rank": int(source_rank)})
            coarse_phases.append((float(line_score), shifted_params, line_info,
                                  int(delta_col), int(delta_row), float(scale_col),
                                  float(scale_row), int(source_rank)))
        coarse_phases.sort(key=lambda item: item[0], reverse=True)
        phase_search_diag.update({"performed": True,
                                  "source_hypotheses": len(phase_sources),
                                  "coarse_candidates_generated": int(generated),
                                  "coarse_offsets_scored": len(quick_phases),
                                  "line_rescored_candidate_count": len(coarse_phases),
                                  "pitch_scale_factors_tested": [float(value) for value in pitch_scales],
                                  "coarse_top_offsets": [
                                      {"columns": item[3], "rows": item[4],
                                       "pitch_scale_columns": item[5], "pitch_scale_rows": item[6],
                                       "source_rank": item[7], "score": item[0],
                                       "matched_points": int(item[2].get("matched_points", 0)),
                                       "line_evidence": item[2].get("grid_line_evidence", {}).get("score"),
                                       "roi_containment": item[2].get("roi_containment", {})}
                                      for item in coarse_phases[:8]]})
        phase_added = []
        for coarse_score, shifted_params, phase_info, delta_col, delta_row, scale_col, scale_row, source_rank in coarse_phases[:4]:
            result = _refine_lattice_hypothesis(
                shifted_params, coarse_score, grid_rc, board_size,
                peak_xy_canvas, peak_conf, tree,
                max_refinements=min(2, max_refinements),
                coordinate_scale=coordinate_scale,
                roi_polygon_canvas=roi_polygon_canvas,
                scoring_rgb=scoring_rgb)
            if result is None:
                continue
            phase_score, phase_points, phase_params, phase_refined_info = result
            phase_refined_info["seed_source"] = "integer_phase_search"
            phase_refined_info["phase_offset_columns"] = int(delta_col)
            phase_refined_info["phase_offset_rows"] = int(delta_row)
            phase_refined_info["phase_scale_columns"] = float(scale_col)
            phase_refined_info["phase_scale_rows"] = float(scale_row)
            phase_refined_info["phase_source_rank"] = int(source_rank)
            refined_candidates.append((phase_score, phase_points, phase_params, phase_refined_info))
            phase_added.append({"columns": int(delta_col), "rows": int(delta_row),
                                "pitch_scale_columns": float(scale_col),
                                "pitch_scale_rows": float(scale_row),
                                "source_rank": int(source_rank), "coarse_score": float(coarse_score),
                                "refined_score": float(phase_score),
                                "matched_points": int(len(phase_points)),
                                "line_evidence": phase_refined_info.get("grid_line_evidence", {}).get("score")})
        phase_search_diag["refined_offset_count"] = len(phase_added)
        phase_search_diag["offsets"] = phase_added
    diagnostics["integer_phase_search"] = phase_search_diag
    diagnostics["candidate_hypotheses_scored_total"] = int(len(quick_scored))
    refined_candidates.sort(key=lambda item: item[0], reverse=True)
    # Shared D4 quotient: equivalent rotations/reflections are one physical
    # lattice. A genuine translation remains a competing physical hypothesis.
    raw_refined_count = len(refined_candidates)
    refined_candidates, d4_duplicates = deduplicate_d4_hypotheses(refined_candidates)
    diagnostics["d4_equivalent_hypotheses_removed"] = len(d4_duplicates)
    diagnostics["d4_equivalent_hypothesis_details"] = d4_duplicates[:20]
    diagnostics["refined_hypothesis_count_before_d4_dedup"] = raw_refined_count
    diagnostics["refined_hypothesis_count"] = len(refined_candidates)

    def compact_candidate(item):
        score, _matched, _params, info = item
        keys = ("score", "initial_score", "matched_points", "row_span", "column_span",
                "support_fraction", "spatial_zone_count", "spatial_zone_fraction",
                "occupied_corner_zone_count", "mean_affinity", "mean_matched_distance_px",
                "median_matched_distance_px", "fit_rmse_px", "minimum_projected_step_px",
                "effective_model_step_px", "effective_heatmap_step_px", "coordinate_scale",
                "distortion_bound_hits", "low_spacing_penalty", "distortion", "seed_source",
                "phase_offset_columns", "phase_offset_rows", "phase_scale_columns", "phase_scale_rows", "phase_source_rank",
                "roi_containment", "mean_matched_peak_leakage_cells",
                "mean_matched_grid_leakage_cells", "grid_line_evidence",
                "fitted_grid_corners_canvas_xy")
        return {k: info[k] for k in keys if k in info}

    diagnostics["top_refined_hypotheses"] = [compact_candidate(item) for item in refined_candidates[:5]]
    score, points, params, info = refined_candidates[0]

    # If similarly scoring models imply materially different board corners, report
    # ambiguity rather than pretending the highest score is decisive.
    best_corners = np.asarray(info["fitted_grid_corners_canvas_xy"], dtype=np.float64)
    competing = []
    for other in refined_candidates[1:]:
        delta = float(score - other[0])
        other_corners = np.asarray(other[3]["fitted_grid_corners_canvas_xy"], dtype=np.float64)
        ordered_corner_delta = float(np.mean(np.linalg.norm(best_corners - other_corners, axis=1)))
        corner_delta = d4_corner_distance(best_corners, other_corners)
        ambiguity_distance = max(8.0, 0.30 * min(
            float(info.get("minimum_projected_step_px", 0.0) or 0.0),
            float(other[3].get("minimum_projected_step_px", 0.0) or 0.0)))
        if delta <= 0.08 and corner_delta >= ambiguity_distance:
            competing.append({"score_gap": delta, "mean_corner_displacement_px": corner_delta,
                              "ordered_corner_displacement_px": ordered_corner_delta,
                              "ambiguity_distance_threshold_px": ambiguity_distance,
                              "score": float(other[0]), "seed_source": other[3].get("seed_source"),
                              "phase_offset_columns": other[3].get("phase_offset_columns"),
                              "phase_offset_rows": other[3].get("phase_offset_rows"),
                              "support_fraction": other[3].get("support_fraction"),
                              "matched_points": other[3].get("matched_points"),
                              "grid_line_evidence": other[3].get("grid_line_evidence", {}).get("score")})
    diagnostics["hypothesis_ambiguity"] = {
        "competing_plausible_alternatives": competing,
        "is_ambiguous": bool(competing),
        "rule": "alternative within 0.08 score and D4-aligned mean fitted-corner displacement >= max(8px, 0.30 projected cell); D4-equivalent rotations/reflections are deduplicated first",
    }
    diagnostics.update({"selected_score": float(score), "grid_support_fraction": float(info.get("support_fraction", 0.0)),
                        "matched_intersections": len(points), "row_span": info["row_span"],
                        "column_span": info["column_span"], "selected_fit_rmse_px": info["fit_rmse_px"],
                        "selected_distortion": info["distortion"], "selected_lattice_score": compact_candidate((score, points, params, info))})
    min_step = float(info.get("minimum_projected_step_px", 0.0))
    effective_model_step = min_step * max(1.0, float(coordinate_scale))
    diagnostics["minimum_projected_step_px"] = min_step
    diagnostics["effective_model_step_px"] = effective_model_step
    diagnostics["effective_heatmap_step_px"] = effective_model_step / 2.0
    diagnostics["coordinate_scale"] = max(1.0, float(coordinate_scale))
    minimum_matches = max(12, int(np.ceil(board_size * board_size * 0.16)))
    minimum_support = 0.35
    if len(points) < minimum_matches or info["row_span"] < 4 or info["column_span"] < 4:
        diagnostics["failure"] = "insufficient_global_grid_support"
        return points, diagnostics
    if float(info.get("support_fraction", 0.0)) < minimum_support:
        diagnostics["failure"] = "insufficient_unique_grid_support"
        return points, diagnostics
    if effective_model_step < 4.0:
        diagnostics["failure"] = "projected_grid_spacing_below_reliable_heatmap_resolution"
        return points, diagnostics
    if competing:
        diagnostics["failure"] = "ambiguous_competing_grid_hypotheses"
        return points, diagnostics
    return points, diagnostics

def _decode_heatmap_candidates(prob, rmap, cmap, board_size: int, threshold: float):
    """Decode sparse keypoint heatmaps with adaptive confidence and lattice scoring.

    The previous decoder required every row/column regression value to be within
    0.48 of an integer and used one fixed heat threshold. That can discard almost
    every point when a model is slightly miscalibrated, yielding misleading
    failures such as only three detections. Here we progressively lower a bounded
    threshold, retain moderately off-center row/column predictions with a score
    penalty, and keep the best candidate for each lattice cell. The geometric fit
    then supplies an additional global consistency check.
    """
    prob = np.asarray(prob, dtype=np.float32)
    rmap = np.asarray(rmap, dtype=np.float32)
    cmap = np.asarray(cmap, dtype=np.float32)
    dilated = cv2.dilate(prob, np.ones((3, 3), np.uint8))
    local_max = prob >= dilated - 1e-7
    raw_thresholds = (threshold, threshold * 0.55, threshold * 0.28,
                      0.012, 0.006, 0.003, 0.0015, 0.00075)
    threshold_values = sorted({float(max(0.00075, min(0.95, value))) for value in raw_thresholds}, reverse=True)
    trials = []
    best_points = []
    best_threshold = threshold_values[-1]
    best_rank = (-1, -1, -1)
    max_prob = float(prob.max()) if prob.size else 0.0
    p99 = float(np.percentile(prob, 99.0)) if prob.size else 0.0

    for current_threshold in threshold_values:
        ys, xs = np.where(local_max & (prob >= current_threshold))
        order = np.argsort(prob[ys, xs])[::-1]
        chosen = {}
        rejected_nonfinite = 0
        rejected_out_of_bounds = 0
        rejected_lattice_offset = 0
        for idx in order:
            xh, yh = int(xs[idx]), int(ys[idx])
            heat_conf = float(prob[yh, xh])
            rr_f = float(rmap[yh, xh]) * (board_size - 1)
            cc_f = float(cmap[yh, xh]) * (board_size - 1)
            if not np.isfinite(rr_f + cc_f):
                rejected_nonfinite += 1
                continue
            rr, cc = int(np.floor(rr_f + 0.5)), int(np.floor(cc_f + 0.5))
            if not (0 <= rr < board_size and 0 <= cc < board_size):
                rejected_out_of_bounds += 1
                continue
            dr, dc = abs(rr_f - rr), abs(cc_f - cc)
            offset = float(np.hypot(dr, dc))
            # Values near a half-cell boundary are ambiguous, but a modest
            # regression error should lower confidence, not erase the detection.
            if max(dr, dc) > 0.88:
                rejected_lattice_offset += 1
                continue
            align_score = float(np.exp(-0.5 * (dr*dr + dc*dc) / (0.42*0.42)))
            score = heat_conf * align_score
            # Subpixel centroid near the peak reduces the two-pixel quantization
            # from using the 256x256 heatmap on a 512x512 input canvas.
            y0, y1 = max(0, yh-1), min(prob.shape[0], yh+2)
            x0, x1 = max(0, xh-1), min(prob.shape[1], xh+2)
            patch = prob[y0:y1, x0:x1]
            floor = max(current_threshold * 0.45, heat_conf * 0.45)
            weights = np.maximum(patch - floor, 0.0)
            if float(weights.sum()) > 1e-8:
                yy, xx = np.mgrid[y0:y1, x0:x1]
                xf = float((xx * weights).sum() / weights.sum())
                yf = float((yy * weights).sum() / weights.sum())
            else:
                xf, yf = float(xh), float(yh)
            candidate = {
                "row": rr, "col": cc,
                "x_heatmap": xf, "y_heatmap": yf,
                "x_model_canvas": xf * 2.0, "y_model_canvas": yf * 2.0,
                "confidence": float(max(score, 1e-5)),
                "heatmap_confidence": heat_conf,
                "assignment_score": float(align_score),
                "row_float": rr_f, "col_float": cc_f,
                "row_col_offset": offset,
            }
            key = (rr, cc)
            if key not in chosen or candidate["confidence"] > chosen[key]["confidence"]:
                chosen[key] = candidate
        points = list(chosen.values())
        rows = {p["row"] for p in points}
        cols = {p["col"] for p in points}
        spanning = min(len(rows), len(cols))
        trial = {"threshold": current_threshold, "local_maxima_above_threshold": int(len(xs)),
                 "assigned_unique_intersections": len(points), "unique_rows": len(rows),
                 "unique_cols": len(cols), "min_row_col_span": spanning,
                 "rejected_nonfinite_row_col": rejected_nonfinite,
                 "rejected_out_of_board_indices": rejected_out_of_bounds,
                 "rejected_row_col_offset": rejected_lattice_offset,
                 "mean_candidate_confidence": float(np.mean([p["confidence"] for p in points])) if points else 0.0}
        trials.append(trial)
        rank = (len(points), spanning, int(round(sum(p["confidence"] for p in points) * 1000)))
        if rank > best_rank:
            best_rank, best_points, best_threshold = rank, points, current_threshold
    # Use the strongest overall lattice support across all thresholds, rather
    # than stopping at exactly 12 detections. More well-aligned points make the
    # distortion/homography fit substantially better constrained.
    points, chosen_threshold = best_points, best_threshold
    diagnostics = {"requested_threshold": float(threshold),
                   "chosen_threshold": float(chosen_threshold),
                   "threshold_trials": trials,
                   "heatmap_max_probability": max_prob,
                   "heatmap_p99_probability": p99,
                   "decoded_intersections": len(points),
                   "minimum_for_fit": 12}
    return points, diagnostics


def grid_input_tensor_from_rgb(rgb_canvas: np.ndarray, color_space: str = "rgb") -> torch.Tensor:
    """Build a grid-model tensor from an RGB uint8 canvas without mutating it.

    Lab-trained checkpoints use normalized CIELAB D65/2° (L*/100, a*/128,
    b*/128). Diagnostic canvases and all geometric scoring remain RGB.
    """
    image = np.asarray(rgb_canvas)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Grid model canvas must be HxWx3 RGB, got {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"Grid model canvas must be uint8 RGB, got {image.dtype}")
    mode = str(color_space).strip().lower()
    if mode not in ("rgb", "lab"):
        raise ValueError(f"Unsupported grid checkpoint input_color_space={color_space!r}")
    tensor = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return convert_input_color(tensor, mode).contiguous()


def checkpoint_grid_color_space(payload: dict) -> str:
    """Read the trained input representation; legacy checkpoints are RGB."""
    mode = str(payload.get("input_color_space", "rgb")).strip().lower()
    if mode not in ("rgb", "lab"):
        raise ValueError(f"Unsupported grid checkpoint input_color_space={mode!r}; expected 'rgb' or 'lab'")
    return mode


def _predict_candidates(rgb: np.ndarray, model, requested_size=None, threshold=0.035,
                        roi=None, roi_polygon=None, candidate_budget_multipliers=None,
                        input_color_space: str = "rgb"):
    """Predict lattice points using an optional crop and soft polygon constraint.

    The network sees a 512-square letterboxed image (or a loose crop thereof).
    Predicted crop coordinates are mapped back into the full-frame 512 canvas,
    because the distortion model's principal point is defined in that full-frame
    coordinate system. The polygon is not a calibration target: it is an
    approximate sharp-region envelope used for soft containment and scoring.
    """
    full_canvas, full_transform = letterbox_rgb(rgb)
    crop_x0 = crop_y0 = 0
    crop_transform = {"scale": 1.0, "left": 0, "top": 0, "source_width": INPUT_SIZE,
                      "source_height": INPUT_SIZE, "resized_width": INPUT_SIZE,
                      "resized_height": INPUT_SIZE, "canvas_size": INPUT_SIZE}
    model_canvas = full_canvas
    roi_source = None
    roi_canvas = [0, 0, INPUT_SIZE, INPUT_SIZE]
    if roi is not None:
        if len(roi) != 4:
            raise ValueError("ROI must contain x, y, width, height in original image pixels")
        rx, ry, rw, rh = (float(v) for v in roi)
        src_h, src_w = rgb.shape[:2]
        if rw < 8 or rh < 8 or rx < 0 or ry < 0 or rx + rw > src_w or ry + rh > src_h:
            raise ValueError(f"ROI {roi} must be at least 8x8 and entirely inside the {src_w}x{src_h} source image")
        roi_source = [rx, ry, rw, rh]
        corners = np.asarray([[rx, ry], [rx + rw, ry + rh]], dtype=np.float32)
        mapped = map_points_to_canvas(corners, full_transform)
        crop_x0 = max(0, int(np.floor(mapped[0, 0])))
        crop_y0 = max(0, int(np.floor(mapped[0, 1])))
        crop_x1 = min(INPUT_SIZE, int(np.ceil(mapped[1, 0])))
        crop_y1 = min(INPUT_SIZE, int(np.ceil(mapped[1, 1])))
        if crop_x1 - crop_x0 < 8 or crop_y1 - crop_y0 < 8:
            raise ValueError("ROI maps to an empty or too-small region after image letterboxing")
        model_canvas, crop_transform = letterbox_rgb(full_canvas[crop_y0:crop_y1, crop_x0:crop_x1])
        roi_canvas = [crop_x0, crop_y0, crop_x1 - crop_x0, crop_y1 - crop_y0]

    roi_polygon_canvas = None
    if roi_polygon is not None:
        polygon_source = np.asarray(roi_polygon, dtype=np.float32).reshape(-1, 2)
        if len(polygon_source) != 4 or not np.isfinite(polygon_source).all():
            raise ValueError("ROI polygon must contain four finite source-image points")
        src_h, src_w = rgb.shape[:2]
        if ((polygon_source[:, 0] < 0).any() or (polygon_source[:, 0] >= src_w).any()
                or (polygon_source[:, 1] < 0).any() or (polygon_source[:, 1] >= src_h).any()):
            raise ValueError("ROI polygon points must lie inside the source image")
        roi_polygon_canvas = map_points_to_canvas(polygon_source, full_transform)

    # Keep model_canvas as RGB uint8 for diagnostics and overlays. Only the
    # tensor supplied to the network is converted to the checkpoint's space.
    tensor = grid_input_tensor_from_rgb(model_canvas, input_color_space)
    model.eval()
    with torch.inference_mode():
        hm_logits, row_map, col_map, size_logits = model(tensor)
        prob = torch.sigmoid(hm_logits[0, 0]).cpu().numpy()
        rmap = row_map[0, 0].cpu().numpy()
        cmap = col_map[0, 0].cpu().numpy()
        size_probs = torch.softmax(size_logits, dim=1)[0].cpu().numpy()
    pred_class = int(np.argmax(size_probs))
    predicted_size = SIZE_OPTIONS[pred_class]
    board_size = int(requested_size or predicted_size)

    # Transform each heatmap peak into the original full 512-square letterbox
    # coordinate system, then infer its row/column by fitting a complete lattice.
    # Crucially, the regression row/column maps are diagnostics only: the observed
    # failure mode was a good heatmap paired with nearly constant column outputs.
    peak_xy_hm, peak_conf, peak_meta = _extract_heatmap_peaks(
        prob, threshold=threshold, max_peaks=grid_peak_budget(board_size, candidate_budget_multipliers))
    sx = float(crop_transform["scale"])
    left = float(crop_transform["left"])
    top = float(crop_transform["top"])
    peak_xy_canvas = np.empty_like(peak_xy_hm, dtype=np.float32)
    if len(peak_xy_hm):
        x_model = peak_xy_hm[:, 0] * 2.0
        y_model = peak_xy_hm[:, 1] * 2.0
        peak_xy_canvas[:, 0] = crop_x0 + (x_model - left) / max(sx, 1e-8)
        peak_xy_canvas[:, 1] = crop_y0 + (y_model - top) / max(sx, 1e-8)
    points, candidate_diagnostics = decode_heatmap_global_lattice(
        prob, board_size, peak_xy_canvas=peak_xy_canvas, peak_confidence=peak_conf,
        coordinate_scale=max(1.0, sx), roi_polygon_canvas=roi_polygon_canvas,
        scoring_rgb=full_canvas, peak_meta=peak_meta)
    candidate_diagnostics["peak_extraction"] = peak_meta
    candidate_diagnostics["candidate_budget_multipliers"] = (
        {str(k): float(v) for k, v in candidate_budget_multipliers.items()}
        if candidate_budget_multipliers is not None else None)
    if roi_polygon_canvas is not None:
        peak_signed = _polygon_signed_distances(peak_xy_canvas, roi_polygon_canvas)
        candidate_diagnostics["roi_candidate_summary"] = {
            "candidate_peaks_total": int(len(peak_xy_canvas)),
            "candidate_peaks_inside_polygon": int(np.sum(peak_signed >= 0)),
            "candidate_peaks_outside_polygon": int(np.sum(peak_signed < 0)),
            "signed_distance_units": "pixels on the full 512x512 letterbox canvas",
            "note": "Peaks outside the polygon are retained only as soft evidence within about one local grid spacing during lattice scoring.",
        }
    # Record that the old per-pixel row/column heads were not used for assignment.
    candidate_diagnostics["row_col_regression_used_for_assignment"] = False
    candidate_diagnostics["row_col_regression_debug_stats"] = {
        "row_map_min": float(np.min(rmap)), "row_map_max": float(np.max(rmap)),
        "col_map_min": float(np.min(cmap)), "col_map_max": float(np.max(cmap)),
        "row_map_std": float(np.std(rmap)), "col_map_std": float(np.std(cmap)),
    }
    full_transform = dict(full_transform)
    full_transform.update({"source_roi_px": roi_source, "roi_canvas_xywh": roi_canvas,
                           "model_crop_transform": crop_transform,
                           "used_roi_crop": bool(roi is not None),
                           "source_roi_polygon_px": np.asarray(roi_polygon).tolist() if roi_polygon is not None else None,
                           "roi_polygon_canvas_xy": roi_polygon_canvas.tolist() if roi_polygon_canvas is not None else None})
    candidate_diagnostics["model_input_color_space"] = str(input_color_space).lower()
    full_transform["candidate_diagnostics"] = candidate_diagnostics
    full_transform["model_input_color_space"] = str(input_color_space).lower()
    return full_canvas, full_transform, points, board_size, predicted_size, size_probs, prob, model_canvas

def rectify_with_fitted_grid(canvas, board_size, homography, distortion,
                             rectified_first: float = RECTIFIED_FIRST,
                             rectified_last: float = RECTIFIED_LAST):
    """Rectify using an explicit state-canvas grid extent; detector coordinates stay unchanged."""
    yy, xx = np.indices((RECTIFIED_SIZE, RECTIFIED_SIZE), dtype=np.float32)
    rectified_stride = (float(rectified_last) - float(rectified_first)) / float(board_size - 1)
    cols = (xx - float(rectified_first)) / rectified_stride
    rows = (yy - float(rectified_first)) / rectified_stride
    rc = np.column_stack((cols.reshape(-1), rows.reshape(-1)))
    ideal = _project_homography(np.asarray([
        homography[0, 0], homography[0, 1], homography[0, 2],
        homography[1, 0], homography[1, 1], homography[1, 2],
        homography[2, 0], homography[2, 1]], dtype=np.float64), rc)
    source = _brown_distort(ideal, distortion["k1"], distortion["k2"],
                            distortion["p1"], distortion["p2"])
    map_x = source[:, 0].reshape(RECTIFIED_SIZE, RECTIFIED_SIZE).astype(np.float32)
    map_y = source[:, 1].reshape(RECTIFIED_SIZE, RECTIFIED_SIZE).astype(np.float32)
    rectified = remap_rgb_no_reflection(canvas, map_x, map_y, interpolation=cv2.INTER_CUBIC)
    return rectified, map_x, map_y


def draw_rectified_grid_overlay(rectified_rgb: np.ndarray, board_size: int,
                                 first: float = RECTIFIED_FIRST,
                                 last: float = RECTIFIED_LAST) -> np.ndarray:
    """Overlay the exact canonical intersection coordinates used by the state model.

    The state classifier samples each intersection at ``first + i*(last-first)/(N-1)``
    along both axes. This diagnostic draws the same row/column lines and explicit
    center markers on a copy of the rectified RGB image, without altering the image
    actually passed to the classifier.
    """
    image = np.asarray(rectified_rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected an RGB image with shape HxWx3, got {image.shape}")
    if not (np.isfinite(first) and np.isfinite(last) and 0 <= first < last < min(image.shape[:2])):
        raise ValueError(f"Invalid rectified grid bounds first={first}, last={last} for image {image.shape[:2]}")
    if int(board_size) not in SIZE_OPTIONS:
        raise ValueError(f"Unsupported board size {board_size}; expected one of {SIZE_OPTIONS}")

    n = int(board_size)
    centers = np.linspace(float(first), float(last), n)
    annotated = image.copy()
    # Thin translucent cyan grid lines show the precise lattice the classifier
    # samples against. Keeping the original sharp image as the base makes the
    # overlay inspectable without replacing the image used for inference.
    line_layer = annotated.copy()
    grid_color_rgb = (30, 225, 245)
    for coord in centers:
        xy = int(round(float(coord)))
        cv2.line(line_layer, (int(round(first)), xy), (int(round(last)), xy),
                 grid_color_rgb, 1, cv2.LINE_AA)
        cv2.line(line_layer, (xy, int(round(first))), (xy, int(round(last))),
                 grid_color_rgb, 1, cv2.LINE_AA)
    annotated = cv2.addWeighted(annotated, 0.68, line_layer, 0.32, 0.0)

    # Mark each exact continuous sampling center, including locations where the
    # rounded line pixels differ by a fraction of a pixel. White outer rings keep
    # the colored center markers readable on both dark and pale intersections.
    for y in centers:
        for x in centers:
            pt = (int(round(float(x))), int(round(float(y))))
            cv2.circle(annotated, pt, 3, (250, 250, 250), 1, cv2.LINE_AA)
            cv2.circle(annotated, pt, 1, (255, 90, 35), -1, cv2.LINE_AA)
    return annotated


def _draw_fitted_grid_overlay(canvas: np.ndarray, board_size: int, homography: np.ndarray,
                              distortion: dict, points: list[dict], inlier_threshold_px: float) -> np.ndarray:
    """Visualize the fitted curved lattice and detected peaks on the 512px canvas.

    Magenta lines are the fitted lens-distorted grid, yellow rings are the fitted
    intersections, green circles are close detected peaks, and red circles are
    assigned peaks whose residual exceeds the robust inlier threshold.
    """
    overlay = np.asarray(canvas).copy()
    params = _homography_params_from_matrix(np.asarray(homography, dtype=np.float64))
    params[8:12] = [float(distortion[k]) for k in ("k1", "k2", "p1", "p2")]
    sample = np.linspace(0.0, float(board_size - 1), max(64, board_size * 8))

    def project_line(rc):
        projected = _distorted_project(params, np.asarray(rc, dtype=np.float64))
        projected = projected[np.isfinite(projected).all(axis=1)]
        if len(projected) < 2:
            return
        # Keep coordinates safely bounded before integer conversion; OpenCV clips
        # the line to the canvas, while this avoids pathological integer overflow.
        xy = np.clip(np.rint(projected), -2048, 2560).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [xy], False, (235, 65, 205), 1, cv2.LINE_AA)

    for row in range(board_size):
        project_line(np.column_stack((sample, np.full_like(sample, float(row)))))
    for col in range(board_size):
        project_line(np.column_stack((np.full_like(sample, float(col)), sample)))

    grid_rc = _grid_coordinates(board_size)
    predicted = _distorted_project(params, grid_rc)
    for x, y in predicted:
        if np.isfinite(x) and np.isfinite(y) and -4 <= x < overlay.shape[1] + 4 and -4 <= y < overlay.shape[0] + 4:
            cv2.circle(overlay, (int(round(x)), int(round(y))), 2, (255, 220, 0), 1, cv2.LINE_AA)

    for point in points:
        x, y = int(round(float(point["x"]))), int(round(float(point["y"])))
        if not (0 <= x < overlay.shape[1] and 0 <= y < overlay.shape[0]):
            continue
        rc = np.asarray([[float(point["col"]), float(point["row"])]], dtype=np.float64)
        fitted_xy = _distorted_project(params, rc)[0]
        error = float(np.linalg.norm(fitted_xy - np.asarray([point["x"], point["y"]], dtype=np.float64)))
        is_inlier = error <= float(inlier_threshold_px)
        cv2.circle(overlay, (x, y), 4, (20, 245, 35) if is_inlier else (255, 45, 35), 1, cv2.LINE_AA)
    return overlay


def auto_rectify_rgb(rgb: np.ndarray, checkpoint, expected_size=None, threshold=0.035, roi=None,
                     detection_rgb: np.ndarray | None = None,
                     roi_polygon: np.ndarray | None = None,
                     rectified_first: float = RECTIFIED_FIRST,
                     rectified_last: float = RECTIFIED_LAST,
                     candidate_budget_multipliers: dict[int, float] | None = None):
    """Detect grid on unrectified photo, fit camera distortion + homography, rectify.

    Returns rectified RGB, a 512x512 detection overlay, and a JSON-serializable
    calibration report. ``expected_size`` can be set from a known state model.
    """
    model, payload = load_grid_checkpoint(checkpoint, map_location="cpu")
    input_color_space = checkpoint_grid_color_space(payload)
    detect_image = rgb if detection_rgb is None else np.asarray(detection_rgb)
    if detect_image.shape != np.asarray(rgb).shape:
        raise ValueError("detection_rgb must have the same image dimensions as the source RGB image")
    canvas, transform, points, size, predicted_size, size_probs, heat, model_canvas = _predict_candidates(
        detect_image, model, requested_size=expected_size, threshold=threshold, roi=roi,
        roi_polygon=roi_polygon, candidate_budget_multipliers=candidate_budget_multipliers,
        input_color_space=input_color_space)
    diagnostics = transform.get("candidate_diagnostics", {})
    if diagnostics.get("failure"):
        raise ValueError(
            f"Grid fitter declined calibration: {diagnostics['failure']}. "
            "Inspect the candidate/heatmap diagnostics or try a tighter, well-padded ROI.")
    if len(points) < 12:
        diagnostics = transform.get("candidate_diagnostics", {})
        raise ValueError(
            f"Only {len(points)} grid intersections were decoded (need at least 12 for automatic calibration). "
            f"Heatmap max={diagnostics.get('heatmap_max_probability', 0.0):.3f}; "
            f"threshold trials={diagnostics.get('threshold_trials', [])}. "
            "The command now saves candidate/heatmap diagnostics on failure; you can also try a loose --roi crop."
        )
    h, distortion = fit_distortion_aware_grid(points)
    if distortion["reprojection_rmse_px"] > 10.0:
        raise ValueError(
            f"Automatic grid fit is poor (RMSE {distortion['reprojection_rmse_px']:.1f}px). "
            "Try another photo or inspect the grid detector's output; refusing to return a misleading rectification.")
    # Detect on the optionally blurred image, but always rectify pixels from the
    # original photograph so ROI background suppression never contaminates the
    # stone-state classifier's board patches.
    source_canvas, source_transform = letterbox_rgb(np.asarray(rgb))
    if not (0.0 < float(rectified_first) < float(rectified_last) < RECTIFIED_SIZE - 1.0):
        raise ValueError(f"Invalid requested state-grid rectification bounds: {rectified_first}..{rectified_last}")
    rectified, map_x, map_y = rectify_with_fitted_grid(
        source_canvas, size, h, distortion, rectified_first, rectified_last)
    candidate_diag = transform.get("candidate_diagnostics", {})
    selected_lattice = candidate_diag.get("selected_lattice_score", {})
    fit_diag = dict(selected_lattice.get("fit_diagnostics", {}))
    fit_threshold = float(fit_diag.get("inlier_threshold_px", 5.0))
    fitted_params = _homography_params_from_matrix(h)
    fitted_params[8:12] = [distortion[k] for k in ("k1", "k2", "p1", "p2")]
    fitted_grid_points_canvas = _distorted_project(
        fitted_params, _grid_coordinates(size)).reshape(size, size, 2)
    point_rc = np.asarray([[float(p["col"]), float(p["row"])] for p in points], dtype=np.float64)
    point_xy = np.asarray([[float(p["x"]), float(p["y"])] for p in points], dtype=np.float64)
    point_pred = _distorted_project(fitted_params, point_rc)
    point_errors = np.linalg.norm(point_pred - point_xy, axis=1)
    annotated_points = []
    for point, error in zip(points, point_errors):
        item = dict(point)
        item["reprojection_error_px"] = float(error)
        item["fit_inlier"] = bool(np.isfinite(error) and error <= fit_threshold)
        annotated_points.append(item)
    final_inlier_mask = np.asarray([p["fit_inlier"] for p in annotated_points], dtype=bool)
    fit_diag["final_reassociated_points"] = int(len(annotated_points))
    fit_diag["final_reassociated_inliers"] = int(final_inlier_mask.sum())
    fit_diag["final_reassociated_outliers"] = int((~final_inlier_mask).sum())
    fit_diag["final_reassociated_inlier_fraction"] = float(final_inlier_mask.mean()) if len(final_inlier_mask) else 0.0
    fit_diag["final_reassociated_median_error_px"] = float(np.median(point_errors)) if len(point_errors) else None
    fit_diag["final_reassociated_p90_error_px"] = float(np.percentile(point_errors, 90)) if len(point_errors) else None
    overlay = _draw_fitted_grid_overlay(canvas, size, h, distortion, annotated_points, fit_threshold)
    distortion_report = {key: value for key, value in distortion.items()
                         if key not in ("point_inlier_mask", "point_reprojection_errors_px")}
    report = {
        "grid_checkpoint": str(checkpoint), "detector_epoch": payload.get("epoch"),
        "grid_input_color_space": input_color_space,
        "grid_input_preprocessing": ("CIELAB D65/2°; L*/100, a*/128, b*/128" if input_color_space == "lab" else "sRGB RGB / 255"),
        "board_size_used": size, "board_size_classifier_prediction": predicted_size,
        "board_size_probabilities": {str(k): float(v) for k, v in zip(SIZE_OPTIONS, size_probs)},
        "letterbox_transform": transform, "detected_intersections": len(points),
        "detection_input_separate_from_source": bool(detection_rgb is not None),
        "candidate_diagnostics": transform.get("candidate_diagnostics", {}),
        "source_roi_px": transform.get("source_roi_px"),
        "source_roi_polygon_px": transform.get("source_roi_polygon_px"),
        "roi_polygon_canvas_xy": transform.get("roi_polygon_canvas_xy"),
        "roi_canvas_xywh": transform.get("roi_canvas_xywh"),
        "detected_points": annotated_points,
        "grid_fit_diagnostics": fit_diag,
        "homography_undistorted_grid_to_image_canvas": h.tolist(),
        "brown_conrady_distortion": distortion_report,
        "fitted_grid_points_canvas_xy": fitted_grid_points_canvas.tolist(),
        "fitted_grid_points_note": "All expected grid intersections projected into the 512x512 source canvas by the lattice fitted from detected heatmap peaks; used for state-model projection features.",
        "rectification": {"size": RECTIFIED_SIZE, "first_grid_center": float(rectified_first),
                          "last_grid_center": float(rectified_last),
                          "grid_stride": (float(rectified_last) - float(rectified_first)) / float(size - 1),
                          "border_cells_top_left": float(rectified_first) / ((float(rectified_last) - float(rectified_first)) / float(size - 1)),
                          "border_cells_bottom_right": float((RECTIFIED_SIZE - 1) - float(rectified_last)) / ((float(rectified_last) - float(rectified_first)) / float(size - 1)),
                          "normalization": "state rectification extent is supplied by the state checkpoint; grid-detector coordinates remain on their independent 512px letterbox canvas"},
    }
    return rectified, overlay, report

def diagnose_grid_rgb(rgb: np.ndarray, checkpoint, expected_size=None, threshold=0.035, roi=None,
                      detection_rgb: np.ndarray | None = None,
                      roi_polygon: np.ndarray | None = None,
                      candidate_budget_multipliers: dict[int, float] | None = None):
    """Return candidate overlays/heatmap metadata even when geometric fitting fails."""
    model, payload = load_grid_checkpoint(checkpoint, map_location="cpu")
    input_color_space = checkpoint_grid_color_space(payload)
    detect_image = rgb if detection_rgb is None else np.asarray(detection_rgb)
    if detect_image.shape != np.asarray(rgb).shape:
        raise ValueError("detection_rgb must have the same image dimensions as the source RGB image")
    canvas, transform, points, size, predicted_size, size_probs, heat, model_canvas = _predict_candidates(
        detect_image, model, requested_size=expected_size, threshold=threshold, roi=roi,
        roi_polygon=roi_polygon, candidate_budget_multipliers=candidate_budget_multipliers,
        input_color_space=input_color_space)
    overlay = canvas.copy()
    roi_polygon_canvas = transform.get("roi_polygon_canvas_xy")
    if roi_polygon_canvas is not None:
        polygon_i = np.round(np.asarray(roi_polygon_canvas, dtype=np.float32)).astype(np.int32)
        cv2.polylines(overlay, [polygon_i], True, (255, 205, 40), 2, cv2.LINE_AA)
    for point in points:
        x, y = int(round(point["x"])), int(round(point["y"]))
        cv2.circle(overlay, (x, y), 4, (255, 40, 25), 1, cv2.LINE_AA)
        cv2.putText(overlay, f"{point['row']},{point['col']}:{point['heatmap_confidence']:.2f}",
                    (x+3, y-3), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (255, 40, 25), 1, cv2.LINE_AA)
    # Normalize only the visualization so very low-confidence heatmaps remain
    # inspectable. The JSON always preserves the original unnormalized scores.
    heat_peak = float(np.max(heat)) if np.asarray(heat).size else 0.0
    heat_vis = np.asarray(heat, dtype=np.float32) / max(heat_peak, 1e-8)
    heat_u8 = np.clip(heat_vis * 255.0, 0, 255).astype(np.uint8)
    heat_color_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
    heat_color_rgb = cv2.cvtColor(heat_color_bgr, cv2.COLOR_BGR2RGB)
    probability = np.asarray(heat, dtype=np.float32)
    peaks = cv2.dilate(probability, np.ones((3, 3), np.uint8))
    raw_peak_mask = (probability >= peaks - 1e-7) & (probability >= max(0.00075, threshold * 0.10))
    raw_ys, raw_xs = np.where(raw_peak_mask)
    if len(raw_xs):
        raw_order = np.argsort(probability[raw_ys, raw_xs])[::-1][:min(500, len(raw_xs))]
        raw_peak_xy = [[int(raw_xs[i] * 2), int(raw_ys[i] * 2), float(probability[raw_ys[i], raw_xs[i]])]
                       for i in raw_order]
    else:
        raw_peak_xy = []
    report = {
        "grid_checkpoint": str(checkpoint), "detector_epoch": payload.get("epoch"),
        "grid_input_color_space": input_color_space,
        "grid_input_preprocessing": ("CIELAB D65/2°; L*/100, a*/128, b*/128" if input_color_space == "lab" else "sRGB RGB / 255"),
        "board_size_used": size, "board_size_classifier_prediction": predicted_size,
        "board_size_probabilities": {str(k): float(v) for k, v in zip(SIZE_OPTIONS, size_probs)},
        "detected_intersections": len(points), "raw_heatmap_peak_count": int(len(raw_xs)),
        "heatmap_probability_stats": {
            "min": float(np.min(probability)), "mean": float(np.mean(probability)),
            "median": float(np.median(probability)), "p95": float(np.percentile(probability, 95)),
            "p99": float(np.percentile(probability, 99)), "max": heat_peak,
            "fraction_above_0_001": float(np.mean(probability >= 0.001)),
            "fraction_above_0_005": float(np.mean(probability >= 0.005)),
            "fraction_above_0_01": float(np.mean(probability >= 0.01)),
        },
        "raw_heatmap_top_peaks_model_canvas_xy_confidence": raw_peak_xy,
        "candidate_diagnostics": transform.get("candidate_diagnostics", {}),
        "source_roi_polygon_px": transform.get("source_roi_polygon_px"),
        "roi_polygon_canvas_xy": transform.get("roi_polygon_canvas_xy"),
        "detected_points": points,
        "letterbox_transform": transform,
        "heatmap_shape": list(heat.shape),
        "note": "Diagnostic outputs are saved even when there are too few detections to fit calibration.",
    }
    return overlay, heat_color_rgb, report

