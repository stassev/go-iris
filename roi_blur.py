# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Shared polygon ROI geometry and outside-blur pipeline for training and inference.

The training pipeline expands a known board quadrilateral, jitters it to simulate
rough clicks, then applies this module's Euclidean outside-only feather and
isotropic Gaussian blur. Interactive inference uses the same mask/composite
operation and blur scales, but omits random jitter because the user's clicks
already provide the ROI uncertainty.
"""
from __future__ import annotations

import cv2
import numpy as np

FEATHER_PROFILE = "outside-only Euclidean segment-distance smoothstep"
DEFAULT_PADDING_FRACTION = 0.24


def _is_strictly_convex_quad(points: np.ndarray) -> bool:
    """Return whether four points, in perimeter order, form a nondegenerate convex quad."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        return False
    edges = np.roll(p, -1, axis=0) - p
    crosses = edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1] - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]
    area2 = float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)))
    return abs(area2) > 1e-3 and (np.all(crosses > 1e-3) or np.all(crosses < -1e-3))


def order_quad_points(points: np.ndarray) -> np.ndarray:
    """Return the four points in convex perimeter order, accepting any click order.

    Rejects duplicate, collinear, concave, or degenerate inputs instead of silently
    dropping an input point. This also fixes bow-tie orderings from user clicks.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        raise ValueError("ROI must contain exactly four finite points")
    if len(np.unique(np.round(pts, 4), axis=0)) != 4:
        raise ValueError("ROI corners must be distinct")
    hull = cv2.convexHull(pts.reshape(-1, 1, 2), clockwise=False, returnPoints=True).reshape(-1, 2)
    if hull.shape != (4, 2) or not _is_strictly_convex_quad(hull):
        raise ValueError("The four ROI points must form a non-degenerate convex quadrilateral")
    # Ensure each supplied point appears on the hull (convexHull otherwise hides
    # an interior point in a concave/invalid four-point selection).
    for point in pts:
        if float(np.min(np.linalg.norm(hull - point, axis=1))) > 1e-3:
            raise ValueError("All four ROI corners must be vertices of a convex quadrilateral")
    return hull.astype(np.float32)


def expand_quad_around_center(corners: np.ndarray, padding_fraction: float = DEFAULT_PADDING_FRACTION) -> np.ndarray:
    """Expand a perimeter-ordered quadrilateral radially around its centroid."""
    pts = order_quad_points(corners)
    if not 0.0 <= float(padding_fraction) <= 1.0:
        raise ValueError("padding_fraction must be between 0 and 1")
    center = pts.mean(axis=0)
    expanded = center + (pts - center) * (1.0 + float(padding_fraction))
    if not _is_strictly_convex_quad(expanded):
        raise ValueError("Expanded ROI is not a valid convex quadrilateral")
    return expanded.astype(np.float32)


def _convex_polygon_feather_alpha(shape: tuple[int, int], polygon: np.ndarray,
                                  feather_width: float) -> np.ndarray:
    """Make polygon interior fully sharp and smoothly feather only outward."""
    h, w = int(shape[0]), int(shape[1])
    points = order_quad_points(polygon)
    if h <= 0 or w <= 0:
        raise ValueError("mask shape must have positive dimensions")
    width = max(float(feather_width), 1.0)
    signed_area2 = float(np.sum(points[:, 0] * np.roll(points[:, 1], -1)
                                - points[:, 1] * np.roll(points[:, 0], -1)))
    orientation = 1.0 if signed_area2 > 0 else -1.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    inside = np.ones((h, w), dtype=bool)
    min_dist_sq = np.full((h, w), np.inf, dtype=np.float32)
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
        edge_len_sq = dx * dx + dy * dy
        edge_len = max(float(np.sqrt(edge_len_sq)), 1e-6)
        signed_distance = orientation * (dx * (yy - a[1]) - dy * (xx - a[0])) / edge_len
        inside &= signed_distance >= -1e-6
        projection = np.clip(((xx - a[0]) * dx + (yy - a[1]) * dy)
                             / max(edge_len_sq, 1e-12), 0.0, 1.0)
        nearest_x = a[0] + projection * dx
        nearest_y = a[1] + projection * dy
        dist_sq = (xx - nearest_x) ** 2 + (yy - nearest_y) ** 2
        np.minimum(min_dist_sq, dist_sq, out=min_dist_sq)
    alpha = np.ones((h, w), dtype=np.float32)
    outside = ~inside
    distance = np.sqrt(min_dist_sq[outside])
    t = np.clip(distance / width, 0.0, 1.0)
    eased = t * t * (3.0 - 2.0 * t)
    alpha[outside] = 1.0 - eased
    return np.clip(alpha, 0.0, 1.0)


def _composite_outside_blur(image_rgb: np.ndarray, polygon: np.ndarray,
                            blur_sigma_px: float, feather_width_px: float) -> np.ndarray:
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape HxWx3")
    alpha = _convex_polygon_feather_alpha(image.shape[:2], polygon, feather_width_px)
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=float(blur_sigma_px),
                               sigmaY=float(blur_sigma_px), borderType=cv2.BORDER_REPLICATE)
    out = image.astype(np.float32) * alpha[..., None] + blurred.astype(np.float32) * (1.0 - alpha[..., None])
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def blur_outside_board_roi(image_rgb: np.ndarray, board_corners: np.ndarray | None,
                           rng: np.random.Generator, padding_fraction: float = DEFAULT_PADDING_FRACTION) -> tuple[np.ndarray, dict]:
    """Training pipeline: pad and jitter known board corners, then blur outside the quad."""
    if board_corners is None:
        return image_rgb.copy(), {"applied": False, "reason": "no board corners"}
    try:
        corners = order_quad_points(board_corners)
    except (TypeError, ValueError):
        return image_rgb.copy(), {"applied": False, "reason": "invalid board corners"}
    if not 0.0 <= float(padding_fraction) <= 1.0:
        raise ValueError("padding_fraction must be between 0 and 1")
    h, w = image_rgb.shape[:2]
    center = corners.mean(axis=0)
    side_lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    span = max(float(side_lengths.max()), 1.0)
    base_expanded = center + (corners - center) * (1.0 + padding_fraction)
    click_sigma = float(rng.uniform(0.015, 0.055)) * span
    jitter = rng.normal(0.0, click_sigma, base_expanded.shape).astype(np.float32)
    expanded = base_expanded + jitter
    for _ in range(8):
        if _is_strictly_convex_quad(expanded):
            break
        jitter = rng.normal(0.0, click_sigma, base_expanded.shape).astype(np.float32)
        expanded = base_expanded + jitter
    if not _is_strictly_convex_quad(expanded):
        lo, hi = 0.0, 1.0
        for _ in range(20):
            mid = (lo + hi) * 0.5
            candidate = base_expanded + mid * jitter
            if _is_strictly_convex_quad(candidate):
                lo = mid
            else:
                hi = mid
        expanded = base_expanded + lo * jitter
    if not _is_strictly_convex_quad(expanded):
        expanded = base_expanded
    feather_width = max(8.0, float(rng.uniform(0.075, 0.11) * span))
    blur_sigma = float(rng.uniform(0.05, 0.08) * min(h, w))
    out = _composite_outside_blur(image_rgb, expanded, blur_sigma, feather_width)
    return out, {"applied": True, "padding_fraction": padding_fraction,
                 "click_jitter_sigma_px": click_sigma, "blur_sigma_px": blur_sigma,
                 "roi_corners_px": expanded.tolist(), "feather_width_px": feather_width,
                 "feather_profile": FEATHER_PROFILE,
                 "feather_outward_fraction": 1.0, "feather_inward_fraction": 0.0}


def blur_outside_polygon_rgb(image_rgb: np.ndarray, roi_corners: np.ndarray,
                             sigma: float | None = None,
                             padding_fraction: float = 0.0,
                             feather_width: float | None = None) -> tuple[np.ndarray, dict]:
    """Blur outside the selected *outer* ROI polygon using the training compositor.

    Uses midpoint parameters from the generator's random ranges (sigma 5–8% of
    the short frame side; feather 7.5–11% of the longest edge). The caller selects
    the desired outer boundary of the fully sharp region, so inference applies
    no additional geometric padding by default. Training begins with known board
    corners and expands them by 24%; the clicked inference polygon should instead
    be that expanded outer boundary. No random click jitter is applied at inference.
    """
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape HxWx3")
    h, w = image.shape[:2]
    corners = order_quad_points(roi_corners)
    side_lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    span = max(float(side_lengths.max()), 1.0)
    expanded = expand_quad_around_center(corners, padding_fraction)
    blur_sigma = float(sigma if sigma is not None else 0.065 * min(h, w))
    if not np.isfinite(blur_sigma) or blur_sigma <= 0:
        raise ValueError("sigma must be positive and finite")
    feather = float(feather_width if feather_width is not None else max(8.0, 0.0925 * span))
    if not np.isfinite(feather) or feather <= 0:
        raise ValueError("feather_width must be positive and finite")
    out = _composite_outside_blur(image, expanded, blur_sigma, feather)
    return out, {"applied": True, "selected_roi_corners_px": corners.tolist(),
                 "roi_corners_px": expanded.tolist(), "padding_fraction": float(padding_fraction),
                 "click_jitter_sigma_px": 0.0, "blur_sigma_px": blur_sigma,
                 "feather_width_px": feather, "feather_profile": FEATHER_PROFILE,
                 "feather_outward_fraction": 1.0, "feather_inward_fraction": 0.0,
                 "purpose": "grid detection only; original image retained for rectification",
                 "parameter_policy": "midpoint of generator ranges; no extra random jitter at inference"}
