# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Predict-image-equivalent simulation of the user's four-click ROI.

The four simulated clicks are placed just outside the four labelled grid
corners.  The polygon is then handed to the same convex-quad ordering,
outside-ROI blur and bbox crop used by predict_image.py.  The polygon is NOT
expanded to contain every outer lattice point: radial camera distortion may
legitimately carry some edge intersections outside the clicked quadrilateral.
Those candidates are handled by the production decoder's soft ROI leakage
weights and robust iterative lattice fit.
"""
from __future__ import annotations

import hashlib

import cv2
import numpy as np

from roi_blur import order_quad_points, blur_outside_polygon_rgb
from roi_selector import polygon_bbox

ROI_SCENARIOS = (
    "expand_03",
    "expand_05",
    "expand_08",
    "corner_perturbed",
    "asymmetric",
)
ROI_SCENARIO_EXPANSIONS = {
    "expand_03": 0.03,
    "expand_05": 0.05,
    "expand_08": 0.08,
    "corner_perturbed": 0.05,
}


def _ordered_corners(grid_points: np.ndarray) -> np.ndarray:
    p = np.asarray(grid_points, dtype=np.float32)
    if p.ndim != 3 or p.shape[0] != p.shape[1] or p.shape[2] != 2 or p.shape[0] not in (9, 13, 19):
        raise ValueError(f"Expected an N×N×2 grid, got {p.shape}")
    if not np.isfinite(p).all():
        raise ValueError("Ground-truth grid points must all be finite")
    corners = np.asarray([p[0, 0], p[0, -1], p[-1, -1], p[-1, 0]], dtype=np.float32)
    return order_quad_points(corners)


def _outer_boundary_points(grid_points: np.ndarray) -> np.ndarray:
    p = np.asarray(grid_points, dtype=np.float32)
    return np.concatenate((p[0], p[-1], p[:, 0], p[:, -1]), axis=0)


def _radical_inverse(index: int, base: int) -> float:
    value = 0.0
    factor = 1.0 / float(base)
    n = int(index)
    while n:
        n, digit = divmod(n, base)
        value += digit * factor
        factor /= float(base)
    return value


def _scenario_expansions(grid_points: np.ndarray, scenario: str) -> np.ndarray:
    if scenario != "asymmetric":
        if scenario not in ROI_SCENARIO_EXPANSIONS:
            raise ValueError(f"Unknown ROI scenario {scenario!r}; expected one of {ROI_SCENARIOS}")
        return np.full(4, ROI_SCENARIO_EXPANSIONS[scenario], dtype=np.float64)
    raw = np.ascontiguousarray(np.asarray(grid_points, dtype="<f4"))
    digest = hashlib.sha256(b"go-board-predict-image-asymmetric-clicks-v1\0" + raw.tobytes()).digest()
    start = int.from_bytes(digest[:4], "little") + 1
    primes = (2, 3, 5, 7)
    return np.asarray([0.03 + 0.05 * _radical_inverse(start, prime) for prime in primes],
                      dtype=np.float64)


def _corner_clicks(grid_points: np.ndarray, scenario: str, expansion_scale: float = 1.0):
    """Return outward, near-corner clicks with only subpixel-scale click noise."""
    corners = _ordered_corners(grid_points).astype(np.float64)
    center = corners.mean(axis=0)
    radial = corners - center
    ratios = _scenario_expansions(grid_points, scenario) * float(expansion_scale)
    clicks = center + radial * (1.0 + ratios[:, None])

    jitter = np.zeros((4, 2), dtype=np.float64)
    if scenario == "corner_perturbed":
        raw = np.ascontiguousarray(np.asarray(grid_points, dtype="<f4"))
        digest = hashlib.sha256(b"go-board-predict-image-click-noise-v1\0" + raw.tobytes()).digest()
        start = int.from_bytes(digest[4:8], "little") + 1
        primes = (11, 13, 17, 19, 23, 29, 31, 37)
        values = np.asarray([_radical_inverse(start, p) for p in primes], dtype=np.float64)
        edge_lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
        span = max(float(np.linalg.norm(np.ptp(corners, axis=0))), 1.0)
        # Tiny click-placement noise: no more than 0.09% of the board diagonal
        # and 0.6% of its shortest edge, so even a narrow oblique quad stays ordered.
        amplitude = min(0.0009 * span, 0.006 * max(float(edge_lengths.min()), 1.0))
        jitter = (values.reshape(4, 2) * 2.0 - 1.0) * amplitude
        clicks += jitter

    # The selector normalizes arbitrary click order into one canonical convex quad.
    polygon = order_quad_points(np.asarray(clicks, dtype=np.float32))
    # Explicitly guarantee that each click remains outward from its corresponding
    # labelled corner and close to it. No edge-intersection containment test here.
    matched = []
    for corner in corners:
        index = int(np.argmin(np.linalg.norm(polygon.astype(np.float64) - corner, axis=1)))
        matched.append(index)
        displacement = polygon[index].astype(np.float64) - corner
        if float(np.dot(displacement, corner - center)) <= 0.0:
            raise ValueError("Simulated ROI click is not outward from its corresponding grid corner")
        if float(np.linalg.norm(displacement)) > 0.12 * max(float(np.linalg.norm(np.ptp(corners, axis=0))), 1.0):
            raise ValueError("Simulated ROI click is too far from its corresponding grid corner")
    if len(set(matched)) != 4:
        raise ValueError("Simulated ROI click correspondence is ambiguous")
    return polygon.astype(np.float32), jitter.astype(np.float32), ratios.astype(np.float32)


def _make_roi_polygon_with_diagnostics(grid_points: np.ndarray,
                                       image_shape: tuple[int, ...],
                                       scenario: str):
    h, w = int(image_shape[0]), int(image_shape[1])
    if h < 16 or w < 16:
        raise ValueError("ROI simulation requires an image at least 16×16")
    corners = _ordered_corners(grid_points)
    outer = _outer_boundary_points(grid_points).astype(np.float32)

    # A selected polygon must be in-frame like predict_image.py's manually
    # clicked quad. Reduce only the small outward margin if an outer corner is
    # close to the image border. We never pull/translate sides to fit edge points.
    failures = []
    for margin_scale in (1.0, 0.75, 0.5, 0.25, 0.1):
        try:
            polygon, jitter, ratios = _corner_clicks(grid_points, scenario, margin_scale)
        except ValueError as exc:
            failures.append(str(exc))
            continue
        in_frame = bool(
            polygon[:, 0].min() >= 0.0 and polygon[:, 0].max() <= w - 1.0
            and polygon[:, 1].min() >= 0.0 and polygon[:, 1].max() <= h - 1.0)
        if not in_frame:
            failures.append(f"outward click quad leaves image at margin scale {margin_scale:g}")
            continue
        # Diagnostics quantify edge leakage but do not gate acceptance.
        contour = polygon.reshape(-1, 1, 2)
        signed_distances = np.asarray([
            cv2.pointPolygonTest(contour, (float(x), float(y)), True)
            for x, y in outer.reshape(-1, 2)], dtype=np.float32)
        edge_outside = int(np.count_nonzero(signed_distances < 0.0))
        min_clearance = float(signed_distances.min()) if len(signed_distances) else 0.0
        diagnostics = {
            "geometry_version": "predict-image-click-quad-radial-v1",
            "click_model": "four outward near-corner clicks; convex hull ordering identical to predict_image",
            "corner_expansion_fractions": ratios.astype(float).tolist(),
            "applied_margin_scale": float(margin_scale),
            "click_jitter_max_abs_px": float(np.max(np.abs(jitter))),
            "outer_boundary_point_count": int(len(outer)),
            "outer_boundary_points_outside_roi": edge_outside,
            "outer_boundary_outside_fraction": float(edge_outside / max(len(outer), 1)),
            "minimum_outer_boundary_signed_clearance_px": min_clearance,
            "edge_point_containment_required": False,
            "edge_leakage_is_handled_by_production_soft_roi_fit": True,
            "fallback_axis_aligned_rectangle": False,
        }
        return polygon.astype(np.float32), diagnostics
    detail = "; ".join(failures[-5:]) or "no valid click geometry"
    raise ValueError(
        f"Could not construct an in-frame outward convex four-click ROI for scenario={scenario!r}. "
        f"No axis-aligned fallback is permitted. {detail}"
    )


def make_roi_polygon(grid_points: np.ndarray, image_shape: tuple[int, ...],
                     scenario: str, rng: np.random.Generator | None = None) -> np.ndarray:
    """Simulate predict_image four-click ROI selection; edge points may leak outside."""
    polygon, _diagnostics = _make_roi_polygon_with_diagnostics(grid_points, image_shape, scenario)
    return polygon


def sample_roi_scenario(rng: np.random.Generator) -> str:
    return ROI_SCENARIOS[int(rng.integers(0, len(ROI_SCENARIOS)))]


def assert_roi_inside_prepared_sharp_region(roi_polygon: np.ndarray,
                                             prepared_roi_corners: np.ndarray | None,
                                             *, margin_px: float = 1.0) -> None:
    """Prevent applying a new click ROI over pixels already blurred during preparation."""
    if prepared_roi_corners is None:
        return
    old = np.asarray(prepared_roi_corners, dtype=np.float32).reshape(-1, 2)
    new = np.asarray(roi_polygon, dtype=np.float32).reshape(-1, 2)
    if old.shape != (4, 2) or new.shape != (4, 2) or not np.isfinite(old).all() or not np.isfinite(new).all():
        raise ValueError("Prepared and simulated ROI polygons must both contain four finite corners")
    contour = old.reshape(-1, 1, 2)
    distances = [cv2.pointPolygonTest(contour, (float(x), float(y)), True) for x, y in new]
    minimum = float(min(distances))
    if minimum < float(margin_px):
        raise ValueError(
            "Simulated user ROI is not fully inside the previously sharp region of the prepared grid_image "
            f"(minimum signed clearance={minimum:.2f}px; required={margin_px:.2f}px). "
            "The prepared image cannot be unblurred. Use the shared full-frame camera-degraded source; "
            "do not replay camera effects on top of pre-blurred grid_images."
        )


def production_roi_preprocess(rgb: np.ndarray, grid_points: np.ndarray,
                              scenario: str, rng: np.random.Generator | None = None,
                              prepared_sharp_roi: np.ndarray | None = None):
    """Apply the same blur and bbox crop used by predict_image after a four-click ROI."""
    image = np.asarray(rgb, dtype=np.uint8)
    polygon, geometry_diagnostics = _make_roi_polygon_with_diagnostics(
        grid_points, image.shape, scenario)
    assert_roi_inside_prepared_sharp_region(polygon, prepared_sharp_roi)
    detector_rgb, blur_info = blur_outside_polygon_rgb(image, polygon, padding_fraction=0.0)
    bbox = polygon_bbox(polygon, image.shape, margin_fraction=0.025)
    blur_info["roi_geometry_diagnostics"] = geometry_diagnostics
    return detector_rgb, polygon, bbox, blur_info
