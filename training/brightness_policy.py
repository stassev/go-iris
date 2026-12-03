# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Measured board-luminance targets for deliberately dark synthetic profiles.

Target luminance is measured from the actual rendered board polygon after all
Blender lights, world illumination, materials, and the view transform have been
combined. Values are display-referred sRGB luma in [0, 1], not EV estimates.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

# Measured median sRGB luma of the board top, excluding a narrow perimeter to
# avoid the bevel/side/background. The bands are intentionally separated enough
# that the profiles are visibly different in contact sheets.
BOARD_LUMA_TARGET_RANGES = {
    "underexposed": (0.28, 0.40),
    "dim": (0.18, 0.28),
    "very-dim": (0.09, 0.18),
}


def board_luma_target_range(profile: str) -> tuple[float, float] | None:
    """Return the display-luma target band for a profile, or None if uncalibrated."""
    return BOARD_LUMA_TARGET_RANGES.get(str(profile))


def choose_board_luma_target(profile: str, rng) -> float | None:
    """Choose a reproducible target within the selected profile's luma band."""
    band = board_luma_target_range(profile)
    if band is None:
        return None
    return float(rng.uniform(*band))


def board_luma_stats_rgb(
    rgb: np.ndarray,
    polygon_xy: Sequence[Sequence[float]],
    *,
    inset_fraction: float = 0.035,
) -> dict[str, float | int]:
    """Measure board brightness inside a convex quadrilateral in top-left pixels.

    ``rgb`` must contain display-referred sRGB values as floats [0,1] or integer
    values [0,255]. The mask is shrunk slightly toward its centroid to omit the
    board's bevel and edge/background pixels. No OpenCV dependency is required,
    so this helper can also be imported in Blender's bundled Python.
    """
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("rgb must be an HxWx3-or-more array")
    if not (0.0 <= inset_fraction < 0.25):
        raise ValueError("inset_fraction must be in [0, 0.25)")
    if np.issubdtype(image.dtype, np.integer):
        values = image[..., :3].astype(np.float32) / 255.0
    else:
        values = np.clip(image[..., :3].astype(np.float32), 0.0, 1.0)
    polygon = np.asarray(polygon_xy, dtype=np.float64)
    if polygon.shape != (4, 2) or not np.isfinite(polygon).all():
        raise ValueError("polygon_xy must be four finite x,y corners")
    center = polygon.mean(axis=0)
    polygon = center + (polygon - center) * (1.0 - 2.0 * inset_fraction)

    height, width = values.shape[:2]
    x0 = max(0, int(math.floor(float(polygon[:, 0].min()))))
    x1 = min(width, int(math.ceil(float(polygon[:, 0].max()))) + 1)
    y0 = max(0, int(math.floor(float(polygon[:, 1].min()))))
    y1 = min(height, int(math.ceil(float(polygon[:, 1].max()))) + 1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("board polygon falls outside the image")

    # Pixel-centre coordinates; all polygon edges must have the same cross-product
    # sign for a point to lie inside a convex polygon, regardless of winding.
    yy, xx = np.mgrid[y0:y1, x0:x1]
    xx = xx.astype(np.float64) + 0.5
    yy = yy.astype(np.float64) + 0.5
    crosses = []
    for i in range(4):
        ax, ay = polygon[i]
        bx, by = polygon[(i + 1) % 4]
        crosses.append((bx - ax) * (yy - ay) - (by - ay) * (xx - ax))
    cross = np.stack(crosses, axis=0)
    inside = np.all(cross >= -1e-6, axis=0) | np.all(cross <= 1e-6, axis=0)
    pixels = values[y0:y1, x0:x1][inside]
    if pixels.shape[0] < 64:
        raise ValueError(f"too few board pixels for luminance measurement ({pixels.shape[0]})")

    # This is a display-referred weighted luma measure, deliberately chosen to
    # correspond to what a human sees in the generated PNG/contact sheet.
    luma = (0.2126 * pixels[:, 0] + 0.7152 * pixels[:, 1] + 0.0722 * pixels[:, 2])
    return {
        "pixel_count": int(pixels.shape[0]),
        "mean_srgb_luma": float(np.mean(luma)),
        "p10_srgb_luma": float(np.percentile(luma, 10)),
        "median_srgb_luma": float(np.median(luma)),
        "p90_srgb_luma": float(np.percentile(luma, 90)),
        "near_black_fraction_lt_0_04": float(np.mean(luma < 0.04)),
        "near_white_fraction_gt_0_98": float(np.mean(luma > 0.98)),
    }


def light_scale_for_luma(current_median: float, target_median: float) -> float:
    """Estimate a multiplicative lighting correction for the next render.

    Blender's AgX transform makes display luma nonlinear in scene illumination,
    so a damped/clamped power-law step is used and remeasured after every render.
    The caller applies this as one common multiplier to all area-light energies
    and world strength, preserving their relative balance and shadow structure.
    """
    current = float(current_median)
    target = float(target_median)
    if not math.isfinite(current) or current <= 1e-5:
        return 4.0
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError("target_median must be finite and positive")
    ratio = target / current
    factor = ratio ** 1.8
    return float(min(4.0, max(0.25, factor)))
