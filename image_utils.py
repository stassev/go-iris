# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Small RGB image helpers shared by dataset preparation and inference."""
from __future__ import annotations

import cv2
import numpy as np


def estimate_border_color_rgb(image: np.ndarray, band_fraction: float = 0.025) -> tuple[int, int, int]:
    """Robustly estimate a scene/background color from a thin image perimeter."""
    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (H, W, 3)")
    h, w = rgb.shape[:2]
    if h < 2 or w < 2:
        raise ValueError("Image is too small to estimate a perimeter color")
    band = max(2, int(round(min(h, w) * band_fraction)))
    samples = np.concatenate((
        rgb[:band].reshape(-1, 3), rgb[-band:].reshape(-1, 3),
        rgb[:, :band].reshape(-1, 3), rgb[:, -band:].reshape(-1, 3),
    ), axis=0)
    color = np.median(samples, axis=0)
    return tuple(int(np.clip(round(float(v)), 0, 255)) for v in color)


def remap_rgb_no_reflection(image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray,
                            interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Remap using a constant background fill, never mirrored image content.

    This helper never reflects image pixels. For detector-facing camera images,
    use the known projected grid and physical board corners to crop away the
    outer invalid warp frame after remapping; a fitted synthetic background can
    itself look artificial on strong gradients. The stone-state path rectifies
    the full degraded source frame separately.
    """
    border = estimate_border_color_rgb(image)
    return cv2.remap(image, map_x, map_y, interpolation=interpolation,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def _fit_background_surface(rgb: np.ndarray, sample_step: int = 5):
    """Fit a smooth quadratic RGB surface to the outer background band.

    The renderer guarantees that the grid is inset from the frame, so the outer
    few percent are scene background rather than stones. A quadratic surface is
    used only to extend that background beyond the finite rendered frame; it is
    not used to alter the board or estimate illumination inside the board.
    """
    image = np.asarray(rgb, dtype=np.float32)
    h, w = image.shape[:2]
    yy, xx = np.mgrid[0:h:sample_step, 0:w:sample_step]
    sampled = image[::sample_step, ::sample_step]
    band = max(4.0, min(h, w) * 0.045)
    dist = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))
    mask = dist <= band
    x = (xx[mask].astype(np.float64) - (w - 1) / 2.0) / (0.5 * max(w, h))
    y = (yy[mask].astype(np.float64) - (h - 1) / 2.0) / (0.5 * max(w, h))
    A = np.column_stack((np.ones_like(x), x, y, x*x, x*y, y*y))
    values = sampled[mask].astype(np.float64)
    coefficients = []
    for channel in range(3):
        target = values[:, channel]
        weights = np.ones_like(target)
        coef = np.zeros(A.shape[1], dtype=np.float64)
        for _ in range(3):
            sw = np.sqrt(weights)
            coef, *_ = np.linalg.lstsq(A * sw[:, None], target * sw, rcond=None)
            residual = target - A @ coef
            scale = max(1.0, 1.4826 * float(np.median(np.abs(residual - np.median(residual)))))
            cutoff = 1.5 * scale
            weights = np.minimum(1.0, cutoff / np.maximum(np.abs(residual), 1e-6))
        coefficients.append(coef)
    return np.asarray(coefficients, dtype=np.float64)


def _evaluate_background_surface(coefficients: np.ndarray, x: np.ndarray, y: np.ndarray,
                                 width: int, height: int) -> np.ndarray:
    scale = 0.5 * max(width, height)
    xn = (x.astype(np.float64) - (width - 1) / 2.0) / scale
    yn = (y.astype(np.float64) - (height - 1) / 2.0) / scale
    design = np.stack((np.ones_like(xn), xn, yn, xn*xn, xn*yn, yn*yn), axis=-1)
    values = design @ coefficients.T
    return np.clip(values, 0.0, 255.0).astype(np.float32)


def remap_rgb_with_background_extrapolation(
    image: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    interpolation: int = cv2.INTER_LINEAR,
    feather_fraction: float = 0.10,
) -> np.ndarray:
    """Apply a remap without reflected-board copies or hard pillow-shaped borders.

    Brown-Conrady barrel distortion maps output edge pixels to source positions
    outside the finite render. Filling those pixels with one constant color makes
    the curved valid-image boundary extremely conspicuous; reflecting the image
    can instead mirror the board. This helper extends only the perimeter's smooth
    background with a fitted low-frequency surface, feathers the original outer background band
    into that surface over 10% of the shorter image dimension with a smoothstep blend, and remaps from
    the resulting overscan canvas. The board grid is kept at least 16% inside
    the frame, so this feather band remains outside all grid intersections.

    The centre of the image and all image/label geometry remain unchanged. This
    is appropriate because the renderer keeps all grid intersections well away
    from the outer perimeter. It does not invent or mirror any stones.
    """
    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB input with shape (H, W, 3)")
    h, w = rgb.shape[:2]
    mx = np.asarray(map_x, dtype=np.float32)
    my = np.asarray(map_y, dtype=np.float32)
    if mx.shape != my.shape:
        raise ValueError("map_x and map_y must have matching shapes")
    if not np.isfinite(mx).all() or not np.isfinite(my).all():
        raise ValueError("Remap coordinates must be finite")
    # Add enough overscan for every requested source coordinate, plus interpolation
    # support. The outer padded region is synthesized background, never reflected
    # input pixels. This is dynamic for small warps and strong wide-angle profiles.
    pad_x = int(np.ceil(max(0.0, -float(mx.min()), float(mx.max()) - (w - 1)))) + 4
    pad_y = int(np.ceil(max(0.0, -float(my.min()), float(my.max()) - (h - 1)))) + 4
    if pad_x == 4 and pad_y == 4 and float(mx.min()) >= 0 and float(my.min()) >= 0 and float(mx.max()) <= w - 1 and float(my.max()) <= h - 1:
        return cv2.remap(rgb, mx, my, interpolation=interpolation,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=estimate_border_color_rgb(rgb))

    coefficients = _fit_background_surface(rgb)
    xcoords = np.arange(-pad_x, w + pad_x, dtype=np.float32)
    ycoords = np.arange(-pad_y, h + pad_y, dtype=np.float32)
    gx, gy = np.meshgrid(xcoords, ycoords)
    background = _evaluate_background_surface(coefficients, gx, gy, w, h)
    padded = np.clip(background, 0.0, 255.0).astype(np.uint8)

    # Feather just the outer background band. The grid has at least a 16% inset,
    # so this cannot change any stones or board-grid intersections.
    yy, xx = np.mgrid[0:h, 0:w]
    edge_distance = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)).astype(np.float32)
    feather = max(3.0, min(h, w) * float(feather_fraction))
    blend = np.clip(1.0 - edge_distance / feather, 0.0, 1.0)
    # Smoothstep has zero slope at both ends, avoiding a visible ring where the
    # extrapolated background blend begins/ends after nonlinear remapping.
    blend = blend * blend * (3.0 - 2.0 * blend)
    alpha = blend[..., None]
    original_float = rgb.astype(np.float32)
    background_center = background[pad_y:pad_y+h, pad_x:pad_x+w]
    blended = np.clip(original_float * (1.0-alpha) + background_center * alpha, 0, 255).astype(np.uint8)
    padded[pad_y:pad_y+h, pad_x:pad_x+w] = blended

    sampled_x = mx + float(pad_x)
    sampled_y = my + float(pad_y)
    border = estimate_border_color_rgb(padded)
    return cv2.remap(padded, sampled_x, sampled_y, interpolation=interpolation,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def warp_perspective_rgb_no_reflection(image: np.ndarray, matrix: np.ndarray,
                                       output_size: tuple[int, int],
                                       interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Warp an RGB image, filling out-of-frame pixels instead of mirroring boards."""
    border = estimate_border_color_rgb(image)
    return cv2.warpPerspective(image, matrix, output_size, flags=interpolation,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=border)
