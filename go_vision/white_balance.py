# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Adaptive board-surface white balance for Go-board state inference.

The estimator samples square patches at the centres of the board cells, avoiding
intersections and grid lines. It is a robust board-surface gray-world proxy,
not a physically verified measurement of the camera illuminant.
"""
from __future__ import annotations

from typing import Any

import numpy as np


# A wood surface is not a neutral reference card. Bound the channel ratio so
# strong orange/red material colour cannot be mistaken for an equally strong
# illuminant cast. The ratio is measured after geometric-mean normalization.
MAX_CHANNEL_GAIN_RATIO = 1.35

# Deep shadows have lower signal-to-noise ratio and are especially vulnerable
# to blue-channel amplification. Fade the correction smoothly with linear-light
# Rec.709 luminance rather than applying full gains to near-black pixels.
SHADOW_LUMINANCE_FLOOR = 0.03
SHADOW_LUMINANCE_FULL = 0.20


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    x = np.asarray(rgb, dtype=np.float64)
    if x.max(initial=0.0) > 1.0:
        x = x / 255.0
    return np.where(x <= 0.04045, x / 12.92,
                    ((x + 0.055) / 1.055) ** 2.4).astype(np.float64)


def linear_to_srgb(rgb_linear: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(rgb_linear, dtype=np.float64), 0.0, 1.0)
    encoded = np.where(x <= 0.0031308, 12.92 * x,
                       1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    # Match JavaScript Math.round used by the static-browser implementation.
    # Values are non-negative after clipping, so floor(x + 0.5) is identical.
    return np.clip(np.floor(encoded * 255.0 + 0.5), 0, 255).astype(np.uint8)


def cct_to_xy(kelvin: int | float) -> tuple[float, float]:
    """Approximate Planckian-locus xy chromaticity for 3500–7000 K."""
    t = float(kelvin)
    if not 3500.0 <= t <= 7000.0:
        raise ValueError("Target white-balance temperature must be between 3500 K and 7000 K")
    x = (-4.6070e9 / (t ** 3) + 2.9678e6 / (t ** 2)
         + 0.09911e3 / t + 0.244063)
    if t >= 4000.0:
        y = -3.0 * x * x + 2.87 * x - 0.275
    else:
        y = -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683
    if y <= 0 or x <= 0 or x + y >= 1:
        raise ValueError(f"Invalid Planckian chromaticity for {kelvin} K: {(x, y)}")
    return float(x), float(y)


def cct_to_linear_srgb_white(kelvin: int | float) -> np.ndarray:
    """Return a normalized linear-sRGB representation of a target white point."""
    x, y = cct_to_xy(kelvin)
    xyz = np.asarray([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)
    xyz_to_rgb = np.asarray([
        [3.2406, -1.5372, -0.4986],
        [-0.9689, 1.8758, 0.0415],
        [0.0557, -0.2040, 1.0570],
    ], dtype=np.float64)
    rgb = xyz_to_rgb @ xyz
    if not np.isfinite(rgb).all() or np.any(rgb <= 0):
        raise ValueError(f"Target {kelvin} K is outside the positive linear-sRGB white-point range")
    rgb /= np.exp(np.mean(np.log(rgb)))
    return rgb.astype(np.float64)


def make_board_surface_sample_mask(
    shape: tuple[int, ...], board_size: int, grid_first: float, grid_last: float,
    half_width_fraction: float = 0.16,
) -> np.ndarray:
    """Select square cell-interior patches, avoiding grid lines and stones."""
    height, width = int(shape[0]), int(shape[1])
    n = int(board_size)
    if n not in (9, 13, 19):
        raise ValueError(f"Unsupported board size for white-balance sampling: {n}")
    first, last = float(grid_first), float(grid_last)
    fraction = float(half_width_fraction)
    if not np.isfinite([first, last, fraction]).all() or last <= first or not 0.0 < fraction < 0.5:
        raise ValueError("White-balance grid bounds and patch width must be finite and increasing")
    pitch = (last - first) / float(n - 1)
    # Use half-up rounding to match JavaScript Math.round exactly.
    radius = max(2, int(np.floor(pitch * fraction + 0.5)))
    mask = np.zeros((height, width), dtype=np.uint8)
    for r in range(n - 1):
        cy = first + (r + 0.5) * pitch
        center_y = int(np.floor(cy + 0.5))
        for c in range(n - 1):
            cx = first + (c + 0.5) * pitch
            center_x = int(np.floor(cx + 0.5))
            x0, x1 = max(0, center_x - radius), min(width, center_x + radius + 1)
            y0, y1 = max(0, center_y - radius), min(height, center_y + radius + 1)
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 255
    if int(np.count_nonzero(mask)) < 256:
        raise ValueError("Too few board-surface pixels for a stable automatic white-balance estimate")
    return mask


def estimate_board_illuminant_proxy(rectified_rgb: np.ndarray,
                                    sample_mask: np.ndarray) -> dict[str, Any]:
    """Estimate a robust board-surface neutral point using a trimmed gray-world proxy."""
    image = np.asarray(rectified_rgb, dtype=np.uint8)
    mask = np.asarray(sample_mask) > 0
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[:2] != mask.shape:
        raise ValueError("Expected an RGB HxWx3 image and a matching white-balance sample mask")
    samples = srgb_to_linear(image[mask])
    if samples.shape[0] < 256:
        raise ValueError(f"Insufficient white-balance samples: {samples.shape[0]}")
    # Keep the scalar operation order identical to the browser implementation.
    luminance = (samples[:, 0] * 0.2126 + samples[:, 1] * 0.7152
                 + samples[:, 2] * 0.0722)
    lo, hi = np.percentile(luminance, [10.0, 90.0])
    trimmed = samples[(luminance >= lo) & (luminance <= hi)]
    if trimmed.shape[0] < 128:
        trimmed = samples
    channel_median = np.median(trimmed, axis=0).astype(np.float64)
    neutral_level = float(np.exp(np.mean(np.log(np.maximum(channel_median, 1e-6)))))
    source_white = channel_median / max(neutral_level, 1e-8)
    xyz_from_rgb = np.asarray([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float64)
    xyz = xyz_from_rgb @ channel_median
    xy_sum = float(xyz.sum())
    xy = [float(xyz[0] / xy_sum), float(xyz[1] / xy_sum)] if xy_sum > 0 else [None, None]
    return {
        "estimator": "trimmed gray-world proxy from inter-intersection board-surface patches",
        "sample_pixels": int(samples.shape[0]),
        "trimmed_sample_pixels": int(trimmed.shape[0]),
        "source_surface_median_linear_rgb": channel_median.tolist(),
        "source_surface_white_normalized_rgb": source_white.tolist(),
        "source_surface_xy_chromaticity": xy,
        "source_surface_median_encoded_rgb_0_255": linear_to_srgb(channel_median.reshape(1, 1, 3))[0, 0].tolist(),
        "important_limitation": (
            "This is an image-based board-surface gray-world proxy, not a true camera-illuminant measurement. "
            "Without a neutral gray/color reference, board material color and illumination cannot be perfectly separated."),
    }


def _unbounded_adaptive_wb_gains(
    illuminant_proxy: dict[str, Any], target_kelvin: int | float,
) -> np.ndarray:
    """Calculate the raw diagonal adaptation before material-protection limits."""
    source = np.asarray(illuminant_proxy["source_surface_white_normalized_rgb"], dtype=np.float64)
    target = cct_to_linear_srgb_white(target_kelvin).astype(np.float64)
    if source.shape != (3,) or np.any(source <= 0) or not np.isfinite(source).all():
        raise ValueError(f"Invalid estimated source white point: {source}")
    gains = target / source
    # Keep average log luminance unchanged: this changes chromaticity, not exposure.
    gains /= np.exp(np.mean(np.log(np.maximum(gains, 1e-8))))
    if not np.isfinite(gains).all() or np.any(gains <= 0):
        raise ValueError(f"Invalid adaptive white-balance gains for {target_kelvin} K: {gains}")
    return gains.astype(np.float64)


def limit_wb_gain_ratio(
    gains: np.ndarray, max_channel_gain_ratio: float = MAX_CHANNEL_GAIN_RATIO,
) -> tuple[np.ndarray, float, float]:
    """Partially adapt in log space so max(gain)/min(gain) has a hard ceiling.

    A board's wood colour and the illuminant are not identifiable separately
    from a single uncalibrated image. This cap prevents strongly red/orange
    material from inducing an extreme blue correction.

    Returns (bounded_gains, applied_fraction, original_gain_ratio).
    """
    g = np.asarray(gains, dtype=np.float64).reshape(-1)
    limit = float(max_channel_gain_ratio)
    if (g.shape != (3,) or not np.isfinite(g).all() or np.any(g <= 0)
            or not np.isfinite(limit) or limit < 1.0):
        raise ValueError("Expected three positive finite gains and a finite gain-ratio limit >= 1")
    log_g = np.log(g)
    log_g -= float(np.mean(log_g))
    spread = float(np.max(log_g) - np.min(log_g))
    original_ratio = float(np.exp(spread))
    fraction = 1.0 if spread <= 1e-12 else min(1.0, float(np.log(limit)) / spread)
    bounded_log_g = log_g * fraction
    bounded_log_g -= float(np.mean(bounded_log_g))
    bounded = np.exp(bounded_log_g)
    return bounded.astype(np.float64), float(fraction), original_ratio


def adaptive_wb_gains(illuminant_proxy: dict[str, Any], target_kelvin: int | float) -> np.ndarray:
    """Return a material-protected, exposure-neutral set of linear RGB gains."""
    raw = _unbounded_adaptive_wb_gains(illuminant_proxy, target_kelvin)
    bounded, _fraction, _ratio = limit_wb_gain_ratio(raw)
    return bounded


def _shadow_correction_strength(linear_rgb: np.ndarray) -> np.ndarray:
    """Smooth 0→1 WB strength from deep shadows to midtones/highlights."""
    luminance = (linear_rgb[..., 0] * 0.2126 + linear_rgb[..., 1] * 0.7152
                 + linear_rgb[..., 2] * 0.0722)
    t = np.clip(
        (luminance - SHADOW_LUMINANCE_FLOOR)
        / (SHADOW_LUMINANCE_FULL - SHADOW_LUMINANCE_FLOOR),
        0.0, 1.0,
    )
    return t * t * (3.0 - 2.0 * t)


def apply_linear_rgb_gains(rgb: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """Apply bounded linear-light RGB gains, fading the correction in shadows.

    The per-pixel blend is performed in log-gain space. This preserves positive
    gains and geometric-mean exposure neutrality while avoiding strong chroma
    amplification in low-signal shadow pixels.
    """
    image = np.asarray(rgb, dtype=np.uint8)
    g = np.asarray(gains, dtype=np.float64).reshape(1, 1, 3)
    if image.ndim != 3 or image.shape[2] != 3 or not np.isfinite(g).all() or np.any(g <= 0):
        raise ValueError("Expected RGB uint8 image and three positive finite white-balance gains")
    if np.allclose(g.reshape(3), 1.0, rtol=0.0, atol=0.0):
        return image.copy()
    linear = srgb_to_linear(image)
    strength = _shadow_correction_strength(linear)[..., None]
    log_gains = np.log(g)
    effective_gains = np.exp(strength * log_gains)
    return linear_to_srgb(linear * effective_gains)


def adaptive_white_balance_rgb(
    rectified_rgb: np.ndarray, board_size: int, grid_first: float, grid_last: float,
    target_kelvin: int | float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate from unadjusted Production-A pixels and apply one target correction."""
    try:
        numeric_target = float(target_kelvin)
    except (TypeError, ValueError) as exc:
        raise ValueError("Target white-balance temperature must be 0 or an integer from 3500 to 7000 K") from exc
    if not np.isfinite(numeric_target) or not numeric_target.is_integer():
        raise ValueError("Target white-balance temperature must be 0 or an integer from 3500 to 7000 K")
    target = int(numeric_target)
    if target == 0:
        return np.asarray(rectified_rgb, dtype=np.uint8).copy(), {
            "enabled": False, "target_temperature_kelvin": 0,
            "linear_srgb_gains": [1.0, 1.0, 1.0],
            "note": "White-balance correction disabled; source rectification is unchanged.",
        }
    mask = make_board_surface_sample_mask(rectified_rgb.shape, board_size, grid_first, grid_last)
    estimate = estimate_board_illuminant_proxy(rectified_rgb, mask)
    raw_gains = _unbounded_adaptive_wb_gains(estimate, target)
    gains, applied_fraction, estimated_ratio = limit_wb_gain_ratio(raw_gains)
    corrected = apply_linear_rgb_gains(rectified_rgb, gains)
    applied_ratio = float(np.max(gains) / np.min(gains))
    return corrected, {
        "enabled": True,
        "target_temperature_kelvin": target,
        # Existing field now reports the gains actually applied at full strength
        # (midtones/highlights); per-pixel shadow protection attenuates these.
        "linear_srgb_gains": [float(x) for x in gains],
        "estimated_unbounded_linear_srgb_gains": [float(x) for x in raw_gains],
        "estimated_channel_gain_ratio": estimated_ratio,
        "applied_channel_gain_ratio": applied_ratio,
        "maximum_channel_gain_ratio": MAX_CHANNEL_GAIN_RATIO,
        "gain_cap_applied": bool(applied_fraction < 1.0 - 1e-12),
        "gain_adaptation_fraction": applied_fraction,
        "shadow_protection": {
            "enabled": True,
            "luminance": "linear-sRGB Rec.709",
            "no_correction_at_or_below": SHADOW_LUMINANCE_FLOOR,
            "full_correction_at_or_above": SHADOW_LUMINANCE_FULL,
            "transition": "smoothstep",
        },
        "sample_mask_pixels": int(np.count_nonzero(mask)),
        "estimate": estimate,
        "algorithm": (
            "trimmed board-surface gray-world proxy → Planckian-locus target white point "
            "→ bounded partial linear-sRGB adaptation (max channel-gain ratio 1.35) "
            "→ smooth shadow protection"
        ),
    }
