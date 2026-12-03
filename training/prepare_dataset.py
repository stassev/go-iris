#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Apply camera/lens degradation, perspective-normalize renders, and split data."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

from image_utils import remap_rgb_no_reflection, warp_perspective_rgb_no_reflection
from roi_blur import blur_outside_board_roi, _convex_polygon_feather_alpha, _is_strictly_convex_quad
from go_vision.framing import (DEFAULT_BORDER_CELLS, RECTIFIED_SIZE, rectified_grid_geometry)

OUT_SIZE = RECTIFIED_SIZE
SUPPORTED_SIZES = (9, 13, 19)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/prepared"))
    p.add_argument("--seed", type=int, default=77123)
    p.add_argument("--size", type=int, choices=SUPPORTED_SIZES, default=None,
                   help="Filter to one board size. Required if the raw folder mixes 9x9, 13x13 and 19x19.")
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--test-fraction", type=float, default=0.10)
    p.add_argument("--all-test-split", action="store_true",
                   help="Put every input image in the test split (for a separate challenge set that must never enter training)")
    p.add_argument("--state-border-cells", type=float, default=DEFAULT_BORDER_CELLS,
                   help="State-image margin on EACH side of the outer grid intersections, measured in grid-cell units (default: 2.75 cells per side; 5.5 extra cells total). Grid-detector images/labels remain unchanged.")
    p.add_argument("--grid-crop-margin", type=float, default=0.10,
                   help="Fraction of grid span added around the board/grid bounding box in crop mode (default 0.10).")
    p.add_argument("--grid-roi-mode", choices=("blur-outside", "crop", "full-frame"), default="blur-outside",
                   help="Grid-detector framing: blur outside the board, crop around it, or retain the full camera-degraded frame without ROI blur/crop (for shared production-ROI source preparation).")
    p.add_argument("--split-map", type=Path, default=None,
                   help="Optional JSON object mapping every raw image stem to exactly one of train/val/test. Preserves an existing prepared dataset's split membership.")
    p.add_argument("--limit-images", type=int, default=None,
                   help="Prepare only the first N raw images in sorted filename order; useful for quick QA before processing thousands.")
    p.add_argument("--blur-sigma-min", type=float, default=0.30)
    p.add_argument("--blur-sigma-max", type=float, default=0.85)
    p.add_argument("--no-camera-effects", action="store_true",
                   help="Skip synthetic lens/vignette/illumination effects (not recommended)")
    p.add_argument("--no-keep-perspective", dest="keep_perspective", action="store_false", default=True,
                   help="Do not keep degraded perspective JPGs in each split")
    p.add_argument("--grid-only", action="store_true",
                   help="Prepare unrectified grid images/metadata plus source state/occlusion labels; skip state rectification and intentional state blur")
    p.add_argument("--resume", action="store_true",
                   help="Resume the identical preparation, reusing complete samples and installing only missing artifacts")
    return p.parse_args()


def distort_points(points, width, height, k1, k2, p1, p2):
    """Forward Brown-Conrady distortion in normalized image coordinates."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2).copy()
    scale = 0.5 * max(width, height)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    x = (pts[:, 0] - cx) / scale
    y = (pts[:, 1] - cy) / scale
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    out = np.stack((xd * scale + cx, yd * scale + cy), axis=1)
    return out.astype(np.float32)


def inverse_distortion_maps(width, height, k1, k2, p1, p2):
    """Create output-to-input maps for cv2.remap, iteratively inverting distortion."""
    scale = 0.5 * max(width, height)
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    gx, gy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    xd = (gx - cx) / scale
    yd = (gy - cy) / scale
    x = xd.copy(); y = yd.copy()
    for _ in range(12):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        safe = np.where(np.abs(radial) < 0.2, 0.2, radial)
        x = (xd - dx) / safe
        y = (yd - dy) / safe
    map_x = (x * scale + cx).astype(np.float32)
    map_y = (y * scale + cy).astype(np.float32)
    return map_x, map_y


def apply_lens_distortion_rgb(image_rgb: np.ndarray, k1: float, k2: float,
                              p1: float, p2: float) -> np.ndarray:
    """Apply Brown-Conrady lens distortion without mirroring out-of-frame pixels.

    The map is output-to-input as required by ``cv2.remap``. Strong barrel
    distortion can ask for source samples beyond the finite render, so those
    pixels get a non-reflecting perimeter-color fill. The detector-facing image
    is then cropped around the known projected board/grid, discarding this
    synthetic outer-frame fill. State rectification samples the board interior.
    """
    h, w = image_rgb.shape[:2]
    map_x, map_y = inverse_distortion_maps(w, h, k1, k2, p1, p2)
    # The grid-detector view is cropped tightly around the board immediately after
    # this transform. Constant-fill out-of-frame pixels are therefore discarded,
    # avoiding expensive synthetic background extrapolation and its residual edge
    # shapes. The physical board/grid itself is protected by the safe-frame check.
    return remap_rgb_no_reflection(image_rgb, map_x, map_y, interpolation=cv2.INTER_LINEAR)


def undistort_image_rgb(image_rgb: np.ndarray, k1: float, k2: float,
                        p1: float, p2: float) -> np.ndarray:
    """Undo the known synthetic lens model before rectifying the board plane.

    OpenCV remap maps output pixels back into the input. For each ideal/undistorted
    output coordinate we therefore apply the *forward* Brown-Conrady model to find
    where that pixel came from in the distorted source image. This is essential:
    a four-corner homography alone cannot straighten curved interior grid lines.
    """
    h, w = image_rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ideal = np.column_stack((xx.reshape(-1), yy.reshape(-1)))
    source_distorted = distort_points(ideal, w, h, k1, k2, p1, p2)
    map_x = source_distorted[:, 0].reshape(h, w).astype(np.float32)
    map_y = source_distorted[:, 1].reshape(h, w).astype(np.float32)
    # Rectified state images sample only the board interior. Out-of-frame fill is
    # irrelevant there; use the fast non-reflecting remap instead of fitting a
    # synthetic background surface for every full-resolution image.
    return remap_rgb_no_reflection(image_rgb, map_x, map_y, interpolation=cv2.INTER_LINEAR)


def srgb_to_linear(image):
    image = np.clip(image, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(image <= 0.04045, image / 12.92,
                    ((image + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(image):
    image = np.clip(image, 0.0, 1.0).astype(np.float32, copy=False)
    return np.where(image <= 0.0031308, 12.92 * image,
                    1.055 * np.power(image, 1.0 / 2.4) - 0.055).astype(np.float32)


def add_sensor_noise(image, rng, exposure_class="normal"):
    """Add shot/read/dark/chroma noise after exposure, with worse settings more common in low light.

    Input/output are display-encoded RGB floats in [0,1]. This is an augmentation
    model rather than calibrated RAW simulation. Photon-dependent shot noise
    preserves a brightness-dependent noise distribution rather than uniform
    Gaussian speckle.
    """
    low_light = exposure_class in {
        "dim_indoor", "quite_dim_but_usable", "very_dim_but_visible",
        "mild_underexposed",
    }
    quality_u = rng.random()
    if low_light:
        if quality_u < 0.12:
            full_well = float(rng.uniform(900.0, 1800.0))
            camera_class = "small_sensor_low_light_tail"
        elif quality_u < 0.62:
            full_well = float(rng.uniform(1800.0, 6500.0))
            camera_class = "consumer_camera"
        else:
            full_well = float(rng.uniform(6500.0, 18000.0))
            camera_class = "cleaner_sensor"
    elif quality_u < 0.05:
        full_well = float(rng.uniform(900.0, 1800.0))
        camera_class = "small_sensor_low_light_tail"
    elif quality_u < 0.42:
        full_well = float(rng.uniform(1800.0, 6500.0))
        camera_class = "consumer_camera"
    else:
        full_well = float(rng.uniform(6500.0, 18000.0))
        camera_class = "cleaner_sensor"
    read_noise_e = float(rng.uniform(0.8, 5.0 if full_well < 2500 else 3.8))
    if low_light:
        read_noise_e *= float(rng.uniform(1.05, 1.35))
    dark_current_e = float(rng.uniform(0.0, 1.8 if full_well < 2500 else 0.8))
    linear = srgb_to_linear(np.clip(image, 0.0, 1.0))
    expected_e = np.maximum(linear * full_well, 0.0)
    # Exact Poisson shot noise preserves the asymmetry and brightness dependence
    # at low photon counts; 3-channel arrays remain manageable on CPU.
    photons = rng.poisson(expected_e).astype(np.float32) / full_well
    if dark_current_e > 0:
        dark = rng.poisson(dark_current_e, size=expected_e.shape).astype(np.float32) / full_well
    else:
        dark = 0.0
    read = rng.normal(0.0, read_noise_e / full_well, size=expected_e.shape).astype(np.float32)
    noisy_linear = np.clip(photons + dark + read, 0.0, 1.0)
    noisy = linear_to_srgb(noisy_linear)

    # Additional weak chroma noise and row/column banding mimic inexpensive
    # small-sensor electronics, especially in underexposed regions.
    chroma_sigma_dn = float(rng.uniform(0.15, 1.8 if full_well < 2500 else 1.1))
    noisy += rng.normal(0.0, chroma_sigma_dn / 255.0, size=noisy.shape).astype(np.float32)
    h, w = noisy.shape[:2]
    row_sigma_dn = float(rng.uniform(0.0, 0.65))
    col_sigma_dn = float(rng.uniform(0.0, 0.45))
    if row_sigma_dn:
        noisy += rng.normal(0, row_sigma_dn / 255.0, size=(h, 1, 1)).astype(np.float32)
    if col_sigma_dn:
        noisy += rng.normal(0, col_sigma_dn / 255.0, size=(1, w, 1)).astype(np.float32)
    params = {
        "sensor_class": camera_class,
        "full_well_electrons": full_well,
        "read_noise_electrons": read_noise_e,
        "dark_current_electrons_mean": dark_current_e,
        "chroma_noise_sigma_dn": chroma_sigma_dn,
        "row_noise_sigma_dn": row_sigma_dn,
        "column_noise_sigma_dn": col_sigma_dn,
        "sensor_noise_model": "poisson_shot_plus_read_dark_chroma_row_column",
    }
    return np.clip(noisy, 0.0, 1.0), params


def choose_camera_exposure(rng, render_exposure_ev=None, profile="normal"):
    """Choose a total-exposure target and return only the post-processing EV.

    Baseline/legacy ``normal`` images retain the exact five-bin post-camera target
    distribution used before targeted profiles were introduced. This matters
    because post exposure, like Blender scene EV, is part of the training-data
    distribution. Targeted profiles use a brighter post-only distribution; their
    deliberately dark raw scene EV is never brightened. In every case, the post
    stage never brightens the raw image or pushes the combined nominal EV below
    -2.5. The returned EV is only the additional post-processing adjustment.
    """
    u = float(rng.random())
    if profile == "normal":
        # Preserve the v19.7 baseline distribution exactly.
        if u < 0.12:
            target_ev = float(rng.uniform(-0.12, 0.0))
        elif u < 0.36:
            target_ev = float(rng.uniform(-0.80, -0.30))
        elif u < 0.62:
            target_ev = float(rng.uniform(-1.35, -0.80))
        elif u < 0.86:
            target_ev = float(rng.uniform(-2.00, -1.35))
        else:
            target_ev = float(rng.uniform(-2.50, -2.00))
    else:
        # Newer targeted profiles retain a small bright/mild post-exposure tail;
        # the low raw scene EV for dim profiles is preserved by the no-brighten rule.
        if u < 0.60:
            target_ev = float(rng.uniform(-0.18, 0.0))
        elif u < 0.86:
            target_ev = float(rng.uniform(-0.48, -0.18))
        elif u < 0.97:
            target_ev = float(rng.uniform(-0.82, -0.48))
        else:
            target_ev = float(rng.uniform(-1.15, -0.82))
    render_ev = float(render_exposure_ev) if render_exposure_ev is not None else 0.0
    applied_ev = min(0.0, target_ev - render_ev)
    effective_ev = render_ev + applied_ev
    if effective_ev >= -0.30:
        exposure_class = "near_normal_dim"
    elif effective_ev >= -0.80:
        exposure_class = "mild_underexposed"
    elif effective_ev >= -1.35:
        exposure_class = "dim_indoor"
    elif effective_ev >= -2.00:
        exposure_class = "quite_dim_but_usable"
    else:
        exposure_class = "very_dim_but_visible"
    return float(applied_ev), exposure_class


def choose_lens_distortion(rng):
    """Sample Brown-Conrady distortion with a deliberately visible wide-angle tail.

    Coefficients use coordinates normalized by half the longer image dimension.
    The wide-angle tail reaches about 34% radial compression at an edge midpoint
    and roughly 44% near a corner for the strongest profile, while remaining
    monotonic/invertible across supported frame aspect ratios.
    """
    u = float(rng.random())
    if u < 0.06:
        profile = "minimal"
        k1 = float(rng.uniform(-0.008, 0.008))
        k2 = float(rng.uniform(-0.0015, 0.0015))
        p1 = float(rng.uniform(-0.00035, 0.00035))
        p2 = float(rng.uniform(-0.00035, 0.00035))
    elif u < 0.20:
        profile = "mild_barrel"
        k1 = float(rng.uniform(-0.050, -0.012))
        k2 = float(rng.uniform(-0.005, 0.008))
        p1 = float(rng.uniform(-0.0010, 0.0010))
        p2 = float(rng.uniform(-0.0010, 0.0010))
    elif u < 0.38:
        profile = "moderate_barrel"
        k1 = float(rng.uniform(-0.120, -0.050))
        k2 = float(rng.uniform(-0.010, 0.030))
        p1 = float(rng.uniform(-0.0015, 0.0015))
        p2 = float(rng.uniform(-0.0015, 0.0015))
    elif u < 0.62:
        profile = "strong_barrel"
        k1 = float(rng.uniform(-0.250, -0.140))
        k2 = float(rng.uniform(0.025, 0.080))
        p1 = float(rng.uniform(-0.0020, 0.0020))
        p2 = float(rng.uniform(-0.0020, 0.0020))
    elif u < 0.74:
        profile = "mild_pincushion"
        k1 = float(rng.uniform(0.003, 0.030))
        k2 = float(rng.uniform(-0.002, 0.004))
        p1 = float(rng.uniform(-0.0008, 0.0008))
        p2 = float(rng.uniform(-0.0008, 0.0008))
    else:
        profile = "wide_angle_tail"
        k1 = float(rng.uniform(-0.430, -0.340))
        k2 = float(rng.uniform(0.095, 0.135))
        p1 = float(rng.uniform(-0.0030, 0.0030))
        p2 = float(rng.uniform(-0.0030, 0.0030))
    return profile, k1, k2, p1, p2


def degrade_image(rgb, rng, no_camera_effects=False, render_lighting_profile=None,
                  render_exposure_ev=None, render_profile="normal"):
    """Randomize lens, exposure, illumination, optical blur, and sensor effects."""
    h, w = rgb.shape[:2]
    params = {
        "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
        "vignette_strength": 0.0, "exposure_ev": 0.0, "exposure_class": "normal",
        "gradient_x": 0.0, "gradient_y": 0.0,
        "spot_gain": 0.0, "spot_x": 0.0, "spot_y": 0.0, "spot_sigma": 0.4,
        "scene_lighting_profile": "unknown",
        "illumination_augmentation_profile": "none",
        "gamma": 1.0, "white_balance": [1.0, 1.0, 1.0],
        "motion_blur": False, "motion_blur_length": 0, "motion_blur_type": "none", "jpeg_quality": 95,
        "effective_resolution_scale": 1.0, "lens_profile": "none",
        "sensor_class": "none", "full_well_electrons": None,
        "read_noise_electrons": None, "dark_current_electrons_mean": None,
        "chroma_noise_sigma_dn": 0.0, "row_noise_sigma_dn": 0.0,
        "column_noise_sigma_dn": 0.0, "optical_blur_sigma_px": 0.0,
        "isp_sharpening_applied": False, "isp_sharpening_amount": 0.0,
        "isp_sharpening_sigma_px": 0.0,
        "radial_vignette_k1": 0.0, "radial_vignette_k2": 0.0,
    }
    image = rgb.astype(np.float32) / 255.0
    if render_lighting_profile not in (None, "diffuse_gradient", "mixed_specular", "strong_shadow"):
        render_lighting_profile = None
    if render_lighting_profile is None:
        # Compatibility for direct callers and older raw metadata. Fresh v13 renders
        # carry an explicit scene profile, so diffuse renders stay diffuse end-to-end.
        render_lighting_profile = "diffuse_gradient" if rng.random() < 0.40 else "mixed_specular"
    params["scene_lighting_profile"] = render_lighting_profile
    if not no_camera_effects:
        # Vary effective sensor resolution while keeping the stored canvas dimensions
        # fixed. This simulates smaller sources rescaled to the same display size.
        resolution_u = rng.random()
        if resolution_u < 0.02:
            # Rare, plausible low-resolution capture resized by the application.
            resolution_scale = float(rng.uniform(0.78, 0.84))
        elif resolution_u < 0.12:
            resolution_scale = float(rng.uniform(0.84, 0.92))
        elif resolution_u < 0.40:
            resolution_scale = float(rng.uniform(0.92, 0.98))
        else:
            resolution_scale = 1.0
        params["effective_resolution_scale"] = resolution_scale
        if resolution_scale < 0.999:
            small_w = max(160, int(round(w * resolution_scale)))
            small_h = max(120, int(round(h * resolution_scale)))
            tiny = cv2.resize(np.clip(image * 255.0, 0, 255).astype(np.uint8),
                              (small_w, small_h), interpolation=cv2.INTER_AREA)
            back = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_LINEAR)
            image = back.astype(np.float32) / 255.0
        # Strong barrel profiles produce clearly visible wide-field bending, but
        # remain monotonic so synthetic labels are invertible rather than folded.
        (params["lens_profile"], params["k1"], params["k2"],
         params["p1"], params["p2"]) = choose_lens_distortion(rng)
        image = apply_lens_distortion_rgb(
            np.clip(image * 255.0, 0, 255).astype(np.uint8),
            params["k1"], params["k2"], params["p1"], params["p2"]
        ).astype(np.float32) / 255.0

        # Blender exposure has already been baked into the raw PNG. Choose an
        # overall target brightness and only darken further when the target is
        # darker than that raw render; do not compound two independent EV ranges.
        params["exposure_ev"], params["exposure_class"] = choose_camera_exposure(
            rng, render_exposure_ev=render_exposure_ev, profile=render_profile)
        effective_raw_ev = float(render_exposure_ev) if render_exposure_ev is not None else 0.0
        params["effective_exposure_ev"] = effective_raw_ev + params["exposure_ev"]
        params["gamma"] = float(rng.uniform(1.0, 1.035))
        params["white_balance"] = [float(rng.uniform(0.99, 1.005)) for _ in range(3)]
        # Exposure is applied in linear light rather than multiplying display
        # encoded sRGB values, which caused more clipping in bright wood/stone.
        linear_exposed = srgb_to_linear(np.clip(image, 0.0, 1.0)) * (2.0 ** params["exposure_ev"])
        image = linear_to_srgb(np.clip(linear_exposed, 0.0, 1.0))
        image = np.power(np.clip(image, 1e-5, 1.0), params["gamma"])
        image *= np.asarray(params["white_balance"], dtype=np.float32).reshape(1, 1, 3)

        # Synthetic low-frequency illumination gradients are a training augmentation,
        # not an inferred correction. They are applied to the image independently of
        # the labels, so clusters of stones cannot contaminate an estimated field.
        xx = (np.linspace(-1.0, 1.0, w, dtype=np.float32))[None, :]
        yy = (np.linspace(-1.0, 1.0, h, dtype=np.float32))[:, None]
        gx = float(rng.uniform(-0.025, 0.025)); gy = float(rng.uniform(-0.025, 0.025))
        params["gradient_x"], params["gradient_y"] = gx, gy
        gain = np.exp(gx * xx + gy * yy).astype(np.float32)
        # Diffuse-gradient scenes intentionally have no local spotlight/shadow
        # augmentation. The mixed-specular subset can add occasional gentle local
        # illumination variation; this is distinct from actual reflected light
        # spots generated by small Blender area lights.
        if render_lighting_profile == "diffuse_gradient":
            params["illumination_augmentation_profile"] = "diffuse_gradient_only"
        elif render_lighting_profile == "strong_shadow":
            params["illumination_augmentation_profile"] = "rendered_strong_shadow_no_extra_patch"
        else:
            params["illumination_augmentation_profile"] = "gradient_plus_rare_soft_patch"
            if rng.random() < 0.14:
                sx, sy = float(rng.uniform(-0.7, 0.7)), float(rng.uniform(-0.7, 0.7))
                ss = float(rng.uniform(0.40, 0.90))
                sg = float(rng.uniform(-0.045, 0.045))
                xn = xx; yn = yy
                spot = np.exp(-((xn - sx) ** 2 + (yn - sy) ** 2) / (2 * ss * ss))
                gain *= (1.0 + sg * spot).astype(np.float32)
                params.update({"spot_gain": sg, "spot_x": sx, "spot_y": sy, "spot_sigma": ss})
        gain = np.clip(gain, 0.90, 1.06)
        image *= gain[:, :, None]

        # Camera vignetting is independent from scene illumination.
        xn = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        yn = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        vignette = float(rng.beta(1.5, 3.2) * 0.12)
        vignette_k2 = float(rng.uniform(0.0, 0.02))
        cx_shift = float(rng.uniform(-0.08, 0.08))
        cy_shift = float(rng.uniform(-0.08, 0.08))
        params["vignette_strength"] = vignette
        params["radial_vignette_k1"] = vignette
        params["radial_vignette_k2"] = vignette_k2
        params["vignette_center_shift"] = [cx_shift, cy_shift]
        xn_v = xx - cx_shift
        yn_v = yy - cy_shift
        r2_v = (xn_v * xn_v + yn_v * yn_v) * 0.5
        vignette_gain = np.clip(1.0 - vignette * r2_v - vignette_k2 * r2_v * r2_v, 0.91, 1.0)
        # Mild per-channel lens shading differences are common on small cameras.
        channel_shading = np.asarray([rng.uniform(0.985, 1.015) for _ in range(3)], dtype=np.float32)
        params["vignette_channel_gain"] = channel_shading.tolist()
        image *= vignette_gain[:, :, None] * channel_shading.reshape(1, 1, 3)

        # Focus/defocus blur is separate from downsampling. A few images are
        # intentionally soft, while most retain usable stone boundaries.
        if rng.random() < 0.10:
            sigma = float(rng.uniform(0.06, 0.28))
            params["optical_blur_sigma_px"] = sigma
            image = cv2.GaussianBlur(np.clip(image, 0, 1), (0, 0), sigmaX=sigma, sigmaY=sigma)
        motion = bool(rng.random() < 0.01)
        params["motion_blur"] = motion
        if motion:
            length = int(rng.integers(2, 4))
            motion_type = "horizontal" if rng.random() < 0.5 else "diagonal"
            params["motion_blur_length"] = length
            params["motion_blur_type"] = motion_type
            kernel = np.zeros((length, length), dtype=np.float32)
            if motion_type == "horizontal":
                kernel[length // 2, :] = 1.0
            else:
                np.fill_diagonal(kernel, 1.0)
            kernel /= kernel.sum()
            image = cv2.filter2D(image, -1, kernel)
        image, sensor_params = add_sensor_noise(image, rng, params["exposure_class"])
        params.update(sensor_params)

        # Some phone image pipelines add mild edge sharpening before JPEG output.
        # Keep it occasional and weak so it adds realistic halos/ringing cases
        # without turning all rendered grid lines into artificial high-contrast edges.
        if rng.random() < 0.18:
            sharpen_sigma = float(rng.uniform(0.55, 1.05))
            sharpen_amount = float(rng.uniform(0.08, 0.24))
            smooth = cv2.GaussianBlur(np.clip(image, 0.0, 1.0), (0, 0),
                                      sigmaX=sharpen_sigma, sigmaY=sharpen_sigma)
            image = np.clip(image + sharpen_amount * (image - smooth), 0.0, 1.0)
            params["isp_sharpening_applied"] = True
            params["isp_sharpening_amount"] = sharpen_amount
            params["isp_sharpening_sigma_px"] = sharpen_sigma
        params["jpeg_quality"] = int(rng.integers(90, 101))

    u8 = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    if not no_camera_effects:
        quality = params["jpeg_quality"]
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR),
                                   [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            u8 = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    return u8, params



def load_meta(path):
    return json.loads(path.read_text(encoding="utf-8"))


def grid_crop_bbox(image_rgb: np.ndarray, grid_points: np.ndarray, board_corners: np.ndarray | None = None,
                   margin_fraction: float = 0.10) -> tuple[int, int, int, int]:
    """Return a loose crop around the complete board/grid, not the warped frame.

    Lens remapping can leave conspicuous extrapolated background at the outer
    sensor frame. Since synthetic grid coordinates are known, crop the *unrectified
    detector view* around the board itself. Stone-state rectification still uses
    the original full frame, so this crop changes neither its labels nor geometry.
    """
    h, w = image_rgb.shape[:2]
    pts = np.asarray(grid_points, dtype=np.float32).reshape(-1, 2)
    if board_corners is not None:
        bc = np.asarray(board_corners, dtype=np.float32)
        if bc.shape == (4, 2) and np.isfinite(bc).all():
            pts = np.vstack((pts, bc))
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 4:
        return 0, 0, w, h
    grid = np.asarray(grid_points, dtype=np.float32).reshape(-1, 2)
    grid = grid[np.isfinite(grid).all(axis=1)]
    if len(grid) >= 4:
        gspan = np.ptp(grid, axis=0)
    else:
        gspan = np.ptp(pts, axis=0)
    margin_x = max(8.0, float(margin_fraction) * max(float(gspan[0]), 1.0))
    margin_y = max(8.0, float(margin_fraction) * max(float(gspan[1]), 1.0))
    x0 = max(0, int(np.floor(float(pts[:, 0].min()) - margin_x)))
    y0 = max(0, int(np.floor(float(pts[:, 1].min()) - margin_y)))
    x1 = min(w, int(np.ceil(float(pts[:, 0].max()) + margin_x)) + 1)
    y1 = min(h, int(np.ceil(float(pts[:, 1].max()) + margin_y)) + 1)
    # Preserve a valid image in pathological/legacy metadata cases.
    if x1 - x0 < 32 or y1 - y0 < 32:
        return 0, 0, w, h
    return x0, y0, x1, y1


def process_one(image_path, label_path, occlusion_path, meta_path, out_root, rng, args):
    meta = load_meta(meta_path)
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Could not read render: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    degraded, effects = degrade_image(
        rgb, rng, no_camera_effects=args.no_camera_effects,
        render_lighting_profile=meta.get("lighting_profile"),
        render_exposure_ev=float(meta.get("render_exposure_ev", 0.0)),
        render_profile=str(meta.get("difficulty_profile", meta.get("generation_profile", "normal"))))
    h, w = degraded.shape[:2]
    source_corners = np.asarray(meta["grid_corners_px"], dtype=np.float32)
    distorted_corners = distort_points(source_corners, w, h,
                                       effects["k1"], effects["k2"], effects["p1"], effects["p2"])
    distorted_corners_full = distorted_corners.copy()
    source_board_corners = np.asarray(meta.get("board_corners_px", []), dtype=np.float32)
    if source_board_corners.shape == (4, 2):
        distorted_board_corners = distort_points(
            source_board_corners, w, h, effects["k1"], effects["k2"], effects["p1"], effects["p2"]
        )
    else:
        distorted_board_corners = None
    source_grid_points = np.asarray(meta.get("grid_points_px", []), dtype=np.float32)
    if source_grid_points.ndim == 3 and source_grid_points.shape[-1] == 2:
        distorted_grid_points = distort_points(
            source_grid_points.reshape(-1, 2), w, h,
            effects["k1"], effects["k2"], effects["p1"], effects["p2"]
        ).reshape(source_grid_points.shape)
        # A sample whose known grid labels fall off the degraded image is not
        # usable for either automatic calibration or stone-state training. The
        # renderer now fits a safe border before rendering; this is a final
        # assertion that post-render lens distortion has not defeated that fit.
        px = distorted_grid_points.reshape(-1, 2)
        safe_x = max(4.0, 0.03 * w)
        safe_y = max(4.0, 0.03 * h)
        if (not np.isfinite(px).all() or (px[:, 0] < safe_x).any()
                or (px[:, 0] > w - 1 - safe_x).any()
                or (px[:, 1] < safe_y).any()
                or (px[:, 1] > h - 1 - safe_y).any()):
            raise ValueError(
                f"Lens distortion clipped or crowded a grid intersection in {image_path.name}. "
                "The full grid must stay visible; regenerate with the current auto-fit renderer."
            )
    else:
        distorted_grid_points = None

    # Select the detector-facing source policy. ``full-frame`` is the shared
    # Full-frame source-corpus mode: retain camera degradation but no ROI blur or
    # crop, so the later user-click ROI is the only ROI operation.
    grid_crop_margin = float(getattr(args, "grid_crop_margin", 0.10))
    if not 0.0 <= grid_crop_margin <= 0.60:
        raise ValueError("grid_crop_margin must be between 0 and 0.60")
    grid_crop_origin = np.asarray([0, 0], dtype=np.int32)
    grid_crop_xyxy = [0, 0, w, h]
    detector_image = degraded.copy()
    roi_blur_info = {"applied": False}
    distorted_grid_points_full = distorted_grid_points.copy() if distorted_grid_points is not None else None
    distorted_board_corners_full = distorted_board_corners.copy() if distorted_board_corners is not None else None
    grid_roi_mode = getattr(args, "grid_roi_mode", "blur-outside")
    if grid_roi_mode == "blur-outside":
        detector_image, roi_blur_info = blur_outside_board_roi(
            degraded, distorted_board_corners, rng, padding_fraction=0.24)
    elif grid_roi_mode == "crop" and distorted_grid_points is not None:
        crop_bbox = grid_crop_bbox(degraded, distorted_grid_points, distorted_board_corners,
                                   margin_fraction=grid_crop_margin)
        crop_x0, crop_y0, crop_x1, crop_y1 = crop_bbox
        grid_crop_origin = np.asarray([crop_x0, crop_y0], dtype=np.int32)
        grid_crop_xyxy = [int(crop_x0), int(crop_y0), int(crop_x1), int(crop_y1)]
        detector_image = degraded[crop_y0:crop_y1, crop_x0:crop_x1].copy()
        distorted_grid_points = distorted_grid_points - grid_crop_origin.astype(np.float32)
        distorted_corners = distorted_corners - grid_crop_origin.astype(np.float32)
        if distorted_board_corners is not None:
            distorted_board_corners = distorted_board_corners - grid_crop_origin.astype(np.float32)
    elif grid_roi_mode == "full-frame":
        # Shared source mode: retain the complete, camera-degraded and
        # lens-distorted image. No prior ROI blur and no crop are applied.
        # Version-specific trainers/emulators apply the user-click ROI once.
        detector_image = degraded.copy()
        roi_blur_info = {"applied": False, "mode": "full-frame-no-roi"}
    else:
        raise ValueError(f"Unsupported grid ROI mode or missing grid points: {grid_roi_mode}")

    # The stone-state model is trained on the exact synthetic planar corners;
    # camera distortion is applied consistently to the pixels and labels.
    used_ideal_corners = source_corners.copy()
    used_corners = distort_points(used_ideal_corners, w, h,
                                  effects["k1"], effects["k2"], effects["p1"], effects["p2"])

    stem = image_path.stem
    labels = np.load(label_path).astype(np.uint8)
    if labels.ndim != 2 or labels.shape[0] != labels.shape[1] or labels.shape[0] not in SUPPORTED_SIZES:
        raise ValueError(f"Unsupported/non-square board labels {labels.shape}: {label_path}")
    size = int(labels.shape[0])
    # Keep a lossless, unrectified input after the simulated lens/exposure/sensor
    # effects but BEFORE the intentional grid-line suppression blur. This is the
    # primary image for automatic grid detection/calibration. The raw renderer PNG
    # is also retained under raw/images and is the pre-postprocessing sharp render.
    grid_image_dir = out_root / "grid_images"
    grid_image_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(grid_image_dir / f"{stem}.png"), cv2.cvtColor(detector_image, cv2.COLOR_RGB2BGR))
    if args.keep_perspective:
        persp_dir = out_root / "perspective"
        persp_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(persp_dir / f"{stem}.jpg"), cv2.cvtColor(detector_image, cv2.COLOR_RGB2BGR),
                    [int(cv2.IMWRITE_JPEG_QUALITY), 94])

    # Fast grid-only mode deliberately returns here. The grid detector needs the
    # unrectified perspective image (with exterior ROI suppression) and exact grid
    # coordinates. It skips the expensive lens undistortion, perspective
    # rectification, and state-image blur used to prepare state-classifier examples.
    # This is useful while iterating on grid
    # detection; raw Blender renders are never modified.
    if bool(getattr(args, "grid_only", False)):
        meta_dir = out_root / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        luma_grid = (0.2126 * detector_image[:, :, 0].astype(np.float32)
                     + 0.7152 * detector_image[:, :, 1].astype(np.float32)
                     + 0.0722 * detector_image[:, :, 2].astype(np.float32))
        grid_meta = dict(meta)
        grid_meta.update({
            "source_image": str(image_path),
            "prepared_grid_image": f"grid_images/{stem}.png",
            "grid_image_is_unrectified": True,
            "grid_image_has_outside_roi_blur": bool(roi_blur_info.get("applied", False)),
            "grid_image_has_preapplied_roi": bool(roi_blur_info.get("applied", False)) or grid_roi_mode == "crop",
            "grid_image_is_full_frame_source": grid_roi_mode == "full-frame",
            "grid_image_is_free_of_state_suppression_blur": True,
            "grid_roi_mode": grid_roi_mode,
            "grid_only_preparation": True,
            "camera_effects": effects,
            "render_plus_camera_exposure_ev": float(meta.get("render_exposure_ev", 0.0))
                + float(effects.get("exposure_ev", 0.0)),
            "camera_exposure_class": str(effects.get("exposure_class", "unknown")),
            "grid_luma_stats": {
                "mean_0_255": float(luma_grid.mean()),
                "p05_0_255": float(np.percentile(luma_grid, 5)),
                "p50_0_255": float(np.percentile(luma_grid, 50)),
                "p95_0_255": float(np.percentile(luma_grid, 95)),
                "fraction_below_12": float(np.mean(luma_grid < 12.0)),
                "fraction_above_250": float(np.mean(luma_grid > 250.0)),
            },
            "distorted_corners_px": distorted_corners.tolist(),
            "distorted_corners_full_frame_px": distorted_corners_full.tolist(),
            "grid_corners_distorted_crop_px": distorted_corners.tolist(),
            "grid_points_distorted_px": distorted_grid_points.tolist() if distorted_grid_points is not None else None,
            "grid_points_distorted_full_frame_px": distorted_grid_points_full.tolist() if distorted_grid_points_full is not None else None,
            "grid_points_distorted_crop_px": distorted_grid_points.tolist() if distorted_grid_points is not None else None,
            "grid_point_label_note": ("exact board-plane intersections after synthetic lens distortion; full-frame coordinates, because this source has no crop" if grid_roi_mode in ("blur-outside", "full-frame") else "exact board-plane intersections after synthetic lens distortion; coordinates are crop-local for grid_images, with full-frame coordinates retained separately"),
            "grid_crop_bbox_full_frame_xyxy_px": grid_crop_xyxy,
            "grid_crop_origin_full_frame_px": grid_crop_origin.tolist(),
            "grid_crop_margin_fraction_of_grid_span": grid_crop_margin,
            "grid_roi_blur": roi_blur_info,
            "grid_image_width_px": int(detector_image.shape[1]),
            "grid_image_height_px": int(detector_image.shape[0]),
            "grid_image_crop_note": ("full-frame camera-degraded unrectified source; no ROI blur or crop; downstream code simulates user clicks" if grid_roi_mode == "full-frame" else ("full-frame image with outside-board background strongly blurred inside a feathered, padded, jittered quadrilateral ROI" if grid_roi_mode == "blur-outside" else "unrectified detector image cropped to projected board/grid plus context margin")),
            "board_corners_distorted_px": distorted_board_corners.tolist() if distorted_board_corners is not None else None,
            "board_corners_distorted_full_frame_px": distorted_board_corners_full.tolist() if distorted_board_corners_full is not None else None,
            "board_corner_label_note": "projected physical board-top corners after synthetic lens distortion; distinct from outer grid intersections",
            "board_size": size,
            "grid_detector_target": "all board-plane intersections with known row/column indices after camera distortion; intersections may be visually occluded by stones",
        })
        (meta_dir / f"{stem}.json").write_text(json.dumps(grid_meta, indent=2), encoding="utf-8")
        # Grid-only preparation can retain the board-state and occlusion
        # labels to distinguish empty intersections, covered intersections and stones.
        # They are copied byte-for-byte from the raw labels; no state-model images
        # or state-model training/evaluation are generated by grid-only preparation.
        label_dir = out_root / "labels"; occ_dir = out_root / "occlusion"
        label_dir.mkdir(parents=True, exist_ok=True); occ_dir.mkdir(parents=True, exist_ok=True)
        np.save(label_dir / f"{stem}.npy", labels)
        if occlusion_path is not None and occlusion_path.exists():
            occlusion_labels = np.load(occlusion_path).astype(np.uint8)
            if occlusion_labels.shape != labels.shape:
                raise ValueError(f"Occlusion labels {occlusion_labels.shape} do not match board labels {labels.shape}: {occlusion_path}")
        else:
            occlusion_labels = np.zeros(labels.shape, dtype=np.uint8)
        np.save(occ_dir / f"{stem}.npy", occlusion_labels)
        return

    grid_first, grid_last, grid_stride = rectified_grid_geometry(
        size, float(getattr(args, "state_border_cells", DEFAULT_BORDER_CELLS)), OUT_SIZE)
    d = np.float32([[grid_first, grid_first], [grid_last, grid_first],
                    [grid_last, grid_last], [grid_first, grid_last]])
    # Undo the exact synthetic lens model before planar rectification. A homography
    # fitted to four *distorted* corners cannot straighten the interior grid and
    # can shift lines by a substantial fraction of a cell on stronger warps.
    undistorted = undistort_image_rgb(degraded, effects["k1"], effects["k2"],
                                      effects["p1"], effects["p2"])
    matrix = cv2.getPerspectiveTransform(used_ideal_corners.astype(np.float32), d)
    sharp = warp_perspective_rgb_no_reflection(undistorted, matrix, (OUT_SIZE, OUT_SIZE),
                                               interpolation=cv2.INTER_LINEAR)
    sigma = float(rng.uniform(args.blur_sigma_min, args.blur_sigma_max))
    # Apply the intentional grid-line suppression blur AFTER rectification so its
    # radius is in the same canonical pixels at every board size and matches
    # inference-time blur. Optical defocus is already represented earlier in the
    # simulated perspective camera image.
    blurred = cv2.GaussianBlur(sharp, (0, 0), sigmaX=sigma, sigmaY=sigma) if sigma > 0 else sharp.copy()
    if occlusion_path is not None and occlusion_path.exists():
        occlusion = np.load(occlusion_path).astype(np.uint8)
    else:
        # Compatibility for an earlier dataset generation run without occlusion labels.
        occlusion = np.zeros(labels.shape, dtype=np.uint8)
    if occlusion.shape != labels.shape:
        raise ValueError(f"Occlusion labels {occlusion.shape} do not match board labels {labels.shape}: {occlusion_path}")

    sharp_dir = out_root / "sharp"; blur_dir = out_root / "blurred"
    label_dir = out_root / "labels"; occlusion_dir = out_root / "occlusion"; meta_dir = out_root / "meta"
    for folder in (sharp_dir, blur_dir, label_dir, occlusion_dir, meta_dir):
        folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(sharp_dir / f"{stem}.png"), cv2.cvtColor(sharp, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(blur_dir / f"{stem}.png"), cv2.cvtColor(blurred, cv2.COLOR_RGB2BGR))
    np.save(label_dir / f"{stem}.npy", labels)
    np.save(occlusion_dir / f"{stem}.npy", occlusion)
    # Store measurable output properties so bad augmentation draws can be audited
    # without opening every file. Luma is measured on the degraded, unrectified RGB.
    luma = (0.2126 * degraded[:, :, 0].astype(np.float32)
            + 0.7152 * degraded[:, :, 1].astype(np.float32)
            + 0.0722 * degraded[:, :, 2].astype(np.float32))
    prepared_meta = dict(meta)
    prepared_meta.update({
        "source_image": str(image_path),
        "prepared_sharp": f"sharp/{stem}.png",
        "prepared_blurred": f"blurred/{stem}.png",
        "prepared_grid_image": f"grid_images/{stem}.png",
        "grid_image_is_unrectified": True,
        "grid_image_has_outside_roi_blur": bool(roi_blur_info.get("applied", False)),
        "grid_image_has_preapplied_roi": bool(roi_blur_info.get("applied", False)) or grid_roi_mode == "crop",
        "grid_image_is_full_frame_source": grid_roi_mode == "full-frame",
        "grid_image_is_free_of_state_suppression_blur": True,
        "grid_roi_mode": grid_roi_mode,
        "grid_roi_blur": roi_blur_info,
        "grid_crop_bbox_full_frame_xyxy_px": grid_crop_xyxy,
        "grid_crop_origin_full_frame_px": grid_crop_origin.tolist(),
        "prepared_label": f"labels/{stem}.npy",
        "prepared_occlusion": f"occlusion/{stem}.npy",
        "occluded_empty_points": int(occlusion.sum()),
        "camera_effects": effects,
        "render_plus_camera_exposure_ev": float(meta.get("render_exposure_ev", 0.0)) + float(effects.get("exposure_ev", 0.0)),
        "camera_exposure_class": str(effects.get("exposure_class", "unknown")),
        "degraded_luma_stats": {
            "mean_0_255": float(luma.mean()),
            "p05_0_255": float(np.percentile(luma, 5)),
            "p50_0_255": float(np.percentile(luma, 50)),
            "p95_0_255": float(np.percentile(luma, 95)),
            "fraction_below_12": float(np.mean(luma < 12.0)),
            "fraction_above_250": float(np.mean(luma > 250.0)),
        },
        "distorted_corners_px": distorted_corners.tolist(),
        "distorted_corners_full_frame_px": distorted_corners_full.tolist(),
        "grid_corners_distorted_crop_px": distorted_corners.tolist(),
        "corners_used_px": used_corners.tolist(),
        "ideal_corners_used_for_rectification_px": used_ideal_corners.tolist(),
        "grid_points_distorted_px": distorted_grid_points.tolist() if distorted_grid_points is not None else None,
        "grid_points_distorted_full_frame_px": distorted_grid_points_full.tolist() if distorted_grid_points_full is not None else None,
        "grid_points_distorted_crop_px": distorted_grid_points.tolist() if distorted_grid_points is not None else None,
        "grid_point_label_note": ("exact projected grid intersections after synthetic lens distortion; coordinates remain full-frame because blur-outside preserves the image canvas" if getattr(args, "grid_roi_mode", "blur-outside") == "blur-outside" else "exact projected grid intersections after synthetic lens distortion; coordinates are crop-local for grid_images, with full-frame coordinates retained separately"),
        "grid_crop_margin_fraction_of_grid_span": grid_crop_margin,
        "grid_image_width_px": int(detector_image.shape[1]),
        "grid_image_height_px": int(detector_image.shape[0]),
        "grid_image_crop_note": ("full-frame camera-degraded unrectified source; no ROI blur or crop" if grid_roi_mode == "full-frame" else ("full-frame unrectified detector view with a padded, jittered quadrilateral ROI and smoothly blurred exterior; state-model rectification uses the original full frame" if grid_roi_mode == "blur-outside" else "unrectified detector view cropped around projected grid and physical board corners; state-model rectification uses the original full frame")),
        "board_corners_distorted_px": distorted_board_corners.tolist() if distorted_board_corners is not None else None,
        "board_corners_distorted_full_frame_px": distorted_board_corners_full.tolist() if distorted_board_corners_full is not None else None,
        "board_corner_label_note": "projected physical board-top corners after synthetic lens distortion; distinct from the outer grid intersections",
        "rectification_lens_model": "undistort_with_known_synthetic_Brown-Conrady_parameters_then_planar_homography",
        "blur_sigma_source_px": sigma,
        "rectified_size": OUT_SIZE,
        "rectified_grid_first_px": grid_first,
        "rectified_grid_last_px": grid_last,
        "rectified_grid_stride_px": grid_stride,
        "rectified_grid_span_px": float(grid_last - grid_first),
        "rectified_grid_border_cells": float(getattr(args, "state_border_cells", DEFAULT_BORDER_CELLS)),
        "rectified_grid_border_cells_per_side": float(getattr(args, "state_border_cells", DEFAULT_BORDER_CELLS)),
        "rectified_grid_border_cells_total": 2.0 * float(getattr(args, "state_border_cells", DEFAULT_BORDER_CELLS)),
        "rectified_grid_normalization": "fixed border outside outermost ground-plane grid intersections, measured in grid-cell units; per-intersection patches resampled to fixed network input resolution",
        "board_size": size,
        "grid_detector_target": "all board-plane intersections with known row/column indices, transformed through synthetic lens distortion; points may be visually occluded by stones",
    })
    (meta_dir / f"{stem}.json").write_text(json.dumps(prepared_meta, indent=2), encoding="utf-8")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _sample_output_paths(split_root: Path, stem: str, args) -> list[Path]:
    relative = [Path("grid_images") / f"{stem}.png", Path("meta") / f"{stem}.json",
                Path("labels") / f"{stem}.npy", Path("occlusion") / f"{stem}.npy"]
    if not bool(getattr(args, "grid_only", False)):
        relative.extend([Path("sharp") / f"{stem}.png", Path("blurred") / f"{stem}.png"])
    if bool(getattr(args, "keep_perspective", False)):
        relative.append(Path("perspective") / f"{stem}.jpg")
    return [split_root / p for p in relative]


def _safe_process_sample(image_path, label_path, occlusion_path, meta_path,
                         split_root: Path, rng, args):
    """Skip complete samples; stage incomplete ones and never replace existing files."""
    stem = image_path.stem
    expected = _sample_output_paths(split_root, stem, args)
    if all(p.is_file() and p.stat().st_size > 0 for p in expected):
        print(f"[reuse] complete prepared sample {stem}", flush=True)
        return
    if not bool(getattr(args, "resume", False)):
        process_one(image_path, label_path, occlusion_path, meta_path, split_root, rng, args)
        return
    staging_root = split_root / ".resume-staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f"{stem}-", dir=staging_root))
    try:
        process_one(image_path, label_path, occlusion_path, meta_path, stage_dir, rng, args)
        for staged in sorted(x for x in stage_dir.rglob("*") if x.is_file()):
            rel = staged.relative_to(stage_dir)
            dest = split_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if _file_sha256(dest) != _file_sha256(staged):
                    raise RuntimeError(
                        f"Existing partial output differs from deterministic resume output; it was preserved: {dest}. "
                        "Check that the raw source and preparation arguments are unchanged."
                    )
                continue
            os.replace(staged, dest)
        print(f"[resume] completed missing artifacts for {stem}", flush=True)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def main():
    args = parse_args()
    if not np.isfinite(args.state_border_cells) or not 0.0 < args.state_border_cells <= 10.0:
        raise SystemExit("--state-border-cells (margin per side) must be finite and in (0, 10]")
    if not 0 <= args.val_fraction < 1 or not 0 <= args.test_fraction < 1:
        raise SystemExit("Split fractions must be in [0,1)")
    if args.val_fraction + args.test_fraction >= 0.8:
        raise SystemExit("Leave at least 20% of images for training")
    if args.blur_sigma_min < 0 or args.blur_sigma_max < args.blur_sigma_min:
        raise SystemExit("Invalid blur sigma range")
    if not 0.0 <= args.grid_crop_margin <= 0.60:
        raise SystemExit("--grid-crop-margin must be between 0 and 0.60")
    if args.out.exists() and any(args.out.iterdir()) and not args.resume:
        raise SystemExit(f"Output directory is not empty: {args.out}. Use --resume only when continuing the identical preparation, or choose a new output directory.")
    images = sorted((args.input / "images").glob("board_*.png"))
    if args.limit_images is not None:
        if args.limit_images < 1:
            raise SystemExit("--limit-images must be >= 1")
        images = images[:args.limit_images]
    if not images:
        raise SystemExit(f"No images found in {args.input / 'images'}. Run Blender renderer first.")
    all_records = []
    for image_path in images:
        stem = image_path.stem
        label_path = args.input / "labels" / f"{stem}.npy"
        occlusion_path = args.input / "occlusion" / f"{stem}.npy"
        meta_path = args.input / "meta" / f"{stem}.json"
        if label_path.exists() and meta_path.exists():
            try:
                shape = np.load(label_path, mmap_mode="r").shape
            except Exception as exc:
                print(f"[warn] Skipping unreadable label {label_path}: {exc}")
                continue
            if len(shape) == 2 and shape[0] == shape[1] and shape[0] in SUPPORTED_SIZES:
                all_records.append((image_path, label_path, occlusion_path if occlusion_path.exists() else None, meta_path, int(shape[0])))
    sizes_present = sorted({record[4] for record in all_records})
    if args.size is not None:
        records = [r[:4] for r in all_records if r[4] == args.size]
        selected_size = args.size
    elif len(sizes_present) == 1:
        selected_size = sizes_present[0]
        records = [r[:4] for r in all_records]
    elif len(sizes_present) > 1:
        raise SystemExit(f"Raw folder contains board sizes {sizes_present}. Prepare one model dataset per size using --size 9, --size 13, or --size 19 and a different --out folder.")
    else:
        records = []
        selected_size = None
    if not records:
        suffix = f" for size {args.size}x{args.size}" if args.size else ""
        raise SystemExit(f"No complete supported image/label/metadata records{suffix} found")

    rng = np.random.default_rng(args.seed)
    if args.split_map is not None:
        split_map_path = args.split_map.expanduser().resolve()
        split_map = json.loads(split_map_path.read_text(encoding="utf-8"))
        if not isinstance(split_map, dict):
            raise SystemExit(f"--split-map must contain a JSON object mapping sample stems to split names: {split_map_path}")
        valid_names = {"train", "val", "test"}
        invalid = {k: v for k, v in split_map.items() if v not in valid_names}
        if invalid:
            raise SystemExit(f"Invalid split-map entries (expected train/val/test): {list(invalid.items())[:5]}")
        stems = [r[0].stem for r in records]
        if len(stems) != len(set(stems)):
            raise SystemExit("Raw input contains duplicate image stems; cannot apply exact split map")
        missing = sorted(set(stems) - set(split_map))
        extra = sorted(set(split_map) - set(stems))
        if missing or extra:
            raise SystemExit(
                f"Split-map/raw inventory mismatch for {args.input}: missing assignments={len(missing)}, "
                f"unknown assignments={len(extra)}; first missing={missing[:5]}, first unknown={extra[:5]}"
            )
        splits = {name: {i for i, stem in enumerate(stems) if split_map[stem] == name}
                  for name in ("train", "val", "test")}
    else:
        order = rng.permutation(len(records))
        if args.all_test_split:
            splits = {"test": set(range(len(records))), "val": set(), "train": set()}
        else:
            n_test = int(round(len(records) * args.test_fraction))
            n_val = int(round(len(records) * args.val_fraction))
            splits = {"test": set(order[:n_test].tolist()),
                      "val": set(order[n_test:n_test+n_val].tolist()),
                      "train": set(order[n_test+n_val:].tolist())}
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {len(records)} renders -> train {len(splits['train'])}, val {len(splits['val'])}, test {len(splits['test'])}")
    for split_name, ids in splits.items():
        split_root = args.out / split_name
        for local_i in sorted(ids):
            image_path, label_path, occlusion_path, meta_path = records[int(local_i)]
            # Per-image seed means the effects are reproducible independent of ordering.
            effect_seed = args.seed + int(local_i) * 1009 + {"train": 0, "val": 1000003, "test": 2000003}[split_name]
            local_rng = np.random.default_rng(effect_seed)
            _safe_process_sample(image_path, label_path, occlusion_path, meta_path,
                                 split_root, local_rng, args)
    summary = {
        "input": str(args.input), "out": str(args.out), "images": len(records),
        "board_size": selected_size,
        "splits": {k: len(v) for k, v in splits.items()},
        "seed": args.seed, "challenge_set_all_test": bool(args.all_test_split),
        "blur_sigma_source_px": [args.blur_sigma_min, args.blur_sigma_max],
        "camera_effects": not args.no_camera_effects,
        "photometric_policy": "v19.12: baseline follows v19.7 raw Blender EV and post-camera target-EV sampling policies; targeted profiles use their explicit raw scene exposures and a brighter post-target distribution but are never brightened beyond their raw render; exposure is applied in linear light; shot/read/dark/chroma/row/column sensor noise after exposure, noisier sensor parameters more likely in low light; 60% native resolution, 28% mild resampling, 10% moderate resampling, 2% lower-but-usable resampling; warm/neutral/cool illuminants",
        "grid_only": bool(args.grid_only),
        "state_rectification_border_cells": float(args.state_border_cells),
        "state_rectification_border_cells_per_side": float(args.state_border_cells),
        "state_rectification_border_cells_total": 2.0 * float(args.state_border_cells),
        "input_channels": [] if args.grid_only else ["sharp_R", "sharp_G", "sharp_B", "blur_R", "blur_G", "blur_B"],
        "grid_detector_input": ("grid_images/*.png; full-frame camera-degraded unrectified image with no ROI blur/crop; downstream training/emulation supplies user-style ROI blur" if args.grid_roi_mode == "full-frame" else ("grid_images/*.png; full-frame unrectified lens/sensor-degraded image with exact full-frame grid-point labels and softly blended exterior ROI blur; no state-model line-suppression blur" if args.grid_roi_mode == "blur-outside" else "grid_images/*.png; unrectified lens/sensor-degraded board crop with exact crop-local grid-point labels; no state-model line-suppression blur")),
        "grid_crop_margin_fraction": float(getattr(args, "grid_crop_margin", 0.10)),
        "grid_roi_mode": getattr(args, "grid_roi_mode", "blur-outside"),
        "split_map_sha256": _file_sha256(args.split_map) if args.split_map is not None else None,
        "limit_images": getattr(args, "limit_images", None),
        "classes": {"empty": 0, "black": 1, "white": 2},
        "occlusion_target": "1 where an empty grid point's board-plane camera ray is blocked by a stone; else 0",
    }
    (args.out / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.grid_only:
        print("Grid-only preparation complete: grid_images/, point metadata, and source state/occlusion labels were written; state rectification and blur were skipped.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
