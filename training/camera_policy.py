# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Camera elevation sampling and safe framing policy for synthetic Go images."""
from __future__ import annotations

import numpy as np

# Keep all grid intersections well away from the sensor edges. Post-processing
# applies another radial/tangential lens model, which can move outer points.
GRID_SAFE_MARGIN_FRACTION = 0.16
MIN_CAMERA_ELEVATION_DEG = 25.0
MAX_CAMERA_ELEVATION_DEG = 90.0


def choose_elevation(rng, profile: str = "normal") -> float:
    """Sample 25-90 degree camera elevations, weighted toward overhead views.

    Elevation is measured above the board plane (0 = edge-on, 90 = directly
    overhead). No very low-angle views are generated. The upper end explicitly
    includes exactly overhead views rather than merely approaching 90 degrees.
    Approximate shares: 8% at 25-35, 12% at 35-45, 18% at 45-55,
    22% at 55-65, 24% at 65-78, 14% at 78-89.9, and 2% exactly at 90.
    """
    if profile == "oblique":
        return float(rng.uniform(17.0, 38.0))
    u = float(rng.random())
    if u < 0.08:
        return float(rng.uniform(25.0, 35.0))
    if u < 0.20:
        return float(rng.uniform(35.0, 45.0))
    if u < 0.38:
        return float(rng.uniform(45.0, 55.0))
    if u < 0.60:
        return float(rng.uniform(55.0, 65.0))
    if u < 0.84:
        return float(rng.uniform(65.0, 78.0))
    if u < 0.98:
        return float(rng.uniform(78.0, 89.9))
    return 90.0


def points_in_safe_frame(points, width: int, height: int,
                         margin_fraction: float = GRID_SAFE_MARGIN_FRACTION) -> bool:
    """True when every projected grid intersection has a safe pixel margin."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.size == 0 or not np.isfinite(pts).all():
        return False
    mx = float(width) * margin_fraction
    my = float(height) * margin_fraction
    return bool(
        (pts[:, 0] >= mx).all() and (pts[:, 0] <= width - mx).all()
        and (pts[:, 1] >= my).all() and (pts[:, 1] <= height - my).all()
    )


def distance_multiplier_to_fit(points, width: int, height: int,
                               margin_fraction: float = GRID_SAFE_MARGIN_FRACTION,
                               headroom: float = 1.025) -> float:
    """Estimate camera-distance multiplier needed to fit points about frame center.

    The camera is aimed at the grid center, which projects to image center. As
    camera distance increases along that same ray, the point extents contract.
    The renderer reprojects and iterates after applying the returned multiplier,
    since perspective is not exactly a uniform scale at oblique angles.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.size == 0 or not np.isfinite(pts).all():
        raise ValueError("Projected grid points must be nonempty and finite")
    if not (0.0 <= margin_fraction < 0.5):
        raise ValueError("margin_fraction must be in [0, 0.5)")
    cx, cy = width / 2.0, height / 2.0
    usable_x = width * (0.5 - margin_fraction)
    usable_y = height * (0.5 - margin_fraction)
    need_x = float(np.max(np.abs(pts[:, 0] - cx))) / usable_x
    need_y = float(np.max(np.abs(pts[:, 1] - cy))) / usable_y
    need = max(need_x, need_y)
    return 1.0 if need <= 1.0 else float(need * headroom)


def choose_render_exposure(rng, profile: str = "normal") -> tuple[float, str]:
    """Sample Blender exposure while preserving the legacy exposure mixture.

    The ordinary/baseline profile intentionally keeps the pre-curriculum five-bin
    exposure distribution, including dim and very-dim scenes, so adding targeted
    profiles does not erase conditions that the previous model already saw.
    The lower lamp-power ranges in the current renderer help reduce broad board
    clipping; white-stone/specular highlights are not filtered out.
    """
    if profile == "underexposed":
        return float(rng.uniform(-2.15, -1.05)), "targeted_underexposed"
    if profile == "dim":
        return float(rng.uniform(-1.90, -1.25)), "targeted_dim"
    if profile == "very-dim":
        return float(rng.uniform(-2.50, -1.90)), "targeted_very_dim"
    if profile == "challenge":
        # Normally resolved to a concrete profile in the renderer before this
        # function is called. Keep a useful fallback for direct callers.
        return float(rng.uniform(-2.50, -0.80)), "challenge_dark_mix"

    # Preserve the legacy distribution in the normal/baseline set:
    # 12% near-normal; 23% mild; 25% underexposed; 25% dim indoor; 15% very dim.
    u = float(rng.random())
    if u < 0.12:
        return float(rng.uniform(-0.12, 0.0)), "normal_to_slightly_dim"
    if u < 0.35:
        return float(rng.uniform(-0.70, -0.25)), "mild_underexposed"
    if u < 0.60:
        return float(rng.uniform(-1.25, -0.70)), "underexposed"
    if u < 0.85:
        return float(rng.uniform(-1.90, -1.25)), "dim_indoor"
    return float(rng.uniform(-2.50, -1.90)), "very_dim"


def choose_render_light_scale(rng, profile: str = "normal") -> float:
    """Scale lighting conservatively without erasing legacy dark-exposure cases.

    Baseline keeps the former 0.90 lower bound but caps the maximum at 0.96 as a
    modest clipping-reduction measure. Targeted profiles use their own ranges or
    the original 0.90-1.00 range; dark profiles are not needlessly dimmed twice.
    """
    if profile == "normal":
        # Deliberate, small baseline-only reduction versus v19.7: cap illumination
        # at 96% to slightly reduce broad board clipping without suppressing dark EV bins.
        return float(rng.uniform(0.90, 0.96))
    if profile == "underexposed":
        return float(rng.uniform(0.82, 0.95))
    if profile == "shadow":
        return float(rng.uniform(0.72, 0.95))
    if profile in ("dense-crowded", "white-crowded", "black-crowded"):
        return float(rng.uniform(0.85, 0.98))
    # Oblique, dim, very-dim and direct challenge fallback scenes retain the
    # former range; their exposure/elevation/lighting difficulty is controlled
    # by their targeted profile rather than by an additional global dimming.
    return float(rng.uniform(0.90, 1.00))


def choose_focal_length_mm(rng) -> float:
    """Sample consumer-camera focal lengths with more wide-angle coverage.

    Blender focal length here is a nominal lens setting, not a strict 35-mm
    equivalent. Radial distortion is independently simulated in preparation.
    """
    u = float(rng.random())
    if u < 0.30:
        return float(rng.uniform(14.0, 20.0))
    if u < 0.55:
        return float(rng.uniform(20.0, 28.0))
    if u < 0.80:
        return float(rng.uniform(28.0, 45.0))
    return float(rng.uniform(45.0, 70.0))


def choose_camera_roll(rng) -> tuple[float, int, float]:
    """Choose a cardinal image orientation plus up to 30 degrees of roll.

    Returns (absolute_roll_deg, cardinal_anchor_deg, offset_deg). The four
    anchors 0/90/180/270 degrees are equally likely so portrait-like and
    landscape-like orientations are all represented. 75% of offsets are within
    +/-10 degrees; the rest explore +/-10..30 degrees.
    """
    anchor = int(rng.choice((0, 90, 180, 270)))
    if float(rng.random()) < 0.75:
        offset = float(rng.uniform(-10.0, 10.0))
    else:
        sign = -1.0 if float(rng.random()) < 0.5 else 1.0
        offset = sign * float(rng.uniform(10.0, 30.0))
    absolute = (anchor + offset) % 360.0
    return float(absolute), anchor, float(offset)


def choose_depth_of_field(rng) -> tuple[bool, float, float, str]:
    """Choose realistic aperture/depth-of-field settings, including open apertures.

    Returns (enabled, f-number, focus-distance multiplier, profile). Strong shallow
    depth of field occurs in a minority of frames, and focus remains near the board
    center so the entire board is not accidentally rendered out of focus.
    """
    u = float(rng.random())
    if u < 0.12:
        return True, float(rng.uniform(1.8, 2.8)), float(rng.uniform(0.99, 1.01)), "open_shallow_dof"
    if u < 0.29:
        return True, float(rng.uniform(2.8, 4.0)), float(rng.uniform(0.99, 1.01)), "moderate_dof"
    if u < 0.38:
        return True, float(rng.uniform(4.0, 5.6)), float(rng.uniform(0.99, 1.01)), "mild_dof"
    return False, float(rng.uniform(5.6, 11.0)), 1.0, "deep_focus"
