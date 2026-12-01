# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

"""Grid-derived projection and raised-stone parallax features.

Legacy schema v1 (8/12-channel derivative features) and schema v2 (8 channels with unit
parallax direction and soft-normalized magnitude) remain available for old
checkpoints. New schema v3 keeps the same eight-channel layout but uses signed,
non-normalized displacement components and magnitude in rectified grid-cell
units. It estimates camera intrinsics from the two orthogonal grid vanishing
points (square pixels, zero skew, principal point at image centre),
decomposes the grid homography, projects a point 0.15 cell above the board,
passes both points through the fitted Brown-Conrady lens model, and expresses
the displacement in the rectified (column, row) basis.

No Blender camera-pose metadata is read. The same calculation is used during
training and inference from the ideal grid homography and the lens model.
"""

import numpy as np

GEOMETRY_SCHEMA_VERSION = 3
LEGACY_GEOMETRY_SCHEMA_VERSION = 1
UNIT_PARALLAX_GEOMETRY_SCHEMA_VERSION = 2

LEGACY_GEOMETRY_FEATURE_NAMES = (
    "log_col_pitch_relative",
    "log_row_pitch_relative",
    "log_median_pitch_image_fraction",
    "col_row_axis_cosine",
    "d_log_col_pitch_dcol",
    "d_log_col_pitch_drow",
    "d_log_row_pitch_dcol",
    "d_log_row_pitch_drow",
    "d_theta_col_axis_dcol",
    "d_theta_col_axis_drow",
    "d_theta_row_axis_dcol",
    "d_theta_row_axis_drow",
)

# Schema v2 is retained exactly for checkpoint compatibility. Schema v3 keeps
# the same eight-channel count but replaces the unit vector with signed
# displacement components measured directly in rectified grid-cell units.
GEOMETRY_FEATURE_NAMES_V2 = (
    "log_col_pitch_relative",
    "log_row_pitch_relative",
    "log_median_pitch_image_fraction",
    "col_row_axis_cosine",
    "raised_center_shift_unit_x_col_basis",
    "raised_center_shift_unit_y_row_basis",
    "raised_center_shift_magnitude_cells_norm",
    "parallax_calibration_available",
)
GEOMETRY_FEATURE_NAMES = (
    "log_col_pitch_relative",
    "log_row_pitch_relative",
    "log_median_pitch_image_fraction",
    "col_row_axis_cosine",
    "raised_center_displacement_col_cells",
    "raised_center_displacement_row_cells",
    "raised_center_displacement_magnitude_cells",
    "parallax_solution_valid",
)
GEOMETRY_FEATURE_NAMES_BY_SCHEMA = {
    1: LEGACY_GEOMETRY_FEATURE_NAMES,
    2: GEOMETRY_FEATURE_NAMES_V2,
    3: GEOMETRY_FEATURE_NAMES,
}
GEOMETRY_CHANNELS = len(GEOMETRY_FEATURE_NAMES)
GEOMETRY_CHANNELS_BY_SCHEMA = {
    1: len(LEGACY_GEOMETRY_FEATURE_NAMES),
    2: len(GEOMETRY_FEATURE_NAMES_V2),
    3: GEOMETRY_CHANNELS,
}

LOG_PITCH_CLIP = 1.5
ANGLE_GRADIENT_SCALE_RAD = 0.12
STONE_CENTER_HEIGHT_CELLS = 0.15
PARALLAX_MAGNITUDE_SCALE_CELLS = 0.30

def _validate_grid(grid_xy, image_width, image_height):
    points = np.asarray(grid_xy, dtype=np.float64)
    if points.ndim != 3 or points.shape[2] != 2 or points.shape[0] != points.shape[1]:
        raise ValueError(f"grid_xy must have shape [N,N,2], got {points.shape}")
    n = int(points.shape[0])
    if n < 3:
        raise ValueError("At least a 3x3 grid is required to calculate projection geometry")
    if not np.isfinite(points).all():
        raise ValueError("grid_xy contains non-finite coordinates")
    width, height = float(image_width), float(image_height)
    if not (np.isfinite(width) and np.isfinite(height) and width > 1 and height > 1):
        raise ValueError(f"Invalid image dimensions: {image_width}x{image_height}")
    return points, n, width, height


def _base_grid_features(grid_xy: np.ndarray, image_width: float,
                        image_height: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shared first-four channels plus projected axis fields."""
    points = np.asarray(grid_xy, dtype=np.float64)
    col_vec = np.gradient(points, axis=1, edge_order=1)
    row_vec = np.gradient(points, axis=0, edge_order=1)
    col_pitch = np.linalg.norm(col_vec, axis=2)
    row_pitch = np.linalg.norm(row_vec, axis=2)
    eps = 1e-8
    if np.any(col_pitch <= eps) or np.any(row_pitch <= eps):
        raise ValueError("grid_xy has coincident or degenerate neighboring intersections")

    med_col = float(np.median(col_pitch))
    med_row = float(np.median(row_pitch))
    log_col = np.log(np.maximum(col_pitch / med_col, eps))
    log_row = np.log(np.maximum(row_pitch / med_row, eps))
    local_col = np.clip(log_col, -LOG_PITCH_CLIP, LOG_PITCH_CLIP) / LOG_PITCH_CLIP
    local_row = np.clip(log_row, -LOG_PITCH_CLIP, LOG_PITCH_CLIP) / LOG_PITCH_CLIP
    median_pitch = float(np.median(np.sqrt(col_pitch * row_pitch)))
    max_dim = max(float(image_width), float(image_height))
    frame_scale = float(np.tanh(np.log(max(median_pitch / max_dim * 32.0, eps))))
    dot = np.sum(col_vec * row_vec, axis=2)
    axis_cosine = np.clip(dot / np.maximum(col_pitch * row_pitch, eps), -1.0, 1.0)
    return np.stack((local_col, local_row,
                     np.full(points.shape[:2], frame_scale, dtype=np.float64),
                     axis_cosine), axis=0), col_vec, row_vec


def _direction_turns_per_interval(vectors: np.ndarray, axis: int) -> np.ndarray:
    """Signed, wrap-safe change in a vector field's direction per grid step."""
    if axis == 1:
        first, second = vectors[:, :-1, :], vectors[:, 1:, :]
        cross = first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
        dot_pair = np.sum(first * second, axis=-1)
        intervals = np.arctan2(cross, dot_pair)
        out = np.empty(vectors.shape[:2], dtype=np.float64)
        out[:, 0] = intervals[:, 0]
        out[:, -1] = intervals[:, -1]
        if out.shape[1] > 2:
            out[:, 1:-1] = 0.5 * (intervals[:, :-1] + intervals[:, 1:])
        return out
    if axis == 0:
        first, second = vectors[:-1, :, :], vectors[1:, :, :]
        cross = first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
        dot_pair = np.sum(first * second, axis=-1)
        intervals = np.arctan2(cross, dot_pair)
        out = np.empty(vectors.shape[:2], dtype=np.float64)
        out[0, :] = intervals[0, :]
        out[-1, :] = intervals[-1, :]
        if out.shape[0] > 2:
            out[1:-1, :] = 0.5 * (intervals[:-1, :] + intervals[1:, :])
        return out
    raise ValueError(f"Grid direction axis must be 0 or 1, got {axis}")


def _angular_features(col_vec: np.ndarray, row_vec: np.ndarray) -> np.ndarray:
    turns = (
        _direction_turns_per_interval(col_vec, axis=1),
        _direction_turns_per_interval(col_vec, axis=0),
        _direction_turns_per_interval(row_vec, axis=1),
        _direction_turns_per_interval(row_vec, axis=0),
    )
    return np.stack([np.clip(v / ANGLE_GRADIENT_SCALE_RAD, -1.0, 1.0)
                     for v in turns], axis=0)


def legacy_projection_geometry_features(grid_xy, image_width: int | float,
                                        image_height: int | float) -> np.ndarray:
    """Original v1 12-channel geometry, for loading existing checkpoints."""
    points, _n, width, height = _validate_grid(grid_xy, image_width, image_height)
    base, col_vec, row_vec = _base_grid_features(points, width, height)
    col_pitch = np.linalg.norm(col_vec, axis=2)
    row_pitch = np.linalg.norm(row_vec, axis=2)
    med_col = float(np.median(col_pitch))
    med_row = float(np.median(row_pitch))
    log_col = np.log(np.maximum(col_pitch / med_col, 1e-8))
    log_row = np.log(np.maximum(row_pitch / med_row, 1e-8))
    pitch_grads = [
        np.clip(np.gradient(log_col, axis=1, edge_order=1) / 0.12, -1.0, 1.0),
        np.clip(np.gradient(log_col, axis=0, edge_order=1) / 0.12, -1.0, 1.0),
        np.clip(np.gradient(log_row, axis=1, edge_order=1) / 0.12, -1.0, 1.0),
        np.clip(np.gradient(log_row, axis=0, edge_order=1) / 0.12, -1.0, 1.0),
    ]
    result = np.concatenate((base, np.stack(pitch_grads, axis=0),
                             _angular_features(col_vec, row_vec)), axis=0).astype(np.float32)
    if result.shape != (12, points.shape[0], points.shape[1]) or not np.isfinite(result).all():
        raise RuntimeError("Legacy projection geometry feature calculation produced an invalid tensor")
    return result


def fit_homography_from_grid_points(grid_xy: np.ndarray) -> np.ndarray:
    """Fit the ideal grid-index (col,row) -> image-pixel homography by DLT."""
    pts = np.asarray(grid_xy, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[0] != pts.shape[1] or pts.shape[2] != 2:
        raise ValueError(f"grid points must have shape [N,N,2], got {pts.shape}")
    n = pts.shape[0]
    if n < 3 or not np.isfinite(pts).all():
        raise ValueError("Cannot fit homography from an invalid grid")
    rr, cc = np.mgrid[0:n, 0:n]
    src = np.column_stack((cc.reshape(-1), rr.reshape(-1)))
    dst = pts.reshape(-1, 2)

    def normalize(xy):
        center = xy.mean(axis=0)
        mean_dist = float(np.mean(np.linalg.norm(xy - center, axis=1)))
        if mean_dist < 1e-9:
            raise ValueError("Degenerate points while fitting grid homography")
        scale = np.sqrt(2.0) / mean_dist
        transform = np.asarray([[scale, 0.0, -scale * center[0]],
                                [0.0, scale, -scale * center[1]],
                                [0.0, 0.0, 1.0]], dtype=np.float64)
        homogeneous = np.column_stack((xy, np.ones(len(xy))))
        normalized = (transform @ homogeneous.T).T[:, :2]
        return normalized, transform

    src_n, ts = normalize(src)
    dst_n, td = normalize(dst)
    x, y = src_n[:, 0], src_n[:, 1]
    u, v = dst_n[:, 0], dst_n[:, 1]
    zeros = np.zeros_like(x)
    ones = np.ones_like(x)
    row1 = np.stack((-x, -y, -ones, zeros, zeros, zeros, u*x, u*y, u), axis=1)
    row2 = np.stack((zeros, zeros, zeros, -x, -y, -ones, v*x, v*y, v), axis=1)
    design = np.empty((2 * len(x), 9), dtype=np.float64)
    design[0::2] = row1
    design[1::2] = row2
    _u, _s, vh = np.linalg.svd(design, full_matrices=False)
    hn = vh[-1].reshape(3, 3)
    homography = np.linalg.inv(td) @ hn @ ts
    norm = homography[2, 2]
    if abs(norm) < 1e-10:
        norm = np.linalg.norm(homography)
    if not np.isfinite(norm) or abs(norm) < 1e-12:
        raise ValueError("Homography fit is singular")
    homography /= norm
    if not np.isfinite(homography).all() or abs(np.linalg.det(homography)) < 1e-12:
        raise ValueError("Homography fit is singular or non-finite")
    return homography


def _homography_apply(h: np.ndarray, xy: np.ndarray) -> np.ndarray:
    points = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ np.asarray(h, dtype=np.float64).T
    den = homogeneous[:, 2]
    if np.any(np.abs(den) < 1e-10):
        raise ValueError("Homography maps a requested point to infinity")
    out = homogeneous[:, :2] / den[:, None]
    if not np.isfinite(out).all():
        raise ValueError("Homography projection produced non-finite points")
    return out


def _estimate_focal_length_px(h: np.ndarray, image_width: float,
                              image_height: float, principal_point=None) -> tuple[float | None, float]:
    """Estimate f from orthogonal grid vanishing points; return (f, solution_valid)."""
    cx, cy = ((image_width / 2.0, image_height / 2.0)
              if principal_point is None else map(float, principal_point))
    v1h = np.asarray(h, dtype=np.float64)[:, 0]
    v2h = np.asarray(h, dtype=np.float64)[:, 1]
    # A vanishing point too close to infinity makes the orthogonality equation
    # unable to constrain focal length. Do not substitute an arbitrary focal prior.
    def finite_vp(v):
        if abs(float(v[2])) <= 1e-8 * max(float(np.linalg.norm(v)), 1.0):
            return None
        q = v[:2] / v[2]
        return q if np.isfinite(q).all() else None
    v1 = finite_vp(v1h)
    v2 = finite_vp(v2h)
    f2 = None if v1 is None or v2 is None else -float(np.dot(v1 - [cx, cy], v2 - [cx, cy]))
    max_dim = max(image_width, image_height)
    if f2 is not None and np.isfinite(f2) and f2 > 0.0:
        f = float(np.sqrt(f2))
        if 0.20 * max_dim <= f <= 8.0 * max_dim:
            return f, 1.0
    return None, 0.0


def _decompose_grid_homography(h: np.ndarray, focal_px: float,
                               image_width: float, image_height: float,
                               principal_point=None, normal_orientation: float = 1.0):
    """Recover camera centre in (column,row,z-down) grid-cell coordinates."""
    cx, cy = ((image_width / 2.0, image_height / 2.0)
              if principal_point is None else map(float, principal_point))
    k = np.asarray([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]])
    b = np.linalg.inv(k) @ np.asarray(h, dtype=np.float64)
    n1, n2 = float(np.linalg.norm(b[:, 0])), float(np.linalg.norm(b[:, 1]))
    if min(n1, n2) < 1e-10:
        raise ValueError("Degenerate homography axes")
    scale = 2.0 / (n1 + n2)
    # Pick the projective sign for which the board is in front of the camera.
    candidates = []
    for lam in (scale, -scale):
        # The polar/SVD projection treats both grid axes symmetrically. A
        # one-sided Gram-Schmidt step makes the inferred pose depend on which
        # axis happens to be called column after 90-degree augmentation.
        axis_matrix = lam * b[:, :2]
        uu, _ss, vvh = np.linalg.svd(axis_matrix, full_matrices=False)
        orthogonal_axes = uu @ vvh
        r1, r2 = orthogonal_axes[:, 0], orthogonal_axes[:, 1]
        r3 = np.cross(r1, r2)
        rotation = np.column_stack((r1, r2, r3))
        translation = lam * b[:, 2]
        camera_center = -rotation.T @ translation
        depth = float(translation[2])  # the grid origin itself must be in front
        # The z basis is chosen to keep (column,row,z) right-handed. A single
        # grid-index reflection reverses its physical up/down orientation; track
        # that parity explicitly so horizontal/vertical augmentation remains exact.
        if depth > 1e-6 and camera_center[2] * normal_orientation < -1e-6:
            candidates.append((camera_center, rotation, translation))
    if not candidates:
        raise ValueError("Could not orient the homography as a camera above the board")
    return candidates[0]


def _brown_distort(points, k1, k2, p1, p2, center, scale):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    x = (pts[:, 0] - center[0]) / scale
    y = (pts[:, 1] - center[1]) / scale
    r2 = x*x + y*y
    radial = 1.0 + k1*r2 + k2*r2*r2
    xd = x*radial + 2*p1*x*y + p2*(r2 + 2*x*x)
    yd = y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y
    return np.stack((xd*scale + center[0], yd*scale + center[1]), axis=1)


def _brown_undistort(points, k1, k2, p1, p2, center, scale):
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    xd = (pts[:, 0] - center[0]) / scale
    yd = (pts[:, 1] - center[1]) / scale
    x, y = xd.copy(), yd.copy()
    for _ in range(18):
        r2 = x*x + y*y
        radial = 1.0 + k1*r2 + k2*r2*r2
        radial = np.where(np.abs(radial) < 0.2, np.where(radial < 0, -0.2, 0.2), radial)
        tx = 2*p1*x*y + p2*(r2 + 2*x*x)
        ty = p1*(r2 + 2*y*y) + 2*p2*x*y
        x = (xd - tx) / radial
        y = (yd - ty) / radial
    return np.stack((x*scale + center[0], y*scale + center[1]), axis=1)


def raised_center_parallax_features(homography_undistorted: np.ndarray,
                                    board_size: int,
                                    image_width: int | float,
                                    image_height: int | float,
                                    distortion: dict | None = None,
                                    principal_point=None,
                                    distortion_center=None,
                                    distortion_scale=None,
                                    *,
                                    component_mode: str = "displacement") -> np.ndarray:
    """Calculate [col_component, row_component, shift_magnitude, parallax_valid].

    ``component_mode='displacement'`` returns signed rectified-grid displacement
    components in cells (schema v3). ``component_mode='unit'`` returns a unit
    direction for backward compatibility with schema v2.

    ``homography_undistorted`` maps (column,row) grid indices to ideal source
    image pixels. The camera is calibrated from orthogonal grid vanishing points,
    not Blender pose metadata. A stone centre is assumed 0.15 cell above the
    board. Brown-Conrady distortion is applied and inverted before the elevated
    point is mapped back through the board-plane inverse homography.
    """
    if component_mode not in ("unit", "displacement"):
        raise ValueError("component_mode must be 'unit' or 'displacement'")
    n = int(board_size)
    width, height = float(image_width), float(image_height)
    hmat = np.asarray(homography_undistorted, dtype=np.float64)
    if hmat.shape != (3, 3) or not np.isfinite(hmat).all() or abs(np.linalg.det(hmat)) < 1e-12:
        raise ValueError("homography_undistorted must be a finite, invertible 3x3 matrix")
    principal = ((width / 2.0, height / 2.0) if principal_point is None
                 else tuple(map(float, principal_point)))
    focal, solution_valid = _estimate_focal_length_px(hmat, width, height, principal)
    mid_rc = np.asarray([[(n - 1) / 2.0, (n - 1) / 2.0],
                         [(n - 1) / 2.0 + 1e-3, (n - 1) / 2.0],
                         [(n - 1) / 2.0, (n - 1) / 2.0 + 1e-3]], dtype=np.float64)
    mid_xy = _homography_apply(hmat, mid_rc)
    col_tangent = mid_xy[1] - mid_xy[0]
    row_tangent = mid_xy[2] - mid_xy[0]
    orientation_cross = float(col_tangent[0] * row_tangent[1]
                              - col_tangent[1] * row_tangent[0])
    normal_orientation = 1.0 if orientation_cross >= 0.0 else -1.0
    # When a vanishing point is at/near infinity, the grid cannot determine
    # focal length under our assumptions. Do not feed a guessed focal length
    # or fabricated pose to the classifier: expose absence as four exact zeros.
    if solution_valid <= 0.0:
        return np.zeros((4, n, n), dtype=np.float32)
    try:
        camera_center, rotation, translation = _decompose_grid_homography(
            hmat, focal, width, height, principal, normal_orientation)
    except (ValueError, np.linalg.LinAlgError):
        # Some nearly affine or nonphysical legacy/synthetic lattices do not
        # identify a camera above an orthogonal plane. Leave parallax unknown.
        return np.zeros((4, n, n), dtype=np.float32)
    effects = distortion or {}
    k1 = float(effects.get("k1", 0.0)); k2 = float(effects.get("k2", 0.0))
    p1 = float(effects.get("p1", 0.0)); p2 = float(effects.get("p2", 0.0))
    center = ((width - 1.0) / 2.0, (height - 1.0) / 2.0) if distortion_center is None else tuple(map(float, distortion_center))
    scale = (0.5 * max(width, height) if distortion_scale is None else float(distortion_scale))
    if scale <= 0 or not np.isfinite([k1, k2, p1, p2, scale, *center, *principal]).all():
        raise ValueError("Invalid lens distortion or camera calibration parameters")

    rr, cc = np.mgrid[0:n, 0:n]
    grid = np.column_stack((cc.reshape(-1), rr.reshape(-1)))
    # Project the ground-plane point and the raised stone centre through the
    # *same* decomposed camera pose. _decompose_grid_homography orthogonalizes
    # the two grid axes to obtain a physically valid rotation. A noisy fitted
    # homography therefore need not be reproduced exactly by K[R|t]. If the
    # ground point were instead projected directly through hmat while the
    # raised point used K[R|t], that pose/homography residual would be counted
    # as stone-height parallax. On real fitted grids this can create a false
    # displacement approaching an entire grid cell.
    ground = np.column_stack((grid, np.zeros(len(grid), dtype=np.float64)))
    raised = np.column_stack((grid, np.full(len(grid), -normal_orientation * STONE_CENTER_HEIGHT_CELLS)))
    ground_camera_points = ground @ rotation.T + translation[None, :]
    raised_camera_points = raised @ rotation.T + translation[None, :]
    if (np.any(ground_camera_points[:, 2] <= 1e-8)
            or np.any(raised_camera_points[:, 2] <= 1e-8)):
        raise ValueError("Ground or raised stone centres project behind the estimated camera")
    intrinsic = np.asarray([[focal, 0, principal[0]],
                            [0, focal, principal[1]],
                            [0, 0, 1.0]], dtype=np.float64)
    ground_homogeneous = ground_camera_points @ intrinsic.T
    raised_homogeneous = raised_camera_points @ intrinsic.T
    base_ideal = ground_homogeneous[:, :2] / ground_homogeneous[:, 2, None]
    raised_ideal = raised_homogeneous[:, :2] / raised_homogeneous[:, 2, None]

    # Pass both points through the same calibrated lens model, then undo it
    # before mapping through the fitted board-plane inverse homography. The
    # displacement is the difference between their rectified coordinates, not
    # the absolute raised-point coordinate relative to an assumed exact H.
    base_distorted = _brown_distort(base_ideal, k1, k2, p1, p2, center, scale)
    raised_distorted = _brown_distort(raised_ideal, k1, k2, p1, p2, center, scale)
    base_undistorted = _brown_undistort(base_distorted, k1, k2, p1, p2, center, scale)
    raised_undistorted = _brown_undistort(raised_distorted, k1, k2, p1, p2, center, scale)
    inverse_h = np.linalg.inv(hmat)
    base_grid = _homography_apply(inverse_h, base_undistorted)
    raised_grid = _homography_apply(inverse_h, raised_undistorted)
    displacement = raised_grid - base_grid
    magnitude = np.linalg.norm(displacement, axis=1)
    unit = np.zeros_like(displacement)
    valid = np.isfinite(magnitude) & (magnitude > 1e-8)
    unit[valid] = displacement[valid] / magnitude[valid, None]
    if component_mode == "unit":
        # Schema v2 compatibility: unit direction plus bounded magnitude.
        magnitude_feature = np.tanh(magnitude / PARALLAX_MAGNITUDE_SCALE_CELLS)
        vector = unit
    else:
        # Schema v3: preserve the actual signed displacement in cell units.
        # Magnitude is also supplied explicitly, in the same physical units.
        magnitude_feature = magnitude
        vector = displacement
    solution_valid_map = np.full((len(grid),), 1.0, dtype=np.float64)
    output = np.column_stack((vector, magnitude_feature, solution_valid_map))
    result = output.reshape(n, n, 4).transpose(2, 0, 1).astype(np.float32)
    if not np.isfinite(result).all():
        raise RuntimeError("Raised-stone parallax calculation produced non-finite features")
    return result


def projection_geometry_features(grid_xy, image_width: int | float,
                                 image_height: int | float, *,
                                 homography_undistorted: np.ndarray | None = None,
                                 distortion: dict | None = None,
                                 principal_point=None,
                                 distortion_center=None,
                                 distortion_scale=None,
                                 schema_version: int = GEOMETRY_SCHEMA_VERSION) -> np.ndarray:
    """Return geometry features shaped ``[C,N,N]`` for the requested schema.

    Schemas v2 and v3 use the physical parallax model. Schema v2 preserves
    unit direction/soft-normalized magnitude; schema v3 returns signed vector
    components and magnitude in cell units. Pass the ideal homography when available.
    If omitted, it is fitted from ``grid_xy`` (which must then be undistorted).
    The input ``grid_xy`` provides observed projected column/row pitch,
    overall image scale, and local axis cosine; the ideal homography and lens
    parameters supply the physical raised-centre displacement calculation.
    """
    points, n, width, height = _validate_grid(grid_xy, image_width, image_height)
    version = int(schema_version)
    if version == LEGACY_GEOMETRY_SCHEMA_VERSION:
        return legacy_projection_geometry_features(points, width, height)
    if version not in (UNIT_PARALLAX_GEOMETRY_SCHEMA_VERSION, GEOMETRY_SCHEMA_VERSION):
        raise ValueError(f"Unsupported geometry schema version {version}; supported: 1, 2, {GEOMETRY_SCHEMA_VERSION}")
    base, col_vec, row_vec = _base_grid_features(points, width, height)
    hmat = (fit_homography_from_grid_points(points) if homography_undistorted is None
            else np.asarray(homography_undistorted, dtype=np.float64))
    parallax = raised_center_parallax_features(
        hmat, n, width, height, distortion=distortion,
        principal_point=principal_point,
        distortion_center=distortion_center,
        distortion_scale=distortion_scale,
        component_mode=("unit" if version == UNIT_PARALLAX_GEOMETRY_SCHEMA_VERSION else "displacement"))
    result = np.concatenate((base, parallax), axis=0).astype(np.float32)
    if result.shape != (GEOMETRY_CHANNELS, n, n) or not np.isfinite(result).all():
        raise RuntimeError("Projection geometry v2 feature calculation produced an invalid tensor")
    return result
