# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Inference-time image geometry helpers for the 19.34.3 detector.

Training datasets and ROI caches live under ``training/``. This small module
contains only the tensor-coordinate transforms needed by production inference.
"""
from __future__ import annotations

import cv2
import numpy as np

INPUT_SIZE = 512


def letterbox_rgb(rgb: np.ndarray, size: int = INPUT_SIZE, fill: int = 18):
    """Resize an RGB image to a square without changing its aspect ratio."""
    h, w = rgb.shape[:2]
    if h < 2 or w < 2:
        raise ValueError(f"Invalid image shape {rgb.shape}")
    scale = min(size / float(w), size / float(h))
    rw = max(1, int(round(w * scale)))
    rh = max(1, int(round(h * scale)))
    resized = cv2.resize(
        rgb, (rw, rh),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )
    left = (size - rw) // 2
    top = (size - rh) // 2
    canvas = np.full((size, size, 3), fill, dtype=np.uint8)
    canvas[top:top + rh, left:left + rw] = resized
    transform = {
        "scale": scale, "left": left, "top": top,
        "resized_width": rw, "resized_height": rh,
        "source_width": w, "source_height": h, "canvas_size": size,
    }
    return canvas, transform


def map_points_to_canvas(points, transform):
    points = np.asarray(points, dtype=np.float32)
    result = points.copy()
    result[..., 0] = points[..., 0] * transform["scale"] + transform["left"]
    result[..., 1] = points[..., 1] * transform["scale"] + transform["top"]
    return result
