# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Board-size-independent rectification framing and patch geometry."""
from __future__ import annotations

import math

RECTIFIED_SIZE = 512
DEFAULT_BORDER_CELLS = 2.75  # 2.75 cells on each side (5.5 extra intervals total)
DEFAULT_PATCH_SPAN_CELLS = 2.3333333333333335
DEFAULT_PATCH_INPUT_SIZE = 57


def rectified_grid_geometry(board_size: int, border_cells: float = DEFAULT_BORDER_CELLS,
                            rectified_size: int = RECTIFIED_SIZE) -> tuple[float, float, float]:
    """Return first/last grid centres and pixel pitch for a fixed per-side cell-unit border.

    ``border_cells`` is the margin on EACH side. The default 2.75 means 5.5
    extra grid-cell intervals total: 2.75 cells on the left/top and right/bottom. The canvas
    has ``board_size - 1 + 2*border_cells`` intervals.
    Pixel coordinates span [0, rectified_size-1].
    """
    n = int(board_size)
    border = float(border_cells)
    size = int(rectified_size)
    if n not in (9, 13, 19):
        raise ValueError(f"Unsupported board size: {n}")
    if not math.isfinite(border) or border <= 0.0 or border > 10.0:
        raise ValueError("border_cells must be finite and in (0, 10]")
    if size < 64:
        raise ValueError("rectified_size must be at least 64 pixels")
    intervals = (n - 1) + 2.0 * border
    pitch = (size - 1.0) / intervals
    first = border * pitch
    last = (border + n - 1.0) * pitch
    return float(first), float(last), float(pitch)


def nearest_odd_pixels(value: float, minimum: int = 3) -> int:
    """Nearest odd positive integer pixel width (ties choose the smaller width)."""
    x = float(value)
    if not math.isfinite(x) or x <= 0:
        raise ValueError("pixel width must be finite and positive")
    lower = max(minimum if minimum % 2 else minimum + 1, int(math.floor(x)))
    if lower % 2 == 0:
        lower -= 1
    upper = lower + 2
    chosen = lower if abs(x - lower) <= abs(upper - x) else upper
    return max(minimum if minimum % 2 else minimum + 1, chosen)
