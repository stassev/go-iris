# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Board-level appearance sampling for realistic Go grid marks."""
from __future__ import annotations


GRID_LINE_WIDTH_SCALES = (1.0, 1.3, 1.75, 2.0, 3.0)
GRID_LINE_WIDTH_WEIGHTS = (0.58, 0.20, 0.10, 0.09, 0.03)

# Shader-linear colors. All are dark enough to remain plausible grid marks;
# variation represents near-black lacquer, dark-brown lacquer and older ink.
GRID_LINE_TONES = (
    ("near_black_lacquer", (0.012, 0.008, 0.004), 0.24),
    ("dark_brown_lacquer", (0.035, 0.016, 0.006), 0.56),
    ("brown_ink", (0.060, 0.027, 0.010), 0.20),
)


def choose_grid_line_style(rng) -> dict:
    """Sample one consistent grid-line appearance for a whole board image.

    The normal line width is about 0.92 mm at a nominal 22 mm grid pitch. A
    small tail allows 2x and 3x thicker lines, which occur on some travel/printed
    boards and are useful hard cases for stone detection. Height varies between
    almost-flush ink and slightly raised lacquer lines, but stays constant over
    the entire board.
    """
    width_index = int(rng.choice(len(GRID_LINE_WIDTH_SCALES),
                                 p=GRID_LINE_WIDTH_WEIGHTS))
    width_scale = float(GRID_LINE_WIDTH_SCALES[width_index])
    tone_weights = [row[2] for row in GRID_LINE_TONES]
    tone_index = int(rng.choice(len(GRID_LINE_TONES),
                                p=[w / sum(tone_weights) for w in tone_weights]))
    tone_name, color, _tone_weight = GRID_LINE_TONES[tone_index]
    profile_u = float(rng.random())
    if profile_u < 0.32:
        height_scale = float(rng.uniform(0.15, 0.45))
        profile = "nearly_flush_ink"
    elif profile_u < 0.84:
        height_scale = float(rng.uniform(0.55, 1.15))
        profile = "slightly_raised_lacquer"
    else:
        height_scale = float(rng.uniform(1.15, 1.65))
        profile = "raised_lacquer"
    return {
        "width_scale": width_scale,
        "tone_name": str(tone_name),
        "color_linear": tuple(float(c) for c in color),
        "roughness": float(rng.uniform(0.42, 0.82)),
        "height_scale": height_scale,
        "height_profile": profile,
    }


# Preserve the legacy 10% chance of an intentionally dense state in baseline
# and ordinary hard-profile renders. Dense-crowded, white-crowded and
# black-crowded use explicit size-calibrated samplers; the color-specific variants
# keep moderate global color imbalance and stronger local same-color clusters.
DENSE_STATE_OVERRIDE_PROBABILITY = 0.10
