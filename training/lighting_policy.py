# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic, Blender-independent policies for synthetic scene lighting."""
from __future__ import annotations

import math


def choose_lighting_profile(rng) -> str:
    """Return diffuse-gradient scenes often enough to prevent a specular shortcut.

    ``diffuse_gradient`` scenes use large area lights and broad world fill; neither
    the 3-D render nor the post-render augmentation adds localized spotlight patches.
    ``mixed_specular`` scenes keep smaller area lights capable of producing genuine
    stone/board reflections, with occasional mild local illumination variation.
    """
    return "diffuse_gradient" if float(rng.random()) < 0.40 else "mixed_specular"


def choose_color_temperature(rng) -> tuple[str, int, tuple[float, float, float]]:
    """Sample a restrained warm/neutral/cool illuminant and return linear RGB tint.

    Output tuple is (class, temperature_kelvin, linear-RGB tint). The tint is blended
    toward neutral white, because the goal is believable room lighting, not strongly
    orange or blue monochromatic scenes. Blender shader/light colors use linear RGB.
    """
    u = float(rng.random())
    if u < 0.28:
        kind = "warm"
        kelvin = int(round(rng.uniform(2700, 3600)))
    elif u < 0.72:
        kind = "neutral"
        kelvin = int(round(rng.uniform(3900, 5600)))
    else:
        kind = "cool"
        kelvin = int(round(rng.uniform(6800, 8200)))

    # Common approximate black-body sRGB conversion, then convert sRGB to linear.
    temp = kelvin / 100.0
    if temp <= 66:
        red = 255.0
        green = 99.4708025861 * math.log(temp) - 161.1195681661
        blue = 0.0 if temp <= 19 else 138.5177312231 * math.log(temp - 10.0) - 305.0447927307
    else:
        red = 329.698727446 * ((temp - 60.0) ** -0.1332047592)
        green = 288.1221695283 * ((temp - 60.0) ** -0.0755148492)
        blue = 255.0
    srgb = [max(0.0, min(1.0, c / 255.0)) for c in (red, green, blue)]

    def to_linear(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    rgb_linear = [to_linear(c) for c in srgb]
    blend = {"warm": 0.36, "neutral": 0.10, "cool": 0.30}[kind]
    # Blend toward neutral white: strong enough to provide warm/cool examples,
    # but the neutral temperature band should stay visibly close to white.
    mixed = [1.0 + blend * (c - 1.0) for c in rgb_linear]
    maxv = max(mixed)
    mixed = [c / maxv for c in mixed]
    return kind, kelvin, tuple(float(max(0.0, min(1.0, c))) for c in mixed)
