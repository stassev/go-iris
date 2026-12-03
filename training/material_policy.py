# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Physically bounded, reproducible material-sampling policies.

Color values are Blender shader-linear RGB, not display-referred sRGB. Black-stone
base colors intentionally stay very close to zero; specular/coat parameters, not a
colored diffuse base, provide the stone's visible lustre and highlights.
"""
from __future__ import annotations

# (name, low/mid/high RGBA stops, relative sampling weight)
WOOD_PALETTES = (
    ("medium_oak", ((0.10, 0.045, 0.014, 1), (0.32, 0.145, 0.038, 1), (0.57, 0.29, 0.085, 1)), 20),
    ("classic_oak", ((0.13, 0.060, 0.018, 1), (0.39, 0.19, 0.055, 1), (0.68, 0.38, 0.12, 1)), 24),
    ("warm_brown", ((0.15, 0.065, 0.020, 1), (0.40, 0.18, 0.048, 1), (0.69, 0.35, 0.105, 1)), 22),
    ("golden_brown", ((0.18, 0.085, 0.025, 1), (0.46, 0.24, 0.065, 1), (0.78, 0.49, 0.17, 1)), 18),
    ("light_maple", ((0.22, 0.13, 0.045, 1), (0.56, 0.37, 0.15, 1), (0.90, 0.73, 0.46, 1)), 14),
    # Deliberately rare: based on warm yellow/orange faux-wood magnetic travel boards.
    ("yellow_faux_wood", ((0.25, 0.16, 0.055, 1), (0.57, 0.36, 0.115, 1), (0.82, 0.62, 0.26, 1)), 5),
)


def sample_wood_palette(rng):
    """Return one (name, three color stops) using palette weights."""
    selected = rng.choices(WOOD_PALETTES, weights=[item[2] for item in WOOD_PALETTES], k=1)[0]
    return selected[0], selected[1]


def sample_board_thickness(rng, grid_pitch_model_units: float = 0.1):
    """Sample a Go-board thickness across thin tabletop and thick floor-board styles.

    The model scale is 0.1 units per nominal 22 mm grid pitch. Thickness is
    uniform per board, but varies between boards; the top playing surface remains
    at z=0 so grid labels and stone geometry are unaffected.

    Returns (profile_name, thickness_mm, thickness_model_units).
    """
    u = float(rng.random())
    if u < 0.35:
        profile, low, high = "thin_tabletop", 10.0, 22.0
    elif u < 0.78:
        profile, low, high = "standard_tabletop", 22.0, 42.0
    else:
        profile, low, high = "thick_floor_board", 42.0, 70.0
    thickness_mm = float(rng.uniform(low, high))
    model_units = thickness_mm * float(grid_pitch_model_units) / 22.0
    return profile, thickness_mm, model_units


def sample_wood_grain_orientation(rng):
    """Sample a texture orientation/cut for a board's top wood surface.

    ``along_grain`` is the usual longitudinal grain, ``cross_grain`` runs
    perpendicular to it, ``diagonal_grain`` supplies angled cuts, and
    ``end_grain`` uses irregular growth-ring texture rather than long bands.
    Returns (orientation, rotation_radians).
    """
    import math
    u = float(rng.random())
    if u < 0.55:
        return "along_grain", float(rng.uniform(-0.08, 0.08))
    if u < 0.80:
        return "cross_grain", float(math.pi / 2.0 + rng.uniform(-0.10, 0.10))
    if u < 0.93:
        sign = -1.0 if rng.random() < 0.5 else 1.0
        return "diagonal_grain", float(sign * rng.uniform(math.pi / 6.0, math.pi / 3.0))
    return "end_grain", float(rng.uniform(0.0, math.pi))


def sample_board_surface(rng):
    """Moderate sealed-wood sheen; deliberately excludes sharp glass-like coat."""
    return {
        "roughness": rng.uniform(0.30, 0.64),
        "coat": rng.uniform(0.0, 0.10),
        "coat_roughness": rng.uniform(0.18, 0.40),
        "specular": rng.uniform(0.22, 0.42),
    }


def sample_black_stone_base_color(rng):
    """Near-black, neutral linear RGB; lustre must come from reflection, not gray pigment.

    These values are intentionally darker than v11. In the renderer, matte black
    stones also receive a lower specular level, preventing a broad white highlight
    from making the whole stone look gray under large-area lighting.
    """
    base = rng.uniform(0.00004, 0.00055)
    # Tiny channel variation avoids mathematical identity without imparting a
    # visible blue/brown/purple tint. Values are Blender linear-light RGB.
    return tuple(base * rng.uniform(0.97, 1.03) for _ in range(3))


BLACK_STONE_SPECULAR_RANGES = {
    # Matte black must read as black first; roughness and low specularity prevent
    # a broad gray sheen. Glossy finishes retain enough specular response for lustre.
    "matte": (0.08, 0.18),
    "satin": (0.16, 0.30),
    "glossy": (0.30, 0.44),
    "mirror": (0.42, 0.52),
}


def sample_black_stone_specular(finish, rng):
    """Sample finish-dependent specular response for neutral-black Go stones."""
    if finish not in BLACK_STONE_SPECULAR_RANGES:
        raise ValueError(f"Unknown black-stone finish: {finish!r}")
    low, high = BLACK_STONE_SPECULAR_RANGES[finish]
    return float(rng.uniform(low, high))


def sample_white_stone_base_color(rng):
    """Near-white neutral or subtly warm/cool linear RGB with a tiny tint."""
    base = rng.uniform(0.79, 0.93)
    tint = rng.choice(("neutral", "warm", "cool"))
    if tint == "warm":
        factors = (1.0, rng.uniform(0.985, 0.998), rng.uniform(0.965, 0.985))
    elif tint == "cool":
        factors = (rng.uniform(0.975, 0.991), rng.uniform(0.987, 0.999), 1.0)
    else:
        factors = tuple(rng.uniform(0.987, 1.0) for _ in range(3))
    return tuple(base * f for f in factors)

# A finish is sampled once per color set on a rendered board, never per stone.
STONE_FINISH_WEIGHTS = (
    ("matte", 0.22),
    ("satin", 0.34),
    ("glossy", 0.30),
    ("mirror", 0.14),
)


def sample_white_stone_specular(finish, rng):
    """Sample white-stone specular response independently by finish class."""
    ranges = {
        "matte": (0.10, 0.22),
        "satin": (0.17, 0.34),
        "glossy": (0.30, 0.48),
        "mirror": (0.42, 0.58),
    }
    if finish not in ranges:
        raise ValueError(f"Unknown white-stone finish: {finish!r}")
    low, high = ranges[finish]
    return float(rng.uniform(low, high))


def sample_board_stone_materials(rng, black_materials, white_materials):
    """Select one internally uniform black set and one internally uniform white set.

    The black and white sets independently choose their finish class and their
    material variant. Every black stone on the board uses the returned black
    material; every white stone uses the returned white material. The two sets
    may therefore differ in roughness, coating, coat roughness, specular response,
    and pigment. Stone construction and dimensions are deliberately *not* chosen
    here: the renderer samples those once per board and shares them between colors.

    ``rng`` is a NumPy Generator.
    """
    names = [name for name, _weight in STONE_FINISH_WEIGHTS]
    weights = [weight for _name, weight in STONE_FINISH_WEIGHTS]

    def choose_for_color(materials_by_finish, color_name):
        finish = str(rng.choice(names, p=weights))
        choices = materials_by_finish.get(finish, [])
        if not choices:
            raise ValueError(f"No {color_name} materials for finish {finish!r}")
        material = choices[int(rng.integers(0, len(choices)))]
        return finish, material

    black_finish, black = choose_for_color(black_materials, "black")
    white_finish, white = choose_for_color(white_materials, "white")
    return black_finish, white_finish, black, white


# The renderer's x grid pitch is 0.1 model units and represents a nominal
# 22 mm physical grid pitch. Stone thickness is sampled in millimeters and
# converted with this fixed scale; it must not change when y-pitch aspect ratio
# varies slightly from board to board.
NOMINAL_GRID_PITCH_MODEL_UNITS = 0.1
NOMINAL_GRID_PITCH_MM = 22.0

# Commercial double-convex slate/shell size options. Thickness is the Japanese
# stone size (go number) dimension; common grades cluster around 8.8–10.1 mm.
# The thicker 10.4–12.8 mm options are intentionally possible but uncommon.
DOUBLE_CONVEX_THICKNESS_OPTIONS_MM = (
    7.0, 7.5, 8.0, 8.4, 8.8, 9.2, 9.5, 9.8, 10.1,
    10.4, 10.7, 11.0, 11.3, 11.6, 11.9, 12.2, 12.5, 12.8,
)
DOUBLE_CONVEX_THICKNESS_WEIGHTS = (
    2.0, 3.0, 5.0, 7.0, 13.0, 15.0, 12.0, 13.0, 13.0,
    5.0, 3.0, 3.0, 2.0, 1.5, 1.5, 0.5, 0.25, 0.25,
)

# Single-convex / flat-backed stones are typically much thinner. Commercial
# examples include 6.0 mm and 6.3 mm Yunzi/ceramic/shell stones; the broader
# 5–7 mm range covers thinner and thicker common variants.
SINGLE_CONVEX_THICKNESS_OPTIONS_MM = (5.0, 5.5, 6.0, 6.3, 6.5, 7.0)
SINGLE_CONVEX_THICKNESS_WEIGHTS = (6.0, 12.0, 32.0, 28.0, 14.0, 8.0)


def sample_stone_thickness_mm(profile: str, rng) -> float:
    """Sample one realistic physical thickness for a board's stone set.

    Values are sampled from commercially plausible size options rather than a
    continuous per-stone distribution. The caller samples once per board and
    shares the result across every black and white stone on that board.
    """
    if profile == "convex_convex":
        values = DOUBLE_CONVEX_THICKNESS_OPTIONS_MM
        weights = DOUBLE_CONVEX_THICKNESS_WEIGHTS
    elif profile == "flat_convex":
        values = SINGLE_CONVEX_THICKNESS_OPTIONS_MM
        weights = SINGLE_CONVEX_THICKNESS_WEIGHTS
    else:
        raise ValueError(f"Unknown Go stone profile: {profile!r}")
    weight_sum = sum(weights)
    probabilities = [weight / weight_sum for weight in weights]
    return float(rng.choice(values, p=probabilities))


def sample_board_stone_geometry(rng, grid_pitch: float):
    """Sample construction, radius, height, and physical thickness once per board.

    All stones on one rendered board share the returned profile, radius and
    height regardless of color. Thickness varies between boards, with separate
    realistic ranges for double-convex and single-convex constructions.

    ``grid_pitch`` controls radius in model units. The renderer's nominal x
    pitch (0.1 model units) represents 22 mm, so absolute stone height uses that
    fixed scale rather than the small randomized x/y aspect-ratio differences.

    Returns (profile, radius_model_units, height_model_units, thickness_mm).
    """
    profile = str(rng.choice(("convex_convex", "flat_convex")))
    radius = float(grid_pitch * rng.uniform(0.425, 0.445))
    thickness_mm = sample_stone_thickness_mm(profile, rng)
    height = float(thickness_mm * NOMINAL_GRID_PITCH_MODEL_UNITS / NOMINAL_GRID_PITCH_MM)
    return profile, radius, height, thickness_mm
