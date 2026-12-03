# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-Python profile definitions shared by the curriculum driver and Blender renderer."""
from __future__ import annotations

TARGETED_PROFILES = ("shadow", "oblique", "underexposed", "dim", "very-dim", "white-crowded")
# Black-crowded is a separate ordinary-training tranche in the original v1.7 curriculum. It belongs
# in the independent challenge cycle as well, so color-dominant crowding is
# tested in both directions rather than inferred from mixed random states.
CHALLENGE_PROFILES = (*TARGETED_PROFILES[:5], "dense-crowded", *TARGETED_PROFILES[5:], "black-crowded")


def resolve_generation_profile(requested_profile: str, image_index: int) -> str:
    """Resolve a challenge render to a reproducible cycle through all hard profiles."""
    if requested_profile != "challenge":
        return requested_profile
    if image_index < 0:
        raise ValueError("image_index must be non-negative")
    return CHALLENGE_PROFILES[image_index % len(CHALLENGE_PROFILES)]
