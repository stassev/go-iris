# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Shared board-size-aware heatmap candidate budget.

The legacy v19.34 training evaluator allowed at most twice the number of
possible board intersections, with a floor of 162 candidates. Reuse that
policy in both training metrics and production lattice decoding so small
boards are not swamped by a fixed 600/800-point candidate budget.
"""
from __future__ import annotations

import math

SUPPORTED_BOARD_SIZES = (9, 13, 19)
MIN_GRID_PEAK_BUDGET = 162
GRID_PEAK_MULTIPLIER = 2


def parse_grid_peak_multipliers(text: str | None) -> dict[int, float] | None:
    """Parse an optional per-size override such as ``9:1.75,13:1.25,19:1.25``.

    ``None`` preserves the established production policy max(2*N^2, 162).
    Overrides intentionally have no 162-point floor: the purpose is to allow
    controlled experiments below the historical ceiling for 9x9 boards.
    """
    if text is None or not str(text).strip():
        return None
    result: dict[int, float] = {}
    for token in str(text).split(","):
        token = token.strip()
        if not token:
            continue
        try:
            key, value = token.replace("=", ":").split(":", 1)
            n, multiplier = int(key.strip()), float(value.strip())
        except Exception as exc:
            raise ValueError(
                "Candidate multipliers must look like '9:1.75,13:1.25,19:1.25'"
            ) from exc
        if n not in SUPPORTED_BOARD_SIZES:
            raise ValueError(f"Unsupported board size in candidate multipliers: {n}")
        if n in result:
            raise ValueError(f"Duplicate candidate multiplier for board size {n}")
        if not math.isfinite(multiplier) or not 0.5 <= multiplier <= 2.0:
            raise ValueError("Candidate multipliers must be finite and between 0.5 and 2.0")
        result[n] = multiplier
    if set(result) != set(SUPPORTED_BOARD_SIZES):
        missing = sorted(set(SUPPORTED_BOARD_SIZES) - set(result))
        raise ValueError(f"Candidate multiplier override must specify all board sizes; missing {missing}")
    return result


def grid_peak_budget(board_size: int, multipliers: dict[int, float] | None = None) -> int:
    """Return the established budget or an explicit per-size experimental override.

    Defaults remain max(2*N^2, 162): 162, 338, or 722 for 9/13/19 boards.
    When ``multipliers`` is supplied, return ceil(multiplier[N] * N^2), with
    a tiny 12-point safety floor. Training and phase-loss callers omit the
    argument and therefore retain their existing behavior.
    """
    n = int(board_size)
    if n not in SUPPORTED_BOARD_SIZES:
        raise ValueError(f"Unsupported board size {board_size!r}; expected one of {SUPPORTED_BOARD_SIZES}")
    if multipliers is None:
        return max(GRID_PEAK_MULTIPLIER * n * n, MIN_GRID_PEAK_BUDGET)
    if n not in multipliers:
        raise ValueError(f"Candidate multiplier override missing board size {n}")
    multiplier = float(multipliers[n])
    if not math.isfinite(multiplier) or not 0.5 <= multiplier <= 2.0:
        raise ValueError("Candidate multipliers must be finite and between 0.5 and 2.0")
    return max(12, int(math.ceil(multiplier * n * n)))
