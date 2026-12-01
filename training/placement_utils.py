# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Physical, bounded placement jitter for synthetic Go stones (NumPy only)."""
from __future__ import annotations

import math
import numpy as np


def nonoverlap_jitter(state, spacing_x, spacing_y, radii, max_fraction, rng,
                      clearance_fraction=0.002, max_passes=160):
    """Return (rows, cols, 2) XY offsets with bounded jitter and no XY overlap.

    Offsets are sampled from a disk, then adjacent occupied stones are relaxed
    apart while remaining within ``max_fraction * min(spacing_x, spacing_y)``
    of their own grid points. Relaxation makes neighboring stones move together
    when necessary, resembling a packed row being nudged by placement. A rare
    globally-shrunk fallback guarantees that constraints are met if the random
    target is too crowded.

    This checks physical circular footprints; it does not use perspective-space
    ellipses, which would be the wrong place to enforce physical non-overlap.
    """
    labels = np.asarray(state)
    if labels.ndim != 2:
        raise ValueError("state must be a 2D board")
    if spacing_x <= 0 or spacing_y <= 0 or max_fraction < 0:
        raise ValueError("spacing must be positive and max_fraction non-negative")
    radii = np.asarray(radii, dtype=np.float64)
    if radii.shape != labels.shape:
        raise ValueError("radii must have the same shape as state")
    nrows, ncols = labels.shape
    pitch = min(float(spacing_x), float(spacing_y))
    bound = float(max_fraction) * pitch
    offsets = np.zeros((nrows, ncols, 2), dtype=np.float64)
    active = labels != 0
    if bound == 0 or not active.any():
        return offsets.astype(np.float32)

    # Uniform disk sampling, not independent x/y ranges (which would permit a
    # larger radial displacement at the diagonal).
    theta = rng.uniform(0.0, 2.0 * math.pi, size=(nrows, ncols))
    rr = bound * np.sqrt(rng.random((nrows, ncols)))
    offsets[..., 0] = rr * np.cos(theta)
    offsets[..., 1] = rr * np.sin(theta)
    offsets[~active] = 0.0

    pairs = []
    for r in range(nrows):
        for c in range(ncols):
            if not active[r, c]:
                continue
            if c + 1 < ncols and active[r, c + 1]:
                pairs.append(((r, c), (r, c + 1), np.array([spacing_x, 0.0])))
            if r + 1 < nrows and active[r + 1, c]:
                pairs.append(((r, c), (r + 1, c), np.array([0.0, -spacing_y])))

    clearance = clearance_fraction * pitch

    def clamp_vec(v):
        norm = float(np.linalg.norm(v))
        if norm > bound and norm > 0:
            return v * (bound / norm)
        return v

    def relax(values):
        values = values.copy()
        for _pass in range(max_passes):
            rng.shuffle(pairs)
            max_overlap = 0.0
            for ia, ib, base_delta in pairs:
                ra, ca = ia; rb, cb = ib
                delta = base_delta + values[rb, cb] - values[ra, ca]
                dist = float(np.linalg.norm(delta))
                need = float(radii[ra, ca] + radii[rb, cb] + clearance)
                overlap = need - dist
                if overlap <= 1e-7:
                    continue
                max_overlap = max(max_overlap, overlap)
                normal = delta / max(dist, 1e-12)
                a = values[ra, ca]
                b = values[rb, cb]
                # Maximum shift for each stone along its outward normal while
                # remaining in its allowed displacement disk.
                da = float(np.dot(a, normal))
                db = float(np.dot(b, normal))
                ta = max(0.0, da + math.sqrt(max(0.0, da * da + bound * bound - float(np.dot(a, a)))))
                tb = max(0.0, -db + math.sqrt(max(0.0, db * db + bound * bound - float(np.dot(b, b)))))
                move_a = min(overlap * 0.5, ta)
                move_b = min(overlap - move_a, tb)
                if move_a + move_b < overlap:
                    extra_a = min(overlap - move_a - move_b, ta - move_a)
                    move_a += max(0.0, extra_a)
                    extra_b = min(overlap - move_a - move_b, tb - move_b)
                    move_b += max(0.0, extra_b)
                values[ra, ca] = clamp_vec(a - normal * move_a)
                values[rb, cb] = clamp_vec(b + normal * move_b)
            if max_overlap < 1e-6:
                return values, True
        return values, all_constraints_ok(values)

    def all_constraints_ok(values):
        for ia, ib, base_delta in pairs:
            ra, ca = ia; rb, cb = ib
            dist = float(np.linalg.norm(base_delta + values[rb, cb] - values[ra, ca]))
            need = float(radii[ra, ca] + radii[rb, cb] + clearance)
            if dist + 1e-6 < need:
                return False
        return True

    result, ok = relax(offsets)
    if not ok:
        # Stable, deterministic fallback: progressively shrink the random target
        # offsets and rerun pairwise relaxation. The unjittered lattice is valid
        # because the stone footprints are designed smaller than each grid pitch.
        for alpha in (0.90, 0.78, 0.64, 0.50, 0.36, 0.24, 0.12, 0.0):
            result, ok = relax(offsets * alpha)
            if ok:
                break
    if not ok:
        raise RuntimeError("Could not find non-overlapping stone jitter; reduce stone radius or jitter limit")

    # Final all-pairs geometry check, including diagonal neighbors. With the
    # configured radius and displacement bounds, only orthogonal neighbors can
    # collide, but this assertion protects against future geometry changes.
    points = []
    for r in range(nrows):
        for c in range(ncols):
            if active[r, c]:
                points.append((r, c, np.array([c * spacing_x, -r * spacing_y]) + result[r, c]))
    for i, (ra, ca, pa) in enumerate(points):
        for rb, cb, pb in points[i + 1:]:
            required = radii[ra, ca] + radii[rb, cb] + clearance
            if float(np.linalg.norm(pb - pa)) + 1e-6 < required:
                raise RuntimeError(f"Jitter collision between ({ra},{ca}) and ({rb},{cb})")
    return result.astype(np.float32)
