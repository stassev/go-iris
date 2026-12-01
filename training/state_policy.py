# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic, Blender-independent Go state sampling helpers.

The dense profiles represent the crowded end of plausible *played* positions,
not an almost-filled counting board. Their occupancy targets scale with board
area/game length: the same percentage is not imposed on 9x9 and 19x19.
"""
from __future__ import annotations

import numpy as np

EMPTY, BLACK, WHITE = 0, 1, 2

# Deliberately dense challenge-tail bands, expressed as a fraction of all grid
# intersections. These are occupancy (black + white), not move counts.
# 9x9 games reach a high move/point ratio sooner; full 19x19 games leave a
# larger proportion of territory and neutral points empty at the end.
DENSITY_POLICY_VERSION = "played-endgame-tail-v3-liberty-safe"
DENSE_OCCUPANCY_BANDS = {
    # Target the crowded late-game tail, not ordinary opening/midgame density.
    # The bands are percentages of all intersections occupied by either color.
    # 9x9 reaches high move/area ratios sooner; 19x19 leaves more territory
    # empty even in crowded professional endgames.
    9: (0.60, 0.85),
    13: (0.55, 0.78),
    19: (0.50, 0.75),
}

# A color-dominant board remains a plausible two-player position. The global
# leader is only moderately ahead; stronger same-color dominance is local to
# several contiguous groups, rather than making the whole board 3:1 one color.
DOMINANT_STONE_SHARE = (0.56, 0.64)
MIXED_STONE_SHARE = (0.46, 0.54)

# Number of planned same-color clusters grows with board area. The growth
# sampler may merge nearby clusters naturally, but avoids the 3-4 giant blobs
# produced by a fixed 4-6-cluster budget on every board size.
DENSE_GROUP_COUNT_BANDS = {
    9: (14, 22),
    13: (22, 34),
    19: (32, 50),
}


def _group_sizes(total: int, groups: int, rng) -> list[int]:
    """Split an exact stone count into varied cluster sizes, minimum one each."""
    groups = max(1, min(int(groups), int(total)))
    weights = rng.dirichlet(np.full(groups, 1.35, dtype=np.float64))
    sizes = np.ones(groups, dtype=np.int64)
    remaining = int(total) - groups
    if remaining:
        sizes += rng.multinomial(remaining, weights)
    return [int(x) for x in sizes]


def _grow_cluster(state: np.ndarray, color: int, count: int, rng) -> None:
    """Place one irregular, mostly connected group of exactly ``count`` stones."""
    size = int(state.shape[0])
    placed = 0
    frontier: list[tuple[int, int]] = []
    queued: set[tuple[int, int]] = set()

    def new_seed() -> tuple[int, int] | None:
        empty = np.argwhere(state == EMPTY)
        if not len(empty):
            return None
        rr, cc = empty[int(rng.integers(0, len(empty)))]
        return int(rr), int(cc)

    seed = new_seed()
    if seed is None:
        return
    frontier.append(seed)
    queued.add(seed)
    while placed < count:
        if not frontier:
            seed = new_seed()
            if seed is None:
                break
            frontier.append(seed)
            queued.add(seed)
        index = int(rng.integers(0, len(frontier)))
        rr, cc = frontier.pop(index)
        if state[rr, cc] != EMPTY:
            continue
        state[rr, cc] = color
        placed += 1
        neighbors = [(rr - 1, cc), (rr + 1, cc), (rr, cc - 1), (rr, cc + 1)]
        rng.shuffle(neighbors)
        for nr, nc in neighbors:
            pos = (nr, nc)
            if (0 <= nr < size and 0 <= nc < size and pos not in queued
                    and state[nr, nc] == EMPTY and rng.random() < 0.86):
                frontier.append(pos)
                queued.add(pos)


def sample_dense_state(size: int, rng) -> np.ndarray:
    """Sample a mixed-color, realistically dense board at the size-specific tail."""
    return _sample_crowded_state(size, rng, dominant_color=None)


def sample_white_crowded_state(size: int, rng) -> np.ndarray:
    """Sample a dense board with white modestly dominant globally and locally."""
    return _sample_crowded_state(size, rng, dominant_color=WHITE)


def sample_black_crowded_state(size: int, rng) -> np.ndarray:
    """Sample a dense board with black modestly dominant globally and locally."""
    return _sample_crowded_state(size, rng, dominant_color=BLACK)


def _group_components(state: np.ndarray) -> list[tuple[int, list[tuple[int, int]], set[tuple[int, int]]]]:
    """Return same-color chains and their liberties for one sampled position."""
    size = int(state.shape[0])
    seen: set[tuple[int, int]] = set()
    result: list[tuple[int, list[tuple[int, int]], set[tuple[int, int]]]] = []
    for row in range(size):
        for col in range(size):
            color = int(state[row, col])
            start = (row, col)
            if color == EMPTY or start in seen:
                continue
            stack = [start]
            seen.add(start)
            stones: list[tuple[int, int]] = []
            liberties: set[tuple[int, int]] = set()
            while stack:
                rr, cc = stack.pop()
                stones.append((rr, cc))
                for nr, nc in ((rr - 1, cc), (rr + 1, cc), (rr, cc - 1), (rr, cc + 1)):
                    if not (0 <= nr < size and 0 <= nc < size):
                        continue
                    value = int(state[nr, nc])
                    pos = (nr, nc)
                    if value == EMPTY:
                        liberties.add(pos)
                    elif value == color and pos not in seen:
                        seen.add(pos)
                        stack.append(pos)
            result.append((color, stones, liberties))
    return result


def all_groups_have_liberties(state: np.ndarray) -> bool:
    """True only when every surviving same-color chain has at least one liberty."""
    return all(bool(liberties) for _, _, liberties in _group_components(np.asarray(state)))


def state_chain_stats(state: np.ndarray) -> dict[str, int]:
    """Compact chain diagnostics for provenance and audit manifests."""
    groups = _group_components(np.asarray(state))
    return {
        "chain_count": len(groups),
        "largest_chain_size": max((len(stones) for _, stones, _ in groups), default=0),
        "zero_liberty_chain_count": sum(not liberties for _, _, liberties in groups),
    }


def share_within_band_with_rounding(count: int, total: int,
                                    band: tuple[float, float]) -> bool:
    """Check a color-share band while accounting for indivisible stones.

    A sampled target share is continuous, but a Go position contains an integer
    number of stones.  The generator rounds ``total * target_share`` to the
    nearest integer, so the represented fraction can differ from a band edge
    by at most half a stone (0.5 / total).  The sampler tests have always used
    this quantization tolerance; raw-corpus validation must use the same rule.
    """
    total = int(total)
    count = int(count)
    if total <= 0 or count < 0 or count > total:
        return False
    tolerance = 0.5 / float(total) + 1e-12
    share = count / float(total)
    return float(band[0]) - tolerance <= share <= float(band[1]) + tolerance


def dense_state_issues(state: np.ndarray, profile: str,
                       metadata: dict | None = None) -> list[str]:
    """Return consistency errors for a dense/crowded Go-state sample.

    This is the shared contract used by Blender corpus finalization, source
    reuse, and the end-to-end bootstrap.  Keeping the checks in one place
    prevents a generator from declaring a corpus complete only for the next
    pipeline stage to reject it under subtly different density rules.
    The metadata argument is optional for sampler-only tests.
    """
    if profile not in ("dense-crowded", "white-crowded", "black-crowded"):
        return []

    array = np.asarray(state)
    issues: list[str] = []
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        return [f"state must be a square 2-D array, got shape {array.shape}"]
    size = int(array.shape[0])
    if size not in DENSE_OCCUPANCY_BANDS:
        return [f"unsupported dense-state board size {size}"]
    values = set(np.unique(array).tolist())
    if not values.issubset({EMPTY, BLACK, WHITE}):
        issues.append(f"state contains unsupported labels {sorted(values - {EMPTY, BLACK, WHITE})}")
        return issues

    occupied = int(np.count_nonzero(array))
    if occupied <= 0:
        return ["dense state contains no stones"]
    fraction = occupied / float(size * size)
    low_density, high_density = DENSE_OCCUPANCY_BANDS[size]
    if not low_density - 1e-9 <= fraction <= high_density + 1e-9:
        issues.append(
            f"occupancy {100.0 * fraction:.3f}% outside "
            f"{100.0 * low_density:.1f}–{100.0 * high_density:.1f}%"
        )

    if not all_groups_have_liberties(array):
        issues.append("one or more stone groups have zero liberties")
    chain_stats = state_chain_stats(array)
    if chain_stats["chain_count"] < 1:
        issues.append("dense state contains no stone chains")
    if chain_stats["zero_liberty_chain_count"] != 0:
        issues.append(f"zero-liberty chains={chain_stats['zero_liberty_chain_count']}")

    black_count = int(np.count_nonzero(array == BLACK))
    white_count = int(np.count_nonzero(array == WHITE))
    if profile == "dense-crowded":
        numerator = black_count
        share_band = MIXED_STONE_SHARE
        share_name = "black share on mixed-color profile"
    else:
        numerator = white_count if profile == "white-crowded" else black_count
        share_band = DOMINANT_STONE_SHARE
        share_name = f"{profile} dominant-color share"
    share = numerator / float(occupied)
    if not share_within_band_with_rounding(numerator, occupied, share_band):
        issues.append(
            f"{share_name} {100.0 * share:.3f}% outside "
            f"{100.0 * share_band[0]:.1f}–{100.0 * share_band[1]:.1f}% "
            f"(half-stone tolerance {50.0 / occupied:.3f} percentage points)"
        )

    if metadata is not None:
        if metadata.get("density_policy_version") != DENSITY_POLICY_VERSION:
            issues.append(
                f"density_policy_version {metadata.get('density_policy_version')!r} "
                f"!= {DENSITY_POLICY_VERSION!r}"
            )
        for key, value in chain_stats.items():
            recorded = metadata.get(f"board_{key}")
            if recorded is None or int(recorded) != int(value):
                issues.append(f"board_{key} metadata {recorded!r} != actual {value}")

        expected_percentages = {
            "board_density_percent": 100.0 * occupied / float(size * size),
            "black_density_percent": 100.0 * black_count / float(size * size),
            "white_density_percent": 100.0 * white_count / float(size * size),
            "dominant_color_share_of_occupied": max(black_count, white_count) / float(occupied),
        }
        for key, expected_value in expected_percentages.items():
            try:
                recorded_value = float(metadata.get(key, float("nan")))
            except (TypeError, ValueError):
                recorded_value = float("nan")
            tolerance = 0.02 if key == "dominant_color_share_of_occupied" else 0.51
            if not np.isfinite(recorded_value) or abs(recorded_value - expected_value) > tolerance:
                issues.append(
                    f"{key} metadata {metadata.get(key)!r} != actual "
                    f"{expected_value:.6f} (tolerance {tolerance})"
                )
    return issues


def _repair_no_liberty_groups(state: np.ndarray, rng) -> None:
    """Relocate one stone from each zero-liberty blob to a safe empty point.

    A zero-liberty chain cannot survive a legal Go move. Removing one branching
    stone opens a liberty for every part of the chain; relocating that stone to a
    different empty point preserves occupancy and color counts. The destination
    must have an immediate empty neighbor and must not take an opponent chain's
    last liberty. Rechecking after each relocation avoids over-repairing chains
    that gained a liberty from an earlier removal.
    """
    size = int(state.shape[0])
    repair_limit = size * size
    repaired = 0
    while repaired < repair_limit:
        dead = next(
            ((color, stones) for color, stones, liberties in _group_components(state)
             if not liberties),
            None,
        )
        if dead is None:
            break
        color, stones = dead
        # Prefer a central/branching point: removing it creates a liberty and can
        # split an overgrown synthetic blob into more natural connected chains.
        degrees = []
        for rr, cc in stones:
            degree = sum(
                0 <= nr < size and 0 <= nc < size and int(state[nr, nc]) == color
                for nr, nc in ((rr - 1, cc), (rr + 1, cc), (rr, cc - 1), (rr, cc + 1))
            )
            degrees.append(degree)
        max_degree = max(degrees)
        candidates = [i for i, value in enumerate(degrees) if value == max_degree]
        rr, cc = stones[int(candidates[int(rng.integers(0, len(candidates)))])]
        state[rr, cc] = EMPTY

        empty = np.argwhere(state == EMPTY)
        rng.shuffle(empty)
        placed = False
        opponent = WHITE if color == BLACK else BLACK
        for nr0, nc0 in empty:
            nr, nc = int(nr0), int(nc0)
            neighbors = [(ar, ac) for ar, ac in ((nr - 1, nc), (nr + 1, nc), (nr, nc - 1), (nr, nc + 1))
                         if 0 <= ar < size and 0 <= ac < size]
            # This immediate liberty makes the new stone legal even if it joins
            # a friendly chain with no other liberties.
            if not any(int(state[ar, ac]) == EMPTY for ar, ac in neighbors):
                continue

            safe = True
            checked: set[tuple[int, int]] = set()
            for ar, ac in neighbors:
                if int(state[ar, ac]) != opponent or (ar, ac) in checked:
                    continue
                stack = [(ar, ac)]
                checked.add((ar, ac))
                liberties: set[tuple[int, int]] = set()
                while stack:
                    gr, gc = stack.pop()
                    for br, bc in ((gr - 1, gc), (gr + 1, gc), (gr, gc - 1), (gr, gc + 1)):
                        if not (0 <= br < size and 0 <= bc < size):
                            continue
                        value = int(state[br, bc])
                        pos = (br, bc)
                        if value == EMPTY:
                            liberties.add(pos)
                        elif value == opponent and pos not in checked:
                            checked.add(pos)
                            stack.append(pos)
                if liberties == {(nr, nc)}:
                    safe = False
                    break
            if safe:
                state[nr, nc] = color
                placed = True
                break
        if not placed:
            raise RuntimeError("could not relocate a repaired dense-state stone without creating an illegal chain")
        repaired += 1

    if repaired >= repair_limit or not all_groups_have_liberties(state):
        raise RuntimeError("dense-state liberty repair failed")


def _sample_crowded_state(size: int, rng, dominant_color: int | None) -> np.ndarray:
    size = int(size)
    if size not in DENSE_OCCUPANCY_BANDS:
        raise ValueError(f"unsupported Go board size {size}; expected one of {tuple(DENSE_OCCUPANCY_BANDS)}")

    low, high = DENSE_OCCUPANCY_BANDS[size]
    target_fraction = float(rng.uniform(low, high))
    # Round to the nearest *allowed integer occupancy*. Direct rounding alone
    # can exceed an upper bound such as 85% of 81 or 78% of 169 points.
    board_points = size * size
    min_occupied = int(np.ceil(low * board_points - 1e-12))
    max_occupied = int(np.floor(high * board_points + 1e-12))
    total = int(round(target_fraction * board_points))
    total = max(min_occupied, min(max_occupied, total))
    total = max(1, min(size * size - 1, total))
    group_low, group_high = DENSE_GROUP_COUNT_BANDS[size]
    group_count = int(rng.integers(group_low, group_high + 1))

    if dominant_color is None:
        black_share = float(rng.uniform(*MIXED_STONE_SHARE))
        black_count = int(round(total * black_share))
        black_count = max(1, min(total - 1, black_count))
        white_count = total - black_count
        black_groups_count = max(1, min(group_count - 1, int(round(group_count * black_count / total))))
        white_groups_count = group_count - black_groups_count
        black_sizes = _group_sizes(black_count, black_groups_count, rng)
        white_sizes = _group_sizes(white_count, white_groups_count, rng)
        groups = [(BLACK, n) for n in black_sizes] + [(WHITE, n) for n in white_sizes]
    else:
        dominant_share = float(rng.uniform(*DOMINANT_STONE_SHARE))
        dominant_count = int(round(total * dominant_share))
        dominant_count = max(1, min(total - 1, dominant_count))
        minority_count = total - dominant_count
        dominant_groups_count = max(1, min(group_count - 1, int(round(group_count * dominant_count / total))))
        minority_groups_count = group_count - dominant_groups_count
        # Allocate the exact same sizes/order for white- and black-dominant runs;
        # with the same seed they are exact color inversions, not different shapes.
        dominant_sizes = _group_sizes(dominant_count, dominant_groups_count, rng)
        minority_sizes = _group_sizes(minority_count, minority_groups_count, rng)
        minority_color = BLACK if dominant_color == WHITE else WHITE
        groups = [(dominant_color, n) for n in dominant_sizes] + [(minority_color, n) for n in minority_sizes]
        black_count = minority_count if dominant_color == WHITE else dominant_count
        white_count = dominant_count if dominant_color == WHITE else minority_count

    rng.shuffle(groups)

    state = np.zeros((size, size), dtype=np.uint8)
    for color, count in groups:
        _grow_cluster(state, color, count, rng)

    # The loop has an exact target under normal circumstances. Defensive repair
    # keeps the helper total-preserving if a custom RNG/frontier behaves oddly.
    occupied = int(np.count_nonzero(state))
    if occupied < total:
        empty = np.argwhere(state == EMPTY)
        rng.shuffle(empty)
        missing = total - occupied
        for i, (rr, cc) in enumerate(empty[:missing]):
            if black_count > int(np.count_nonzero(state == BLACK)):
                state[int(rr), int(cc)] = BLACK
            else:
                state[int(rr), int(cc)] = WHITE
    elif occupied > total:
        raise RuntimeError(f"crowded sampler overshot occupancy target: {occupied} > {total}")

    _repair_no_liberty_groups(state, rng)
    return state
