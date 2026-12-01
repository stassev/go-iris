// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

/** Stones occupy 97% of the distance between adjacent grid lines by default. */
export const STONE_DIAMETER_CELL_RATIO = 0.97;
export const REALISTIC_STONE_DIAMETER_CELL_RATIO = 0.90;
export const STONE_OFFSET_MAX_DIAMETER_RATIO = 0.10;
/** Maximum displacement radius, expressed in grid-cell units. */
export const REALISTIC_STONE_OFFSET_RADIUS_CELL_RATIO =
  REALISTIC_STONE_DIAMETER_CELL_RATIO * STONE_OFFSET_MAX_DIAMETER_RATIO;
const MINIMUM_STONE_CENTER_CLEARANCE = REALISTIC_STONE_DIAMETER_CELL_RATIO + 1e-9;
const MAX_OFFSET_SAMPLE_ATTEMPTS = 128;

function randomUnit(random) {
  const value = Number(random());
  if (!Number.isFinite(value) || value < 0 || value >= 1)
    throw new RangeError("Random-number function must return values in [0, 1).");
  return value;
}

function remainsSeparated(candidate, neighbor, nominalDx, nominalDy) {
  const dx = nominalDx + candidate.x - neighbor.x;
  const dy = nominalDy + candidate.y - neighbor.y;
  return dx * dx + dy * dy >= MINIMUM_STONE_CENTER_CLEARANCE ** 2;
}

/**
 * Generate an independent, uniform-area random displacement for every grid
 * intersection, constrained so that equal-sized stones cannot overlap.
 *
 * Each candidate is sampled uniformly from a disk of radius 10% of the
 * realistic-mode stone diameter. Rejected candidates are resampled until the
 * candidate clears its already assigned left and upper neighbors. Those are
 * the only potentially colliding earlier points: all other grid points are at
 * least sqrt(2) cells away before jitter, and the two 0.09-cell maximum shifts
 * cannot close that gap to the 0.90-cell stone diameter.
 *
 * The complete layout is generated up front, so empty future intersections
 * are also guaranteed to be collision-free. A centered fallback is always
 * safe because a neighbor can shift toward it by at most 0.09 cell, leaving
 * at least 0.91 cell of center separation. The injected RNG makes tests
 * deterministic.
 */
export function createStoneOffsetLayout(boardSize, random = Math.random) {
  const n = Number(boardSize);
  if (![9, 13, 19].includes(n)) throw new RangeError("Stone-offset layouts support 9x9, 13x13 or 19x19 boards.");
  if (typeof random !== "function") throw new TypeError("Stone-offset layout needs a random-number function.");

  const layout = Array.from({ length: n }, () => Array(n));
  for (let row = 0; row < n; row++) {
    for (let col = 0; col < n; col++) {
      let accepted = null;
      for (let attempt = 0; attempt < MAX_OFFSET_SAMPLE_ATTEMPTS; attempt++) {
        const angle = randomUnit(random) * Math.PI * 2;
        const radius = Math.sqrt(randomUnit(random)) * REALISTIC_STONE_OFFSET_RADIUS_CELL_RATIO;
        const candidate = { x: radius * Math.cos(angle), y: radius * Math.sin(angle) };
        if (col > 0 && !remainsSeparated(candidate, layout[row][col - 1], 1, 0)) continue;
        if (row > 0 && !remainsSeparated(candidate, layout[row - 1][col], 0, 1)) continue;
        accepted = candidate;
        break;
      }

      // The origin is always admissible under the displacement cap, so this
      // fallback guarantees termination even with a pathological RNG.
      layout[row][col] = accepted || { x: 0, y: 0 };
    }
  }
  return layout;
}

/** Default grid inset, as a fraction of the square board canvas. */
export const BOARD_PADDING_RATIO = 0.055;
/** Larger uniform orange inset when edge-coordinate labels are displayed. */
export const COORDINATE_PADDING_RATIO = 0.08;
/** 9x9 stones occupy more canvas space, so reserve 50% more orange border. */
export const NINE_BY_NINE_PADDING_SCALE = 1.5;

/**
 * Return the uniform inset from each edge of the square canvas. Coordinates
 * need more clearance, and 9x9 stones need a larger inset because each stone
 * is much bigger relative to the canvas. One scalar is used on all four sides
 * in both normal and distraction-free play.
 */
export function boardCanvasPadding(canvasSize, { showCoordinates = false, boardSize = null } = {}) {
  const size = Number(canvasSize);
  if (!Number.isFinite(size) || size <= 0)
    throw new RangeError("Board-canvas size must be a finite positive number.");
  const ratio = showCoordinates ? COORDINATE_PADDING_RATIO : BOARD_PADDING_RATIO;
  const sizeScale = Number(boardSize) === 9 ? NINE_BY_NINE_PADDING_SCALE : 1;
  return size * ratio * sizeScale;
}

/** Return the stone radius for a grid cell with the supplied spacing. */
export function stoneRadiusForCell(cellSpacing, { realisticOffsets = false } = {}) {
  const step = Number(cellSpacing);
  if (!Number.isFinite(step) || step <= 0) {
    throw new RangeError("Grid-cell spacing must be a finite positive number.");
  }
  const ratio = realisticOffsets ? REALISTIC_STONE_DIAMETER_CELL_RATIO : STONE_DIAMETER_CELL_RATIO;
  return step * ratio / 2;
}


/**
 * Return the largest square frame that fits the currently visible viewport.
 * topInset reserves space for the floating physical-session controls when
 * distraction-free mode is used during a physical-board game.
 */
export function distractionFreeFrameSize(viewportWidth, viewportHeight, { topInset = 0, margin = 8 } = {}) {
  const width = Number(viewportWidth);
  const height = Number(viewportHeight);
  const inset = Number(topInset);
  const outerMargin = Number(margin);
  if (![width, height, inset, outerMargin].every(Number.isFinite) || width < 0 || height < 0 || inset < 0 || outerMargin < 0) {
    throw new RangeError("Viewport dimensions, top inset and margin must be finite non-negative numbers.");
  }
  return Math.max(0, Math.floor(Math.min(width - outerMargin * 2, height - inset - outerMargin * 2)));
}

/**
 * Return the largest square canvas dimension that fits inside the remaining
 * distraction-free stage. stageWidth is measured after subtracting the two
 * pass-control grid columns, so neither control can cover the canvas.
 */
export function distractionFreeCanvasSize(stageWidth, stageHeight) {
  const width = Number(stageWidth);
  const height = Number(stageHeight);
  if (![width, height].every(Number.isFinite) || width < 0 || height < 0) {
    throw new RangeError("Available stage dimensions must be finite non-negative numbers.");
  }
  return Math.max(0, Math.floor(Math.min(width, height)));
}

/** Relative label-size adjustment for the three supported Go board sizes. */
export function coordinateLabelScale(boardSize) {
  const size = Number(boardSize);
  if (size === 9) return 1.5;
  if (size === 13) return 1.2;
  return 1.0;
}
