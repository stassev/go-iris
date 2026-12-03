// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

// The square board has exactly eight distinct symmetries: four rotations and
// four reflections. The ordering matches the original Go-Board-Fellow control.
export const BOARD_ORIENTATION_COUNT = 8;
export const BOARD_ORIENTATION_LABELS = Object.freeze([
  "0°",
  "90°",
  "180°",
  "270°",
  "Flip",
  "Flip + 90°",
  "Flip + 180°",
  "Flip + 270°",
]);

export function normalizeBoardOrientation(value) {
  const orientation = Number(value);
  return Number.isInteger(orientation) && orientation >= 0 && orientation < BOARD_ORIENTATION_COUNT
    ? orientation
    : 0;
}

export function nextBoardOrientation(value) {
  return (normalizeBoardOrientation(value) + 1) % BOARD_ORIENTATION_COUNT;
}

function validateBoardSize(boardSize) {
  if (!Number.isInteger(boardSize) || boardSize < 2)
    throw new Error("Board size must be an integer of at least 2.");
}

function validateOrientation(orientation) {
  if (!Number.isInteger(orientation) || orientation < 0 || orientation >= BOARD_ORIENTATION_COUNT)
    throw new Error("Board orientation must be an integer from 0 through 7.");
}

/**
 * Map canonical [row, column] coordinates into the displayed board.
 * Orientations 0–3 rotate in quarter turns; 4–7 first reflect top-to-bottom
 * and then apply the corresponding quarter turns, as in the original app.
 * Fractional coordinates are supported for pointer gestures.
 */
export function transformBoardPoint(row, col, boardSize, orientation = 0) {
  validateBoardSize(boardSize);
  validateOrientation(orientation);
  if (!Number.isFinite(row) || !Number.isFinite(col))
    throw new Error("Board coordinates must be finite numbers.");
  const n = boardSize - 1;
  let r = row, c = col;
  if (orientation >= 4) r = n - r;
  for (let turn = 0; turn < orientation % 4; turn++) [r, c] = [n - c, r];
  return [r, c];
}

/** Return the inverse element in the eight-symmetry group. */
export function inverseBoardOrientation(orientation) {
  validateOrientation(orientation);
  return orientation >= 4 ? orientation : (4 - orientation) % 4;
}

export function inverseTransformBoardPoint(row, col, boardSize, orientation = 0) {
  return transformBoardPoint(row, col, boardSize, inverseBoardOrientation(orientation));
}

/** Transform a direction vector; unlike a point, it has no translation. */
export function transformBoardVector(rowDelta, colDelta, orientation = 0) {
  validateOrientation(orientation);
  if (!Number.isFinite(rowDelta) || !Number.isFinite(colDelta))
    throw new Error("Board direction components must be finite numbers.");
  let dr = rowDelta, dc = colDelta;
  if (orientation >= 4) dr = -dr;
  for (let turn = 0; turn < orientation % 4; turn++) [dr, dc] = [-dc, dr];
  return [dr === 0 ? 0 : dr, dc === 0 ? 0 : dc];
}

/** Transform an inclusive axis-aligned board-coordinate rectangle. */
export function transformBoardRectangle(rectangle, boardSize, orientation = 0) {
  validateBoardSize(boardSize);
  validateOrientation(orientation);
  const { top, left, bottom, right } = rectangle || {};
  if (![top, left, bottom, right].every(Number.isInteger) ||
      top < 0 || left < 0 || bottom >= boardSize || right >= boardSize ||
      top > bottom || left > right)
    throw new Error("Board rectangle must be an inclusive in-bounds rectangle.");
  const corners = [
    transformBoardPoint(top, left, boardSize, orientation),
    transformBoardPoint(top, right, boardSize, orientation),
    transformBoardPoint(bottom, left, boardSize, orientation),
    transformBoardPoint(bottom, right, boardSize, orientation),
  ];
  const rows = corners.map(point => point[0]), cols = corners.map(point => point[1]);
  return {
    top: Math.min(...rows), left: Math.min(...cols),
    bottom: Math.max(...rows), right: Math.max(...cols),
  };
}
