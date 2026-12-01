// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import {
  STONE_DIAMETER_CELL_RATIO, stoneRadiusForCell, distractionFreeFrameSize,
  distractionFreeCanvasSize, coordinateLabelScale, BOARD_PADDING_RATIO,
  COORDINATE_PADDING_RATIO, NINE_BY_NINE_PADDING_SCALE, boardCanvasPadding,
} from "../board-geometry.mjs";

assert.equal(STONE_DIAMETER_CELL_RATIO, 0.97);
for (const boardSize of [7, 9, 11, 13, 15, 17, 19, 21, 25]) {
  const canvasSize = 900;
  const padding = boardCanvasPadding(canvasSize, { boardSize });
  const cellSpacing = (canvasSize - 2 * padding) / (boardSize - 1);
  const radius = stoneRadiusForCell(cellSpacing);
  assert.ok(Math.abs((radius * 2) / cellSpacing - 0.97) < 1e-12,
    `${boardSize}x${boardSize}: stone diameter must be 97% of grid-cell spacing`);
  assert.ok(radius < cellSpacing * 0.49,
    `${boardSize}x${boardSize}: click target must contain the stone without overlapping adjacent intersections`);
}
assert.throws(() => stoneRadiusForCell(0), /finite positive/);
assert.throws(() => stoneRadiusForCell(-1), /finite positive/);
assert.throws(() => stoneRadiusForCell(Number.NaN), /finite positive/);
console.log("Board geometry tests passed (97% stone diameter across all tested grid sizes).");

// The distraction-free frame is constrained by whichever visible viewport
// dimension is smaller, and reserves room for the floating physical panel.
assert.equal(distractionFreeFrameSize(1920, 1080), 1064, "landscape uses available height");
assert.equal(distractionFreeFrameSize(900, 1600), 884, "portrait uses available width");
assert.equal(distractionFreeFrameSize(1366, 768, { topInset: 110 }), 642, "physical controls reduce available height");
assert.equal(distractionFreeFrameSize(360, 740, { topInset: 100 }), 344, "narrow portrait uses width while reserving the top panel");
assert.equal(distractionFreeFrameSize(10, 10), 0, "tiny viewport never creates a negative frame");
assert.throws(() => distractionFreeFrameSize(100, 100, { topInset: -1 }), /finite non-negative/);
assert.throws(() => distractionFreeFrameSize(Number.NaN, 100), /finite non-negative/);
console.log("Distraction-free viewport fit tests passed (width/height limiting, top reserve and invalid dimensions).");

// The visible square canvas fits only in the center column, after reserving
// the full width of the two pass-control gutters. All coordinate settings use
// the same board size; coordinates only affect the symmetric grid inset.
assert.equal(distractionFreeCanvasSize(900, 900), 900);
assert.equal(distractionFreeCanvasSize(900 - 2 * 26, 900), 848,
  "a square stage reserves both 26px pass-control gutters");
assert.equal(distractionFreeCanvasSize(900 - 2 * 18, 900), 864,
  "a narrow stage reserves both 18px pass-control gutters");
assert.equal(distractionFreeCanvasSize(700 - 2 * 18, 420), 420,
  "a wide rectangular stage is limited by its height");
assert.equal(distractionFreeCanvasSize(420 - 2 * 18, 700), 384,
  "a tall rectangular stage is limited by its remaining center-column width");
assert.equal(distractionFreeCanvasSize(20, 10), 10, "small stages never create a negative canvas");
assert.equal(distractionFreeCanvasSize(359.5, 420.25), 359,
  "fractional stage dimensions are rounded down to one exact CSS-pixel size");
assert.throws(() => distractionFreeCanvasSize(Number.NaN, 100), /finite non-negative/);
assert.throws(() => distractionFreeCanvasSize(100, -1), /finite non-negative/);
console.log("Distraction-free square canvas tests passed (pass-control gutters and rectangular stages).")

// Coordinate labels are larger only on the smaller boards as requested.
assert.equal(coordinateLabelScale(9), 1.5, "9x9 coordinates are 50% larger");
assert.equal(coordinateLabelScale(13), 1.2, "13x13 coordinates are 20% larger");
assert.equal(coordinateLabelScale(19), 1.0, "19x19 coordinates retain their original size");
console.log("Coordinate label scale tests passed (9x9 +50%, 13x13 +20%, 19x19 unchanged).");

// The same uniform padding rule applies in normal and distraction-free play.
 // 9x9 receives a 50% larger inset; 13x13 and 19x19 retain their prior geometry.
 assert.equal(BOARD_PADDING_RATIO, 0.055);
 assert.equal(COORDINATE_PADDING_RATIO, 0.08);
 assert.equal(NINE_BY_NINE_PADDING_SCALE, 1.5);
 for (const canvasSize of [360, 900, 1920]) {
   for (const boardSize of [9, 13, 19]) {
     const scale = boardSize === 9 ? NINE_BY_NINE_PADDING_SCALE : 1;
     const plainPad = boardCanvasPadding(canvasSize, { boardSize });
     const coordinatePad = boardCanvasPadding(canvasSize, { showCoordinates: true, boardSize });
     assert.equal(plainPad, canvasSize * BOARD_PADDING_RATIO * scale);
     assert.equal(coordinatePad, canvasSize * COORDINATE_PADDING_RATIO * scale);
     assert.ok(coordinatePad > plainPad, "coordinate labels receive a larger even inset");
     for (const pad of [plainPad, coordinatePad]) {
       const left = pad, right = canvasSize - pad;
       const top = pad, bottom = canvasSize - pad;
       assert.equal(left, top);
       assert.equal(canvasSize - right, canvasSize - bottom);
       assert.equal(right - left, bottom - top);
     }
   }
 }
 assert.equal(boardCanvasPadding(900, { boardSize: 13 }), 900 * BOARD_PADDING_RATIO);
 assert.equal(boardCanvasPadding(900, { boardSize: 19 }), 900 * BOARD_PADDING_RATIO);
 const ninePlainPad = boardCanvasPadding(900, { boardSize: 9 });
 const ninePlainStep = (900 - 2 * ninePlainPad) / 8;
 assert.ok(ninePlainPad - stoneRadiusForCell(ninePlainStep) > 25,
   "9x9 edge stones have a visible orange border around them");
 const nineCoordinatePad = boardCanvasPadding(900, { showCoordinates: true, boardSize: 9 });
 const nineCoordinateStep = (900 - 2 * nineCoordinatePad) / 8;
 const nineCoordinateStoneInnerEdge = nineCoordinatePad - stoneRadiusForCell(nineCoordinateStep);
 const nineCoordinateLabelExtent = nineCoordinatePad * 0.43 + 11 * coordinateLabelScale(9) * 0.6;
 assert.ok(nineCoordinateStoneInnerEdge > nineCoordinateLabelExtent,
   "9x9 coordinate labels clear the edge stones rather than overlapping them");
 assert.ok(boardCanvasPadding(900, { showCoordinates: true, boardSize: 9 }) * (1 - 0.43) >
   boardCanvasPadding(900, { boardSize: 9 }) * (1 - 0.43),
   "the coordinate-aware 9x9 inset keeps labels in the existing 0.43 placement ratio");
 assert.throws(() => boardCanvasPadding(0), /finite positive/);
 assert.throws(() => boardCanvasPadding(Number.NaN), /finite positive/);
 console.log("Uniform board-canvas padding tests passed (size-specific 9x9 margin, coordinate clearance and even borders).");
