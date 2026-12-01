// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import {
  BOARD_ORIENTATION_COUNT, BOARD_ORIENTATION_LABELS,
  normalizeBoardOrientation, nextBoardOrientation, inverseBoardOrientation,
  transformBoardPoint, inverseTransformBoardPoint, transformBoardVector,
  transformBoardRectangle,
} from "../board-orientation.mjs";

assert.equal(BOARD_ORIENTATION_COUNT, 8);
assert.equal(BOARD_ORIENTATION_LABELS.length, 8);
assert.equal(normalizeBoardOrientation(0), 0);
assert.equal(normalizeBoardOrientation(7), 7);
for (const value of [-1, 8, 1.5, NaN, "bad"]) assert.equal(normalizeBoardOrientation(value), 0);

for (const n of [9, 13, 19]) {
  const points = [];
  for (let row = 0; row < n; row++) for (let col = 0; col < n; col++) points.push([row, col]);
  const signatures = new Set();
  for (let orientation = 0; orientation < BOARD_ORIENTATION_COUNT; orientation++) {
    const mapped = points.map(([row, col]) => transformBoardPoint(row, col, n, orientation));
    assert.equal(new Set(mapped.map(point => point.join(","))).size, n * n,
      `${n}x${n}, orientation ${orientation}: transform is a bijection`);
    signatures.add(mapped.map(point => point.join(",")).join(";"));
    for (const [row, col] of points) {
      const shown = transformBoardPoint(row, col, n, orientation);
      assert.deepEqual(inverseTransformBoardPoint(...shown, n, orientation), [row, col],
        `${n}x${n}, orientation ${orientation}: inverse maps displayed clicks to original coordinates`);
    }
    assert.equal(inverseBoardOrientation(orientation) >= 0, true);
  }
  assert.equal(signatures.size, 8, `${n}x${n}: all eight square symmetries are distinct`);
}

for (let start = 0; start < BOARD_ORIENTATION_COUNT; start++) {
  let current = start;
  const seen = new Set();
  for (let i = 0; i < BOARD_ORIENTATION_COUNT; i++) {
    assert.ok(!seen.has(current), "the cycle does not repeat an orientation early");
    seen.add(current);
    current = nextBoardOrientation(current);
  }
  assert.equal(seen.size, 8);
  assert.equal(current, start, "eight clicks return to the original view");
}
assert.equal(nextBoardOrientation(7), 0);

// Fractional pointer positions round-trip as well; area-selection gestures use
// these values before rounding them to board intersections.
for (let orientation = 0; orientation < BOARD_ORIENTATION_COUNT; orientation++) {
  const shown = transformBoardPoint(1.25, 6.75, 9, orientation);
  assert.deepEqual(inverseTransformBoardPoint(...shown, 9, orientation), [1.25, 6.75]);
}

// Reflected/rotated rectangular analysis areas remain axis-aligned.
const rectangle = { top: 1, left: 2, bottom: 4, right: 6 };
for (let orientation = 0; orientation < BOARD_ORIENTATION_COUNT; orientation++) {
  const transformed = transformBoardRectangle(rectangle, 9, orientation);
  const restored = transformBoardRectangle(transformed, 9, inverseBoardOrientation(orientation));
  assert.deepEqual(restored, rectangle);
}
assert.deepEqual(transformBoardVector(1, 0, 1), [0, 1]);
assert.deepEqual(transformBoardVector(1, 0, 4), [-1, 0]);
assert.throws(() => transformBoardPoint(0, 0, 1, 0), /Board size/);
assert.throws(() => transformBoardPoint(0, 0, 9, 8), /orientation/);
assert.throws(() => transformBoardRectangle({ top: 0, left: 0, bottom: 9, right: 2 }, 9, 0), /rectangle/);

console.log("Board orientation tests passed: eight distinct symmetries, complete cycles, inverse click mapping, vectors and analysis rectangles.");
