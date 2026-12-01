// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import {
  STONE_DIAMETER_CELL_RATIO, REALISTIC_STONE_DIAMETER_CELL_RATIO,
  STONE_OFFSET_MAX_DIAMETER_RATIO, REALISTIC_STONE_OFFSET_RADIUS_CELL_RATIO,
  createStoneOffsetLayout, stoneRadiusForCell,
} from "../board-geometry.mjs";

function seededRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

assert.equal(STONE_DIAMETER_CELL_RATIO, 0.97, "the off setting retains the original 97% stones");
assert.equal(REALISTIC_STONE_DIAMETER_CELL_RATIO, 0.90, "realistic mode uses 90% cell-diameter stones");
assert.equal(STONE_OFFSET_MAX_DIAMETER_RATIO, 0.10, "the displacement cap is 10% of stone diameter");
assert.ok(Math.abs(REALISTIC_STONE_OFFSET_RADIUS_CELL_RATIO - 0.09) < 1e-15,
  "the absolute displacement radius is 9% of grid spacing");

const geometrySource = await readFile(new URL("../board-geometry.mjs", import.meta.url), "utf8");
assert.doesNotMatch(geometrySource, /REALISTIC_OFFSET_(?:AMPLITUDE|FREQUENCY|LIPSCHITZ)/,
  "stone offsets do not use the legacy smooth displacement field");
assert.match(geometrySource, /Math\.sqrt\(randomUnit\(random\)\) \* REALISTIC_STONE_OFFSET_RADIUS_CELL_RATIO/,
  "candidate offsets are sampled uniformly over the full-radius disk");
assert.match(geometrySource, /remainsSeparated\(candidate, layout\[row\]\[col - 1\]/,
  "candidate offsets are rejected when they would overlap an adjacent stone");

for (const n of [9, 13, 19]) {
  const layout = createStoneOffsetLayout(n, seededRandom(0x51a7 + n));
  assert.equal(layout.length, n);
  assert.ok(layout.every(row => row.length === n));

  let maxOffset = 0;
  const distinctOffsets = new Set();
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    const d = layout[r][c];
    const length = Math.hypot(d.x, d.y);
    maxOffset = Math.max(maxOffset, length);
    distinctOffsets.add(`${d.x.toFixed(12)},${d.y.toFixed(12)}`);
    assert.ok(length <= REALISTIC_STONE_OFFSET_RADIUS_CELL_RATIO + 1e-12,
      `${n}x${n}: displacement exceeds 10% of the 90%-diameter stone`);
  }
  assert.ok(maxOffset > REALISTIC_STONE_OFFSET_RADIUS_CELL_RATIO * 0.9,
    `${n}x${n}: the random layout should use most of the available jitter radius`);
  assert.ok(distinctOffsets.size > n * n * 0.95,
    `${n}x${n}: offsets should be independently randomized, not a smooth shared field`);

  // Check every pair, not only occupied intersections or the neighbors used
  // during rejection sampling. Empty points are future legal placements too.
  let minimumCenterDistance = Infinity;
  for (let r1 = 0; r1 < n; r1++) for (let c1 = 0; c1 < n; c1++) {
    for (let r2 = 0; r2 < n; r2++) for (let c2 = 0; c2 < n; c2++) {
      if (r1 === r2 && c1 === c2) continue;
      const a = layout[r1][c1], b = layout[r2][c2];
      const dx = c2 - c1 + b.x - a.x;
      const dy = r2 - r1 + b.y - a.y;
      minimumCenterDistance = Math.min(minimumCenterDistance, Math.hypot(dx, dy));
    }
  }
  assert.ok(minimumCenterDistance >= REALISTIC_STONE_DIAMETER_CELL_RATIO,
    `${n}x${n}: no pair of current or future stones may overlap`);
}

const step = 100;
assert.equal(stoneRadiusForCell(step) * 2, 97, "off leaves the 97% diameter unchanged");
assert.equal(stoneRadiusForCell(step, { realisticOffsets: true }) * 2, 90,
  "realistic mode draws stones at 90% of grid spacing");
assert.throws(() => createStoneOffsetLayout(11), /9x9, 13x13 or 19x19/);
assert.throws(() => createStoneOffsetLayout(19, () => 1), /\[0, 1\)/);
assert.deepEqual(
  createStoneOffsetLayout(9, seededRandom(123)),
  createStoneOffsetLayout(9, seededRandom(123)),
  "a fixed seed yields a stable map for a game session"
);
console.log("Stone-offset tests passed: 90% stones, 10% uniform random jitter cap, and exhaustive all-pairs clearance.");
