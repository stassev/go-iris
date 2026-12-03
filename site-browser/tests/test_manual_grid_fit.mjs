// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from 'node:assert/strict';
import {
  fitManualGridCalibration,
  manualGridAnchorCoordinates,
  projectManualGridPoint,
  seedManualGridAnchors,
} from '../grid-decoder.mjs';
import {
  nearestManualGridAnchor, resetManualGridCameraAnchors, remapManualGridAnchorSize,
} from '../manual-grid-editor.mjs';

for (const n of [9, 13, 19]) {
  const last = n - 1;
  const truthParams = [350 / last, 1.8, 78, 0.8, 350 / last, 82, 0.0018, -0.0008, -0.12, 0.035, 0.004, -0.006];
  const anchors = manualGridAnchorCoordinates(n).map(anchor => {
    const point = projectManualGridPoint(truthParams, anchor.col, anchor.row);
    return { ...anchor, x: point[0], y: point[1], confidence: 1 };
  });
  const fitted = fitManualGridCalibration(anchors, n);
  assert.ok(fitted.diagnostics.reprojection_rmse_px < 0.02, `${n}x${n}: manual-anchor RMSE ${fitted.diagnostics.reprojection_rmse_px}`);
  let squared = 0, maxError = 0;
  for (let row = 0; row < n; row++) for (let col = 0; col < n; col++) {
    const expected = projectManualGridPoint(truthParams, col, row);
    const actual = projectManualGridPoint(fitted.params, col, row);
    const error = Math.hypot(expected[0] - actual[0], expected[1] - actual[1]);
    maxError = Math.max(maxError, error); squared += error * error;
  }
  const rmse = Math.sqrt(squared / (n * n));
  assert.ok(rmse < 0.04, `${n}x${n}: complete-grid RMSE ${rmse}`);
  assert.ok(maxError < 0.08, `${n}x${n}: complete-grid max error ${maxError}`);
  console.log(`${n}x${n}: 20-control fit=${fitted.diagnostics.reprojection_rmse_px.toFixed(4)}px, whole-grid RMSE=${rmse.toFixed(4)}px`);

  // Moving one edge-midpoint handle changes the fitted camera parameters and
  // therefore bends the displayed grid instead of merely moving a straight line.
  const moved = anchors.map(p => ({ ...p }));
  moved[4].y += 8;
  const changed = fitManualGridCalibration(moved, n);
  const midA = projectManualGridPoint(fitted.params, last / 2, last / 2);
  const midB = projectManualGridPoint(changed.params, last / 2, last / 2);
  assert.ok(Math.hypot(midA[0] - midB[0], midA[1] - midB[1]) > 0.05, `${n}x${n}: edge handle did not affect grid geometry`);
}

const seed = seedManualGridAnchors(19, [[70, 60], [440, 78], [425, 440], [55, 420]]);
assert.equal(seed.length, 20);
assert.deepEqual(seed.filter(p => p.kind === 'corner').map(p => p.id), ['corner-tl', 'corner-tr', 'corner-br', 'corner-bl']);
assert.ok(seed.every(p => Number.isFinite(p.x) && Number.isFinite(p.y)));

const malformed = seed.map(p => ({ ...p }));
malformed[1] = { ...malformed[1], x: 20, y: 20 };
malformed[2] = { ...malformed[2], x: 100, y: 100 };
malformed[3] = { ...malformed[3], x: 100, y: 10 };
assert.throws(() => fitManualGridCalibration(malformed, 19), /convex/i);
console.log('manual-grid fitting and multipoint distortion-handle tests passed');

const hitAnchors = [{ x: 100, y: 80 }, { x: 180, y: 120 }];
const hitRect = { left: 10, top: 20, width: 512, height: 512 };
assert.equal(nearestManualGridAnchor(110, 100, hitAnchors, hitRect, 512, 512), 0);
assert.equal(nearestManualGridAnchor(190, 140, hitAnchors, hitRect, 512, 512), 1);
assert.equal(nearestManualGridAnchor(400, 400, hitAnchors, hitRect, 512, 512), -1);
console.log('manual-grid nearest-editable-handle selection tests passed');

// Camera-only reset must preserve the four manually positioned corners exactly
// while placing all sixteen edge observations on straight projective borders.
for (const n of [9, 13, 19]) {
  const corners = [[83, 57], [458, 91], [425, 449], [48, 405]];
  const initial = seedManualGridAnchors(n, corners);
  const curved = initial.map(p => ({ ...p }));
  curved[4].y += 13; curved[7].y -= 8;
  curved[8].x += 11; curved[15].x -= 9;
  const reset = resetManualGridCameraAnchors(n, curved);
  assert.deepEqual(reset.slice(0, 4).map(p => [p.x, p.y]), curved.slice(0, 4).map(p => [p.x, p.y]));
  const last = n - 1;
  const lineDistance = (a, b, p) => Math.abs((b[0]-a[0])*(a[1]-p[1])-(a[0]-p[0])*(b[1]-a[1])) / Math.hypot(b[0]-a[0], b[1]-a[1]);
  const point = p => [p.x, p.y];
  for (const i of [4,5,6,7]) assert.ok(lineDistance(point(reset[0]), point(reset[1]), point(reset[i])) < 1e-7, `${n}: top edge not straight`);
  for (const i of [8,9,10,11]) assert.ok(lineDistance(point(reset[1]), point(reset[2]), point(reset[i])) < 1e-7, `${n}: right edge not straight`);
  for (const i of [12,13,14,15]) assert.ok(lineDistance(point(reset[2]), point(reset[3]), point(reset[i])) < 1e-7, `${n}: bottom edge not straight`);
  for (const i of [16,17,18,19]) assert.ok(lineDistance(point(reset[3]), point(reset[0]), point(reset[i])) < 1e-7, `${n}: left edge not straight`);
  const fit = fitManualGridCalibration(reset, n);
  assert.ok(Math.max(...Object.values(fit.distortion).map(Math.abs)) < 1e-5, `${n}: camera distortion not reset ${JSON.stringify(fit.distortion)}`);
  const smaller = remapManualGridAnchorSize(curved, n === 9 ? 13 : 9);
  assert.deepEqual(smaller.map(p => [p.x,p.y]), curved.map(p => [p.x,p.y]), `${n}: changing board size moved image controls`);
}
console.log('camera-distortion reset and non-destructive board-size remapping tests passed');
