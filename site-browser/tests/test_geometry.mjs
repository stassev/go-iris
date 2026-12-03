// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import fs from 'node:fs';
import assert from 'node:assert/strict';
import {
  projectionGeometryV3,
  projectionGeometryLegacyV1,
  getPerspectiveTransform,
} from '../inference.mjs';

const fixturePath = new URL('./python-geometry-reference.json', import.meta.url);
const fixture = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
const distortedFixturePath = new URL('./python-geometry-distorted-reference.json', import.meta.url);
const distortedFixture = JSON.parse(fs.readFileSync(distortedFixturePath, 'utf8'));

function compareChannelMajor(label, actual, expectedChannels, tolerance = 2e-6) {
  const expected = [];
  for (const channel of expectedChannels) {
    for (const row of channel) expected.push(...row);
  }
  assert.equal(actual.length, expected.length, `${label}: feature tensor length mismatch`);
  let maxAbs = 0;
  let sumAbs = 0;
  for (let i = 0; i < actual.length; i += 1) {
    const delta = Math.abs(actual[i] - expected[i]);
    maxAbs = Math.max(maxAbs, delta);
    sumAbs += delta;
  }
  assert.ok(maxAbs <= tolerance,
    `${label}: maximum absolute error ${maxAbs} exceeds ${tolerance}; mean=${sumAbs / actual.length}`);
  console.log(`${label}: maxAbs=${maxAbs.toExponential(3)}, meanAbs=${(sumAbs / actual.length).toExponential(3)}`);
}

const hIdeal = fixture.h_ideal.flat();
compareChannelMajor(
  'projection geometry schema v3',
  projectionGeometryV3(fixture.grid_xy, fixture.n, fixture.width, fixture.height, hIdeal),
  fixture.features_v3,
);
compareChannelMajor(
  'projection geometry schema v1',
  projectionGeometryLegacyV1(fixture.grid_xy, fixture.n, fixture.width, fixture.height),
  fixture.features_v1,
);

const homography = getPerspectiveTransform(fixture.corners, fixture.destination);
const expectedHomography = fixture.homography.flat();
const maxH = Math.max(...homography.map((value, i) => Math.abs(value - expectedHomography[i])));
assert.ok(maxH < 2e-8, `homography max absolute error ${maxH} exceeds 2e-8`);
console.log(`four-point homography reference helper: maxAbs=${maxH.toExponential(3)}`);

compareChannelMajor(
  'projection geometry schema v3 with Brown-Conrady distortion',
  projectionGeometryV3(
    distortedFixture.grid_xy, distortedFixture.n, distortedFixture.width, distortedFixture.height,
    distortedFixture.h_ideal.flat(), distortedFixture.distortion,
  ),
  distortedFixture.features_v3,
  2e-6,
);
