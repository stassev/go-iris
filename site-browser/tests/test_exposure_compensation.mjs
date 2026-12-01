// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { exposureCompensationImageData } from "../exposure-compensation.mjs";

function linearToByte(value) {
  const x = Math.max(0, Math.min(1, value));
  const encoded = x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
  return Math.round(encoded * 255);
}
function image(width, height, fill) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const rgb = fill(x, y);
      data[i] = rgb[0]; data[i + 1] = rgb[1]; data[i + 2] = rgb[2]; data[i + 3] = 255;
    }
  }
  return { width, height, data };
}

const ordinary = image(12, 10, (x, y) => [120 + x, 105 + y, 90 + Math.floor((x + y) / 2)]);
const unchanged = exposureCompensationImageData(ordinary, 0);
assert.deepEqual(Array.from(unchanged.data), Array.from(ordinary.data), "0 EV without clipping is bit-exact");
assert.equal(unchanged.report.clipped_channel_count, 0);

const gray = image(4, 4, () => [128, 128, 128]);
const darker = exposureCompensationImageData(gray, -1);
assert.ok(darker.data[0] < 100 && darker.data[0] > 85, "EV scaling occurs in linear-light sRGB");
assert.equal(darker.report.exposure_ev, -1);

const gradient = image(40, 8, x => {
  const greenLinear = 0.66 + 0.19 * x / 39;
  const redLinear = greenLinear * 1.32;
  const blueLinear = greenLinear * 0.78;
  return [linearToByte(redLinear), linearToByte(greenLinear), linearToByte(blueLinear)];
});
const restored = exposureCompensationImageData(gradient, -1);
const at = (x, channel) => restored.data[(3 * gradient.width + x) * 4 + channel];
assert.ok(restored.report.clipped_channel_count > 0);
assert.ok(restored.report.recovered_partial_channels > 0);
assert.ok(at(39, 0) < 255, "the reconstructed red highlight should no longer be blown out");
assert.ok(at(39, 0) > at(39, 1), "reconstruction should retain red/green channel ordering");
assert.ok(at(39, 0) > at(25, 0), "the recovered highlight should preserve the surviving brightness gradient");

const hotspot = image(9, 9, (x, y) => [
  linearToByte(0.55 + 0.01 * x),
  linearToByte(0.48 + 0.01 * y),
  linearToByte(0.42 + 0.005 * (x + y)),
]);
const center = (4 * 9 + 4) * 4;
hotspot.data[center] = 255; hotspot.data[center + 1] = 255; hotspot.data[center + 2] = 255;
const hotspotResult = exposureCompensationImageData(hotspot, -1);
assert.equal(hotspotResult.report.fully_clipped_pixel_count, 1);
assert.equal(hotspotResult.report.spatially_recovered_fully_clipped_pixels, 1);
assert.ok(hotspotResult.data[center] < 255);
assert.equal(hotspotResult.data[center + 3], 255);

for (const invalid of [-4.1, 2.1, NaN, Infinity, ""]) {
  assert.throws(() => exposureCompensationImageData(gray, invalid), /between -4.0 and \+2.0 EV/);
}




const solidWhite = image(7, 7, () => [255, 255, 255]);
const unrecoverable = exposureCompensationImageData(solidWhite, -1);
assert.equal(unrecoverable.report.fully_clipped_pixel_count, 49);
assert.equal(unrecoverable.report.spatially_recovered_fully_clipped_pixels, 0);
assert.equal(unrecoverable.report.unrecoverable_fully_clipped_pixels, 49);

console.log("Exposure compensation: linear EV scaling, clipped-channel reconstruction, spatial highlight recovery, unrecoverable-highlight accounting and validation passed");


// Two-channel clipping on warm wood must retain its yellow/orange chromaticity.
const warmBoard = image(24, 16, (x, y) => [
  linearToByte(0.78 + 0.08 * x / 23),
  linearToByte(0.54 + 0.06 * y / 15),
  linearToByte(0.25 + 0.03 * (x + y) / 38),
]);
for (let y = 5; y <= 10; y++) for (let x = 8; x <= 15; x++) {
  const i = (y * warmBoard.width + x) * 4;
  warmBoard.data[i] = 255;
  warmBoard.data[i + 1] = 255;
}
const warmRestored = exposureCompensationImageData(warmBoard, -1);
const warmCenter = (8 * warmBoard.width + 11) * 4;
assert.ok(warmRestored.data[warmCenter] < 255 && warmRestored.data[warmCenter + 1] < 255,
  "both clipped warm-board channels should be reconstructed before exposure scaling");
assert.ok(warmRestored.data[warmCenter] > warmRestored.data[warmCenter + 1] &&
  warmRestored.data[warmCenter + 1] > warmRestored.data[warmCenter + 2],
  "two-channel recovery must preserve the warm board's R>G>B ordering");
assert.ok(warmRestored.report.recovered_partial_channels >= 2);

// A broad all-channel-clipped patch embedded in a warm board is reconstructed
// from its own perimeter, not from an unrelated image-wide color average.
const warmPatch = image(48, 40, (x, y) => [
  linearToByte(0.76 + 0.035 * x / 47),
  linearToByte(0.53 + 0.025 * y / 39),
  linearToByte(0.28 + 0.02 * (x + y) / 86),
]);
for (let y = 14; y <= 25; y++) for (let x = 17; x <= 30; x++) {
  const i = (y * warmPatch.width + x) * 4;
  warmPatch.data[i] = warmPatch.data[i + 1] = warmPatch.data[i + 2] = 255;
}
const warmPatchResult = exposureCompensationImageData(warmPatch, -1);
const warmPatchCenter = (20 * warmPatch.width + 23) * 4;
assert.ok(warmPatchResult.data[warmPatchCenter] < 255);
assert.ok(warmPatchResult.data[warmPatchCenter] > warmPatchResult.data[warmPatchCenter + 1] &&
  warmPatchResult.data[warmPatchCenter + 1] > warmPatchResult.data[warmPatchCenter + 2],
  "large clipped board regions should inherit the surrounding warm color rather than turn neutral white");
assert.ok(warmPatchResult.report.spatially_recovered_fully_clipped_pixels > 0);
assert.equal(warmPatchResult.report.unrecoverable_fully_clipped_pixels, 0);

// A clipped white-stone core should prefer the bright neutral rim over the
// darker orange board immediately outside the stone.
const whiteStone = image(35, 35, (x, y) => {
  const distance = Math.hypot(x - 17, y - 17);
  return distance < 6
    ? [linearToByte(0.86 - 0.015 * distance), linearToByte(0.86 - 0.015 * distance), linearToByte(0.86 - 0.015 * distance)]
    : [linearToByte(0.58), linearToByte(0.39), linearToByte(0.20)];
});
for (let y = 14; y <= 20; y++) for (let x = 14; x <= 20; x++) {
  if (Math.hypot(x - 17, y - 17) > 3) continue;
  const i = (y * whiteStone.width + x) * 4;
  whiteStone.data[i] = whiteStone.data[i + 1] = whiteStone.data[i + 2] = 255;
}
const whiteStoneResult = exposureCompensationImageData(whiteStone, -1);
const stoneCenter = (17 * whiteStone.width + 17) * 4;
const stoneRgb = [whiteStoneResult.data[stoneCenter], whiteStoneResult.data[stoneCenter + 1], whiteStoneResult.data[stoneCenter + 2]];
assert.ok(Math.max(...stoneRgb) - Math.min(...stoneRgb) <= 2,
  "white-stone highlight reconstruction should remain neutral, not inherit the orange board");
assert.ok(whiteStoneResult.report.spatially_recovered_fully_clipped_pixels > 0);

// Transparent pixels and their alpha are preserved exactly.
const alphaImage = image(5, 5, () => [120, 130, 140]);
alphaImage.data[3] = 0;
const alphaResult = exposureCompensationImageData(alphaImage, -0.5);
assert.equal(alphaResult.data[3], 0);
assert.equal(alphaResult.data[7], 255);

console.log("Additional highlight tests passed: two-channel warm-board clipping, broad warm patches, neutral white-stone cores and alpha preservation.");
