// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from 'node:assert/strict';
import { canvasToNchw } from '../inference.mjs';

function fakeCanvas(width, height, rgba) {
  return {
    width, height,
    getContext() {
      return { getImageData() { return { data: new Uint8ClampedArray(rgba) }; } };
    },
  };
}

const canvas = fakeCanvas(3, 1, [
  0, 0, 0, 255,
  255, 255, 255, 255,
  255, 0, 0, 255,
]);
const original = Array.from(canvas.getContext().getImageData().data);
const rgb = canvasToNchw(canvas, 'rgb');
assert.deepEqual(Array.from(rgb), [0, 1, 1, 0, 1, 0, 0, 1, 0]);

const lab = canvasToNchw(canvas, 'lab');
assert.equal(lab.length, 9);
// Black, white, red: normalized CIELAB D65/2° (L*/100, a*/128, b*/128).
assert.ok(Math.abs(lab[0] - 0.0) < 1e-6, `black L*: ${lab[0]}`);
assert.ok(Math.abs(lab[1] - 1.0) < 1e-5, `white L*: ${lab[1]}`);
assert.ok(Math.abs(lab[2] - 0.5324) < 0.002, `red L*: ${lab[2]}`);
assert.ok(Math.abs(lab[5] - 0.625) < 0.01, `red a*: ${lab[5]}`);
assert.ok(Math.abs(lab[8] - 0.525) < 0.01, `red b*: ${lab[8]}`);
assert.deepEqual(Array.from(canvas.getContext().getImageData().data), original,
  'Lab tensor conversion must not mutate the RGB preview canvas');
assert.throws(() => canvasToNchw(canvas, 'hsv'), /Unsupported grid model color space/);

console.log('Grid RGB/Lab tensor preprocessing and RGB preview isolation passed.');

const { readFile } = await import('node:fs/promises');
const appSource = await readFile(new URL('../app.js', import.meta.url), 'utf8');
assert.ok(appSource.includes('canvasToNchw(crop.canvas,inputColorSpace)'),
  'browser grid model tensor must honor the color_space declared by the ONNX manifest');
assert.ok(appSource.includes('modelCanvas:crop.canvas'),
  'browser debug preview must retain the unmodified RGB crop canvas');
assert.ok(appSource.includes('inputColorSpace,blurDiagnostics:blurDiag'),
  'browser inference report must identify the model tensor color space');
