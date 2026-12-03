// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
/*
 * Browser-side image resampling intended to track the project's OpenCV CPU
 * preprocessing closely without loading OpenCV.js or requiring a server.
 *
 * - cv2.resize(..., INTER_AREA) equivalent area integration for reductions.
 * - cv2.resize(..., INTER_CUBIC) style half-pixel cubic enlargement (A=-0.75).
 * - cv2.remap(..., INTER_CUBIC) style 1/32-pixel map quantization and constant
 *   border sampling. OpenCV's internal fixed-point coefficient arithmetic is
 *   not duplicated bit-for-bit, but this is substantially closer than Canvas
 *   drawImage/CSS resampling or an unquantized, renormalized cubic sampler.
 */

const CUBIC_A = -0.75;
const REMAP_INTER_BITS = 5;
const REMAP_INTER_TAB_SIZE = 1 << REMAP_INTER_BITS;

export function roundToEven(value) {
  if (!Number.isFinite(value)) return 0;
  const lower = Math.floor(value), fraction = value - lower;
  if (fraction < 0.5) return lower;
  if (fraction > 0.5) return lower + 1;
  return lower % 2 === 0 ? lower : lower + 1;
}

function clampByteRound(value) {
  // OpenCV's 8-bit resize path rounds during conversion and saturates.
  return Math.max(0, Math.min(255, Math.floor(value + 0.5)));
}

function cubicWeight(distance) {
  const x = Math.abs(distance), a = CUBIC_A;
  if (x <= 1) return (a + 2) * x * x * x - (a + 3) * x * x + 1;
  if (x < 2) return a * x * x * x - 5 * a * x * x + 8 * a * x - 4 * a;
  return 0;
}

function cubicAxisTaps(sourceLength, destinationLength, destinationIndex) {
  // OpenCV resize uses the half-pixel mapping. Its edge handling replicates the
  // nearest source pixel instead of introducing a constant/transparent border.
  const scale = sourceLength / destinationLength;
  const coordinate = (destinationIndex + 0.5) * scale - 0.5;
  const base = Math.floor(coordinate), taps = [];
  for (let k = -1; k <= 2; k++) {
    const rawIndex = base + k;
    taps.push([Math.max(0, Math.min(sourceLength - 1, rawIndex)), cubicWeight(coordinate - rawIndex)]);
  }
  return taps;
}

function areaAxisTaps(sourceLength, destinationLength, destinationIndex) {
  const scale = sourceLength / destinationLength;
  const begin = destinationIndex * scale, end = (destinationIndex + 1) * scale;
  const first = Math.floor(begin), last = Math.min(sourceLength - 1, Math.ceil(end) - 1);
  const taps = [];
  for (let i = first; i <= last; i++) {
    const overlap = Math.max(0, Math.min(end, i + 1) - Math.max(begin, i));
    if (overlap > 0) taps.push([i, overlap / scale]);
  }
  return taps;
}

/** Resize RGBA pixels using OpenCV-like INTER_AREA / INTER_CUBIC semantics. */
export function resizeRgbPixels(source, sourceWidth, sourceHeight, destinationWidth, destinationHeight) {
  const sw = Number(sourceWidth), sh = Number(sourceHeight), dw = Number(destinationWidth), dh = Number(destinationHeight);
  if (![sw, sh, dw, dh].every(Number.isInteger) || sw < 1 || sh < 1 || dw < 1 || dh < 1)
    throw new Error("Image resize dimensions must be positive integers.");
  if (!source || source.length !== sw * sh * 4) throw new Error("Image resize source must be an RGBA buffer matching its dimensions.");
  if (sw === dw && sh === dh) return new Uint8ClampedArray(source);

  const reducing = dw < sw || dh < sh;
  const xTaps = Array.from({ length: dw }, (_, x) => reducing
    ? areaAxisTaps(sw, dw, x) : cubicAxisTaps(sw, dw, x));
  const yTaps = Array.from({ length: dh }, (_, y) => reducing
    ? areaAxisTaps(sh, dh, y) : cubicAxisTaps(sh, dh, y));
  const output = new Uint8ClampedArray(dw * dh * 4);

  for (let y = 0; y < dh; y++) {
    const rowTaps = yTaps[y];
    for (let x = 0; x < dw; x++) {
      const columnTaps = xTaps[x];
      let r = 0, g = 0, b = 0, total = 0;
      for (const [sy, wy] of rowTaps) {
        for (const [sx, wx] of columnTaps) {
          const weight = wy * wx, si = (sy * sw + sx) * 4;
          r += source[si] * weight;
          g += source[si + 1] * weight;
          b += source[si + 2] * weight;
          total += weight;
        }
      }
      const oi = (y * dw + x) * 4;
      // Area weights sum to one. Cubic kernels also sum to one; retain a
      // defensive normalization only for floating point round-off here.
      const inv = total > 1e-12 ? 1 / total : 0;
      output[oi] = clampByteRound(r * inv);
      output[oi + 1] = clampByteRound(g * inv);
      output[oi + 2] = clampByteRound(b * inv);
      output[oi + 3] = 255;
    }
  }
  return output;
}

function median(values) {
  values.sort((a, b) => a - b);
  if (!values.length) return 0;
  const middle = Math.floor(values.length / 2);
  return values.length & 1 ? values[middle] : (values[middle - 1] + values[middle]) / 2;
}

/** Match image_utils.estimate_border_color_rgb, including duplicated corners. */
export function estimateBorderColorRgb(source, width, height) {
  const w = Number(width), h = Number(height);
  if (!source || source.length !== w * h * 4 || w < 2 || h < 2)
    throw new Error("Cannot estimate a border color from invalid image dimensions.");
  const band = Math.max(2, roundToEven(Math.min(w, h) * 0.025));
  const samples = [[], [], []];
  const add = (x, y) => {
    const i = (y * w + x) * 4;
    samples[0].push(source[i]); samples[1].push(source[i + 1]); samples[2].push(source[i + 2]);
  };
  // Deliberately separate the four strips, as NumPy concatenate does. The
  // corner pixels occur twice in the original Python implementation.
  for (let y = 0; y < band; y++) for (let x = 0; x < w; x++) add(x, y);
  for (let y = h - band; y < h; y++) for (let x = 0; x < w; x++) add(x, y);
  for (let y = 0; y < h; y++) for (let x = 0; x < band; x++) add(x, y);
  for (let y = 0; y < h; y++) for (let x = w - band; x < w; x++) add(x, y);
  return samples.map(channel => Math.max(0, Math.min(255, roundToEven(median(channel)))));
}

function quantizeRemapCoordinate(value) {
  // Python builds float32 map_x/map_y before cv2.remap. OpenCV then stores a
  // 5-bit fractional coordinate (INTER_BITS=5) using nearest-even cvRound.
  const mapValue = Math.fround(value);
  const fixed = roundToEven(mapValue * REMAP_INTER_TAB_SIZE);
  const base = Math.floor(fixed / REMAP_INTER_TAB_SIZE);
  return { base, fraction: fixed - base * REMAP_INTER_TAB_SIZE };
}

function remapCubicAxisWeights(fraction) {
  const f = fraction / REMAP_INTER_TAB_SIZE;
  return [cubicWeight(f + 1), cubicWeight(f), cubicWeight(1 - f), cubicWeight(2 - f)];
}

/**
 * OpenCV INTER_CUBIC remap approximation. Each out-of-bounds tap receives the
 * constant estimated border value. Crucially, the weights are NOT renormalized
 * at the image boundary (cv2.BORDER_CONSTANT behavior).
 */
export function remapCubicRgbPixels(source, sourceWidth, sourceHeight, mapX, mapY, outputWidth, outputHeight) {
  const w = Number(sourceWidth), h = Number(sourceHeight), ow = Number(outputWidth), oh = Number(outputHeight);
  if (!source || source.length !== w * h * 4 || mapX?.length !== ow * oh || mapY?.length !== ow * oh)
    throw new Error("Cubic remap received inconsistent source or map dimensions.");
  const border = estimateBorderColorRgb(source, w, h), out = new Uint8ClampedArray(ow * oh * 4);
  for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
    const oi = (y * ow + x) * 4, mapIndex = y * ow + x;
    const sx = mapX[mapIndex], sy = mapY[mapIndex];
    if (!Number.isFinite(sx) || !Number.isFinite(sy)) {
      out[oi] = border[0]; out[oi + 1] = border[1]; out[oi + 2] = border[2]; out[oi + 3] = 255;
      continue;
    }
    const qx = quantizeRemapCoordinate(sx), qy = quantizeRemapCoordinate(sy);
    const wx = remapCubicAxisWeights(qx.fraction), wy = remapCubicAxisWeights(qy.fraction);
    let r = 0, g = 0, b = 0;
    for (let ky = -1; ky <= 2; ky++) {
      const py = qy.base + ky, yWeight = wy[ky + 1];
      for (let kx = -1; kx <= 2; kx++) {
        const px = qx.base + kx;
        // OpenCV's remap table stores the separable cubic product as signed
        // 15-bit fixed-point coefficients. Quantizing the 2-D coefficient is
        // important for reproducing its 8-bit pixel rounding.
        const weight = roundToEven(yWeight * wx[kx + 1] * 32768);
        let sr, sg, sb;
        if (px < 0 || px >= w || py < 0 || py >= h) {
          sr = border[0]; sg = border[1]; sb = border[2];
        } else {
          const si = (py * w + px) * 4;
          sr = source[si]; sg = source[si + 1]; sb = source[si + 2];
        }
        r += sr * weight; g += sg * weight; b += sb * weight;
      }
    }
    // FixedPtCast's 15-bit descale: round half up, then saturate to uint8.
    out[oi] = Math.max(0, Math.min(255, Math.floor(r / 32768 + 0.5)));
    out[oi + 1] = Math.max(0, Math.min(255, Math.floor(g / 32768 + 0.5)));
    out[oi + 2] = Math.max(0, Math.min(255, Math.floor(b / 32768 + 0.5)));
    out[oi + 3] = 255;
  }
  return out;
}

export function resizeRgbCanvas(sourceCanvas, destinationWidth, destinationHeight) {
  const sourceImage = sourceCanvas.getContext("2d", { willReadFrequently: true })
    .getImageData(0, 0, sourceCanvas.width, sourceCanvas.height);
  const pixels = resizeRgbPixels(sourceImage.data, sourceCanvas.width, sourceCanvas.height,
    destinationWidth, destinationHeight);
  const canvas = document.createElement("canvas"); canvas.width = destinationWidth; canvas.height = destinationHeight;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  const output = context.createImageData(destinationWidth, destinationHeight);
  output.data.set(pixels); context.putImageData(output, 0, 0);
  return canvas;
}

export function remapCubicRgbCanvas(sourceCanvas, mapX, mapY, outputWidth, outputHeight) {
  const sourceImage = sourceCanvas.getContext("2d", { willReadFrequently: true })
    .getImageData(0, 0, sourceCanvas.width, sourceCanvas.height);
  const pixels = remapCubicRgbPixels(sourceImage.data, sourceCanvas.width, sourceCanvas.height,
    mapX, mapY, outputWidth, outputHeight);
  const canvas = document.createElement("canvas"); canvas.width = outputWidth; canvas.height = outputHeight;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  const output = context.createImageData(outputWidth, outputHeight);
  output.data.set(pixels); context.putImageData(output, 0, 0);
  return canvas;
}
