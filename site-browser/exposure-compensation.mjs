// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
//
// JPEG/RGB highlight recovery inspired by darktable's "inpaint opposed" and
// segmentation-based methods. This is not a RAW/Bayer demosaicing algorithm.

const MIN_EXPOSURE_EV = -4;
const MAX_EXPOSURE_EV = 2;
const HIGHLIGHT_CLIP_BYTE = 250;
const HIGHLIGHT_SAMPLE_MAX = 245;
const HISTOGRAM_BINS = 256;
const MAX_CHANNEL_RATIO = 4;
const OPPOSED_OFFSET_RANGE = 0.75;
const LOCAL_RADIUS = 3;
const MAX_BOUNDARY_SAMPLES = 8192;

const LINEAR_SRGB = new Float32Array(256);
for (let i = 0; i < LINEAR_SRGB.length; i++) {
  const value = i / 255;
  LINEAR_SRGB[i] = value <= 0.04045 ? value / 12.92 : Math.pow((value + 0.055) / 1.055, 2.4);
}

function encodeLinearSrgb(value) {
  const linear = Math.max(0, Math.min(1, value));
  const encoded = linear <= 0.0031308
    ? 12.92 * linear
    : 1.055 * Math.pow(linear, 1 / 2.4) - 0.055;
  return Math.round(encoded * 255);
}

function median(values) {
  if (!values.length) return null;
  values.sort((a, b) => a - b);
  const middle = Math.floor(values.length / 2);
  return values.length % 2 ? values[middle] : (values[middle - 1] + values[middle]) / 2;
}

function histogramMedian(histogram, count, min, max) {
  if (!count) return Number.NaN;
  const target = Math.ceil(count / 2);
  let cumulative = 0;
  for (let i = 0; i < histogram.length; i++) {
    cumulative += histogram[i];
    if (cumulative >= target) return min + (i + 0.5) / histogram.length * (max - min);
  }
  return max;
}

function opposedReference(linear, channel) {
  const otherA = channel === 0 ? linear[1] : linear[0];
  const otherB = channel === 2 ? linear[1] : linear[2];
  // Darktable's opposed estimate averages cube-root channel values, then
  // returns to linear light.
  return Math.pow((Math.cbrt(Math.max(0, otherA)) + Math.cbrt(Math.max(0, otherB))) * 0.5, 3);
}

function estimateGlobalEvidence(data, pixelCount) {
  const ratioHistograms = Array.from({ length: 9 }, () => new Uint32Array(HISTOGRAM_BINS));
  const ratioCounts = new Uint32Array(9);
  const offsetHistograms = Array.from({ length: 3 }, () => new Uint32Array(HISTOGRAM_BINS));
  const offsetCounts = new Uint32Array(3);
  const stride = Math.max(1, Math.floor(pixelCount / 60000));

  for (let pixel = 0; pixel < pixelCount; pixel += stride) {
    const i = pixel * 4;
    if (data[i + 3] === 0) continue;
    const values = [data[i], data[i + 1], data[i + 2]];
    const linear = [LINEAR_SRGB[values[0]], LINEAR_SRGB[values[1]], LINEAR_SRGB[values[2]]];
    const allUsable = values.every(value => value < HIGHLIGHT_SAMPLE_MAX);
    const maximum = Math.max(values[0], values[1], values[2]);

    if (allUsable && maximum >= 128) {
      for (let target = 0; target < 3; target++) {
        const residual = linear[target] - opposedReference(linear, target);
        const bin = Math.max(0, Math.min(HISTOGRAM_BINS - 1,
          Math.floor((residual + OPPOSED_OFFSET_RANGE) /
            (2 * OPPOSED_OFFSET_RANGE) * HISTOGRAM_BINS)));
        offsetHistograms[target][bin]++;
        offsetCounts[target]++;
      }
    }

    for (let target = 0; target < 3; target++) {
      if (values[target] < 12 || values[target] > HIGHLIGHT_SAMPLE_MAX) continue;
      for (let anchor = 0; anchor < 3; anchor++) {
        const anchorValue = values[anchor];
        if (target === anchor || anchorValue < 24 || anchorValue > HIGHLIGHT_SAMPLE_MAX ||
            Math.max(values[target], anchorValue) < 96) continue;
        const ratio = Math.max(0, Math.min(MAX_CHANNEL_RATIO,
          LINEAR_SRGB[values[target]] / LINEAR_SRGB[anchorValue]));
        const bin = Math.min(HISTOGRAM_BINS - 1,
          Math.floor(ratio / MAX_CHANNEL_RATIO * HISTOGRAM_BINS));
        const slot = target * 3 + anchor;
        ratioHistograms[slot][bin]++;
        ratioCounts[slot]++;
      }
    }
  }

  const ratios = new Float32Array(9);
  const offsets = new Float32Array(3);
  ratios.fill(Number.NaN);
  offsets.fill(Number.NaN);
  for (let slot = 0; slot < 9; slot++) {
    ratios[slot] = histogramMedian(ratioHistograms[slot], ratioCounts[slot], 0, MAX_CHANNEL_RATIO);
  }
  for (let channel = 0; channel < 3; channel++) {
    offsets[channel] = histogramMedian(
      offsetHistograms[channel], offsetCounts[channel],
      -OPPOSED_OFFSET_RANGE, OPPOSED_OFFSET_RANGE,
    );
  }
  return { ratios, offsets };
}

function localOpposedOffset(data, width, height, x, y, target) {
  const samples = [];
  for (let dy = -LOCAL_RADIUS; dy <= LOCAL_RADIUS; dy++) {
    const ny = y + dy;
    if (ny < 0 || ny >= height) continue;
    for (let dx = -LOCAL_RADIUS; dx <= LOCAL_RADIUS; dx++) {
      if (dx === 0 && dy === 0) continue;
      const nx = x + dx;
      if (nx < 0 || nx >= width) continue;
      const i = (ny * width + nx) * 4;
      if (data[i + 3] === 0 ||
          data[i] > HIGHLIGHT_SAMPLE_MAX || data[i + 1] > HIGHLIGHT_SAMPLE_MAX ||
          data[i + 2] > HIGHLIGHT_SAMPLE_MAX ||
          Math.max(data[i], data[i + 1], data[i + 2]) < 96) continue;
      const linear = [LINEAR_SRGB[data[i]], LINEAR_SRGB[data[i + 1]], LINEAR_SRGB[data[i + 2]]];
      samples.push(linear[target] - opposedReference(linear, target));
    }
  }
  return samples.length >= 3 ? median(samples) : Number.NaN;
}

function localChannelRatio(data, width, height, x, y, target, anchor) {
  const samples = [];
  for (let dy = -LOCAL_RADIUS; dy <= LOCAL_RADIUS; dy++) {
    const ny = y + dy;
    if (ny < 0 || ny >= height) continue;
    for (let dx = -LOCAL_RADIUS; dx <= LOCAL_RADIUS; dx++) {
      if (dx === 0 && dy === 0) continue;
      const nx = x + dx;
      if (nx < 0 || nx >= width) continue;
      const i = (ny * width + nx) * 4;
      const targetByte = data[i + target], anchorByte = data[i + anchor];
      if (data[i + 3] === 0 || targetByte < 12 || targetByte > HIGHLIGHT_SAMPLE_MAX ||
          anchorByte < 24 || anchorByte > HIGHLIGHT_SAMPLE_MAX ||
          Math.max(targetByte, anchorByte) < 96) continue;
      samples.push(LINEAR_SRGB[targetByte] / LINEAR_SRGB[anchorByte]);
    }
  }
  return samples.length >= 3 ? median(samples) : Number.NaN;
}

function isFullyClipped(data, pixelOffset) {
  return data[pixelOffset] >= HIGHLIGHT_CLIP_BYTE &&
    data[pixelOffset + 1] >= HIGHLIGHT_CLIP_BYTE &&
    data[pixelOffset + 2] >= HIGHLIGHT_CLIP_BYTE;
}

function solve3x3(matrix, vector) {
  const a = matrix.map((row, index) => [...row, vector[index]]);
  for (let col = 0; col < 3; col++) {
    let pivot = col;
    for (let row = col + 1; row < 3; row++) {
      if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) pivot = row;
    }
    if (Math.abs(a[pivot][col]) < 1e-10) return null;
    [a[col], a[pivot]] = [a[pivot], a[col]];
    const divisor = a[col][col];
    for (let k = col; k < 4; k++) a[col][k] /= divisor;
    for (let row = 0; row < 3; row++) {
      if (row === col) continue;
      const factor = a[row][col];
      for (let k = col; k < 4; k++) a[row][k] -= factor * a[col][k];
    }
  }
  return [a[0][3], a[1][3], a[2][3]];
}

function weightedMedian(samples, key) {
  const sorted = samples.map(sample => ({ value: sample[key], weight: sample.weight }))
    .sort((a, b) => a.value - b.value);
  const total = sorted.reduce((sum, item) => sum + item.weight, 0);
  let cumulative = 0;
  for (const item of sorted) {
    cumulative += item.weight;
    if (cumulative >= total * 0.5) return item.value;
  }
  return sorted.at(-1)?.value ?? 0;
}

function localSmoothness(data, width, height, x, y) {
  let sum = 0, sum2 = 0, count = 0;
  for (let dy = -1; dy <= 1; dy++) {
    const ny = y + dy;
    if (ny < 0 || ny >= height) continue;
    for (let dx = -1; dx <= 1; dx++) {
      const nx = x + dx;
      if (nx < 0 || nx >= width) continue;
      const i = (ny * width + nx) * 4;
      if (data[i + 3] === 0 || isFullyClipped(data, i)) continue;
      const luminance = 0.2126 * LINEAR_SRGB[data[i]] +
        0.7152 * LINEAR_SRGB[data[i + 1]] + 0.0722 * LINEAR_SRGB[data[i + 2]];
      sum += luminance;
      sum2 += luminance * luminance;
      count++;
    }
  }
  if (count < 2) return 0.5;
  const variance = Math.max(0, sum2 / count - (sum / count) ** 2);
  return 1 / (1 + 35 * Math.sqrt(variance));
}

function reconstructFullyClippedComponents(source, output, width, height) {
  const pixelCount = width * height;
  let queue = new Uint32Array(Math.min(pixelCount, 4096));
  let fullyClippedPixels = 0;
  let recoveredPixels = 0;
  let unrecoverablePixels = 0;
  let componentCount = 0;
  let recoveredComponents = 0;

  const push = (position, tail) => {
    if (tail >= queue.length) {
      const nextLength = Math.min(pixelCount, Math.max(queue.length * 2, tail + 1));
      const next = new Uint32Array(nextLength);
      next.set(queue);
      queue = next;
    }
    queue[tail] = position;
  };

  for (let seed = 0; seed < pixelCount; seed++) {
    const seedOffset = seed * 4;
    if (source[seedOffset + 3] === 0 || output[seedOffset + 3] === 0 ||
        !isFullyClipped(source, seedOffset)) continue;

    let head = 0, tail = 0;
    output[seedOffset + 3] = 0; // temporary visited mark; alpha is restored below
    push(seed, tail++);
    let sumX = 0, sumY = 0;
    while (head < tail) {
      const position = queue[head++];
      const x = position % width, y = Math.floor(position / width);
      sumX += x; sumY += y;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = x + dx;
          if (nx < 0 || nx >= width) continue;
          const neighbor = ny * width + nx, ni = neighbor * 4;
          if (source[ni + 3] === 0 || output[ni + 3] === 0 || !isFullyClipped(source, ni)) continue;
          output[ni + 3] = 0;
          push(neighbor, tail++);
        }
      }
    }

    fullyClippedPixels += tail;
    componentCount++;

    // darktable's segmentation method treats each connected clipped region
    // separately and selects bright, locally smooth candidates from its rim.
    // We use the same principle on rendered RGB pixels, then fit a gentle
    // per-channel plane through that rim to continue broad board/stone gradients.
    const samples = [];
    const seenBoundary = new Set();
    const cx = sumX / tail, cy = sumY / tail;
    for (let q = 0; q < tail; q++) {
      const position = queue[q];
      const x = position % width, y = Math.floor(position / width);
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = x + dx;
          if (nx < 0 || nx >= width) continue;
          const neighborPosition = ny * width + nx;
          if (seenBoundary.has(neighborPosition)) continue;
          if (seenBoundary.size >= MAX_BOUNDARY_SAMPLES) continue;
          seenBoundary.add(neighborPosition);
          const ni = neighborPosition * 4;
          if (source[ni + 3] === 0 || isFullyClipped(source, ni)) continue;
          const r = LINEAR_SRGB[output[ni]], g = LINEAR_SRGB[output[ni + 1]], b = LINEAR_SRGB[output[ni + 2]];
          const luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b;
          if (luminance < 0.10 || Math.max(r, g, b) < 0.18) continue;
          const smoothness = localSmoothness(source, width, height, nx, ny);
          const weight = Math.max(0.015, luminance * luminance * smoothness);
          samples.push({ x: nx, y: ny, r, g, b, weight });
        }
      }
    }

    let retained = samples;
    if (samples.length >= 4) {
      const center = {
        r: weightedMedian(samples, "r"),
        g: weightedMedian(samples, "g"),
        b: weightedMedian(samples, "b"),
      };
      const distances = samples.map(sample => Math.hypot(
        sample.r - center.r, sample.g - center.g, sample.b - center.b,
      ));
      const threshold = Math.max(0.035, (median(distances.slice()) || 0) * 2.5 + 0.012);
      const filtered = samples.filter((sample, index) => distances[index] <= threshold);
      if (filtered.length >= 3) retained = filtered;
    }

    if (retained.length < 3) {
      unrecoverablePixels += tail;
      continue;
    }

    const matrix = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    const vectors = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    const mins = [Infinity, Infinity, Infinity], maxs = [-Infinity, -Infinity, -Infinity];
    let totalWeight = 0;
    for (const sample of retained) {
      const dx = sample.x - cx, dy = sample.y - cy;
      const terms = [1, dx, dy], values = [sample.r, sample.g, sample.b];
      totalWeight += sample.weight;
      for (let row = 0; row < 3; row++) {
        for (let col = 0; col < 3; col++) matrix[row][col] += sample.weight * terms[row] * terms[col];
        for (let channel = 0; channel < 3; channel++) vectors[channel][row] += sample.weight * terms[row] * values[channel];
      }
      for (let channel = 0; channel < 3; channel++) {
        mins[channel] = Math.min(mins[channel], values[channel]);
        maxs[channel] = Math.max(maxs[channel], values[channel]);
      }
    }
    const planes = vectors.map(vector => solve3x3(matrix, vector));
    const means = [0, 1, 2].map(channel =>
      retained.reduce((sum, sample) => sum + sample.weight * sample[["r", "g", "b"][channel]], 0) /
      Math.max(1e-12, totalWeight));

    for (let q = 0; q < tail; q++) {
      const position = queue[q], x = position % width, y = Math.floor(position / width);
      const dx = x - cx, dy = y - cy;
      const values = [0, 1, 2].map(channel => {
        const plane = planes[channel];
        const estimate = plane ? plane[0] + plane[1] * dx + plane[2] * dy : means[channel];
        // A clipped area cannot safely extrapolate beyond its observed rim.
        return Math.max(0, Math.min(1,
          Math.max(mins[channel] - 0.08, Math.min(maxs[channel] + 0.08, estimate))));
      });
      const i = position * 4;
      output[i] = encodeLinearSrgb(values[0]);
      output[i + 1] = encodeLinearSrgb(values[1]);
      output[i + 2] = encodeLinearSrgb(values[2]);
    }
    recoveredPixels += tail;
    recoveredComponents++;
  }

  // Keep the temporary visited marker until every component has been found;
  // restore source alpha only after the complete scan.
  for (let pixel = 0; pixel < pixelCount; pixel++) {
    const i = pixel * 4;
    if (source[i + 3] !== 0 && isFullyClipped(source, i)) output[i + 3] = source[i + 3];
  }

  return {
    fullyClippedPixels,
    recoveredPixels,
    unrecoverablePixels,
    componentCount,
    recoveredComponents,
  };
}

/**
 * Apply exposure compensation in linear-light sRGB.
 *
 * Partially clipped channels use an opposing-channel estimate plus a robust
 * local chrominance correction (darktable's inpaint-opposed principle). If two
 * channels are clipped, the remaining channel anchors a local channel ratio.
 * Fully clipped connected areas are handled per component using smooth,
 * bright boundary candidates and a bounded gradient continuation. This is an
 * estimate, not recovery of information that was never recorded.
 */
export function exposureCompensationImageData(imageData, exposureEv) {
  const width = Number(imageData?.width);
  const height = Number(imageData?.height);
  const source = imageData?.data;
  const ev = Number(exposureEv);
  if (!Number.isInteger(width) || width < 1 || !Number.isInteger(height) || height < 1 ||
      !source || source.length !== width * height * 4) {
    throw new Error("Exposure compensation requires a valid RGBA ImageData object.");
  }
  if ((typeof exposureEv === "string" && exposureEv.trim() === "") ||
      !Number.isFinite(ev) || ev < MIN_EXPOSURE_EV || ev > MAX_EXPOSURE_EV) {
    throw new Error("Exposure compensation must be between -4.0 and +2.0 EV.");
  }

  const pixelCount = width * height;
  const scale = Math.pow(2, ev);
  const output = new Uint8ClampedArray(source);
  const global = estimateGlobalEvidence(source, pixelCount);
  let clippedChannelCount = 0;
  let recoveredPartialChannels = 0;
  let unrecoverablePartialChannels = 0;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      if (source[i + 3] === 0) continue;
      const red = source[i], green = source[i + 1], blue = source[i + 2];
      const clipped = [red >= HIGHLIGHT_CLIP_BYTE, green >= HIGHLIGHT_CLIP_BYTE, blue >= HIGHLIGHT_CLIP_BYTE];
      const clippedCount = Number(clipped[0]) + Number(clipped[1]) + Number(clipped[2]);
      clippedChannelCount += clippedCount;
      if (clippedCount === 3) {
        clippedChannelCount += 3;
        continue; // reconstructed as a connected component below
      }
      if (clippedCount === 0 && scale === 1) continue;

      const linear = [LINEAR_SRGB[red], LINEAR_SRGB[green], LINEAR_SRGB[blue]];
      if (clippedCount === 1) {
        const target = clipped[0] ? 0 : clipped[1] ? 1 : 2;
        let offset = localOpposedOffset(source, width, height, x, y, target);
        if (!Number.isFinite(offset)) offset = global.offsets[target];
        if (Number.isFinite(offset)) recoveredPartialChannels++;
        else unrecoverablePartialChannels++;
        const estimate = opposedReference(linear, target) + (Number.isFinite(offset) ? offset : 0);
        linear[target] = Math.max(0, Math.min(1, estimate));
      } else if (clippedCount === 2) {
        const anchor = clipped[0] ? (clipped[1] ? 2 : 1) : 0;
        const anchorLinear = linear[anchor];
        for (let target = 0; target < 3; target++) {
          if (!clipped[target]) continue;
          let ratio = localChannelRatio(source, width, height, x, y, target, anchor);
          if (!Number.isFinite(ratio)) ratio = global.ratios[target * 3 + anchor];
          if (Number.isFinite(ratio)) {
            linear[target] = Math.max(0, Math.min(1, anchorLinear * ratio));
            recoveredPartialChannels++;
          } else {
            unrecoverablePartialChannels++;
          }
        }
      }

      output[i] = encodeLinearSrgb(linear[0] * scale);
      output[i + 1] = encodeLinearSrgb(linear[1] * scale);
      output[i + 2] = encodeLinearSrgb(linear[2] * scale);
    }
  }

  const full = reconstructFullyClippedComponents(source, output, width, height);
  // Exposure is applied after reconstruction, also for pixels belonging to
  // all-channel clipped components.
  if (scale !== 1) {
    for (let pixel = 0; pixel < pixelCount; pixel++) {
      const i = pixel * 4;
      if (source[i + 3] === 0) continue;
      if (!isFullyClipped(source, i)) continue;
      output[i] = encodeLinearSrgb(LINEAR_SRGB[output[i]] * scale);
      output[i + 1] = encodeLinearSrgb(LINEAR_SRGB[output[i + 1]] * scale);
      output[i + 2] = encodeLinearSrgb(LINEAR_SRGB[output[i + 2]] * scale);
    }
  }

  return {
    data: output,
    report: {
      exposure_ev: ev,
      linear_exposure_scale: scale,
      highlight_threshold_srgb: HIGHLIGHT_CLIP_BYTE,
      clipped_channel_count: clippedChannelCount,
      recovered_partial_channels: recoveredPartialChannels,
      unrecoverable_partial_channels: unrecoverablePartialChannels,
      fully_clipped_pixel_count: full.fullyClippedPixels,
      spatially_recovered_fully_clipped_pixels: full.recoveredPixels,
      unrecoverable_fully_clipped_pixels: full.unrecoverablePixels,
      fully_clipped_component_count: full.componentCount,
      reconstructed_fully_clipped_components: full.recoveredComponents,
    },
  };
}

export function applyExposureCompensationCanvas(canvas, exposureEv) {
  if (!canvas || typeof canvas.getContext !== "function" || !canvas.width || !canvas.height) {
    throw new Error("Exposure compensation requires a non-empty canvas.");
  }
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("The browser could not read the photograph canvas.");
  const imageData = context.getImageData(0, 0, canvas.width, canvas.height);
  const adjusted = exposureCompensationImageData(imageData, exposureEv);
  imageData.data.set(adjusted.data);
  context.putImageData(imageData, 0, 0);
  return adjusted.report;
}
