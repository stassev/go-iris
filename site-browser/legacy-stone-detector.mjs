// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
//
// Automatic stone-colour fallback ported from the original Go-Board-Fellow
// implementation by Svetlin Tassev:
// https://github.com/stassev/Go-Board-Fellow/blob/main/index.html
//
// The caller supplies the automatically rectified and white-balanced image,
// blurred with the original board-pitch-derived radius. This module performs
// the original 256x256 CIE-Lab sampling, four-cluster k-means (100 iterations),
// darkest/lightest cluster selection and nearest-cluster intersection labels.

const SAMPLE_GRID_SIZE = 256;
const CLUSTER_COUNT = 4;
const KMEANS_ITERATIONS = 100;

export function legacyRgbToLab(red, green, blue) {
  const pivotRgb = value => {
    const normalized = value / 255;
    return normalized > 0.04045
      ? ((normalized + 0.055) / 1.055) ** 2.4
      : normalized / 12.92;
  };
  const r = pivotRgb(red) * 100;
  const g = pivotRgb(green) * 100;
  const b = pivotRgb(blue) * 100;
  const x = r * 0.4124 + g * 0.3576 + b * 0.1805;
  const y = r * 0.2126 + g * 0.7152 + b * 0.0722;
  const z = r * 0.0193 + g * 0.1192 + b * 0.9505;
  const pivotXyz = value => value > 0.008856
    ? Math.cbrt(value)
    : 7.787 * value + 16 / 116;
  const fx = pivotXyz(x / 95.047);
  const fy = pivotXyz(y / 100.0);
  const fz = pivotXyz(z / 108.883);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function squaredLabDistance(pixels, offset, centre) {
  const d0 = pixels[offset] - centre[0];
  const d1 = pixels[offset + 1] - centre[1];
  const d2 = pixels[offset + 2] - centre[2];
  return d0 * d0 + d1 * d1 + d2 * d2;
}

function nearestCentre(pixels, offset, centres) {
  let best = 0;
  let bestDistance = Infinity;
  for (let k = 0; k < centres.length; k++) {
    const distance = squaredLabDistance(pixels, offset, centres[k]);
    if (distance < bestDistance) {
      bestDistance = distance;
      best = k;
    }
  }
  return best;
}

/** Faithful four-cluster Lab k-means, with deterministic brightness seeds. */
export function legacyKMeansCluster(labPixels, { k = CLUSTER_COUNT, iterations = KMEANS_ITERATIONS } = {}) {
  if (!(labPixels instanceof Float64Array) || labPixels.length % 3 !== 0 || labPixels.length < k * 3)
    throw new TypeError("Lab samples must be a Float64Array containing at least four RGB-to-Lab triplets.");
  if (k !== 4) throw new RangeError("The original Go-Board-Fellow detector uses exactly four colour clusters.");
  const count = labPixels.length / 3;
  let minL = Infinity, maxL = -Infinity, minIndex = 0, maxIndex = 0;
  for (let i = 0; i < count; i++) {
    const l = labPixels[i * 3];
    if (l < minL) { minL = l; minIndex = i; }
    if (l > maxL) { maxL = l; maxIndex = i; }
  }
  // Match the upstream seed selection exactly: both middle seeds independently
  // search all samples except the darkest and lightest. In low-contrast images
  // they can therefore coincide, as in the original implementation; k-means
  // retains an empty cluster's centre rather than inventing another seed.
  const chooseBrightnessSeed = target => {
    let bestIndex = 0, bestDifference = Infinity;
    for (let i = 0; i < count; i++) {
      if (i === minIndex || i === maxIndex) continue;
      const difference = Math.abs(labPixels[i * 3] - target);
      if (difference < bestDifference) { bestDifference = difference; bestIndex = i; }
    }
    return bestIndex;
  };
  const middleOne = chooseBrightnessSeed((minL + maxL) / 3);
  const middleTwo = chooseBrightnessSeed((minL + maxL) * 2 / 3);
  const seedIndices = [minIndex, middleOne, middleTwo, maxIndex];
  let centres = seedIndices.map(index => [
    labPixels[index * 3], labPixels[index * 3 + 1], labPixels[index * 3 + 2],
  ]);
  const labels = new Uint8Array(count);

  for (let iteration = 0; iteration < iterations; iteration++) {
    for (let i = 0; i < count; i++) labels[i] = nearestCentre(labPixels, i * 3, centres);
    const sums = Array.from({ length: k }, () => [0, 0, 0, 0]);
    for (let i = 0; i < count; i++) {
      const sum = sums[labels[i]], offset = i * 3;
      sum[0] += labPixels[offset];
      sum[1] += labPixels[offset + 1];
      sum[2] += labPixels[offset + 2];
      sum[3]++;
    }
    centres = centres.map((centre, index) => {
      const sum = sums[index];
      return sum[3] ? [sum[0] / sum[3], sum[1] / sum[3], sum[2] / sum[3]] : centre;
    });
  }

  const counts = new Array(k).fill(0);
  for (let i = 0; i < count; i++) counts[nearestCentre(labPixels, i * 3, centres)]++;
  return { centres, counts, seedIndices, iterations };
}

/**
 * Classify a board from already-blurred RGBA pixels of the rectified image.
 * gridFirst/gridLast are pixel coordinates on that 512x512 rectification.
 */
export function detectLegacyStoneBoard(imageData, {
  boardSize,
  gridFirst,
  gridLast,
  sampleGridSize = SAMPLE_GRID_SIZE,
  iterations = KMEANS_ITERATIONS,
} = {}) {
  const n = Number(boardSize);
  const first = Number(gridFirst), last = Number(gridLast);
  const width = Number(imageData?.width), height = Number(imageData?.height);
  const rgba = imageData?.data;
  if (![9, 13, 19].includes(n) || !Number.isFinite(first) || !Number.isFinite(last) || last <= first ||
      !Number.isInteger(width) || !Number.isInteger(height) || !rgba || rgba.length !== width * height * 4)
    throw new TypeError("Legacy stone detection needs a valid rectified RGBA image, board size and calibrated grid bounds.");
  const sampleCount = sampleGridSize * sampleGridSize;
  const labPixels = new Float64Array(sampleCount * 3);
  let index = 0;
  for (let row = 0; row < sampleGridSize; row++) {
    const y = Math.max(0, Math.min(height - 1, Math.floor(first + row * (last - first) / (sampleGridSize - 1))));
    for (let col = 0; col < sampleGridSize; col++) {
      const x = Math.max(0, Math.min(width - 1, Math.floor(first + col * (last - first) / (sampleGridSize - 1))));
      const offset = (y * width + x) * 4;
      const lab = legacyRgbToLab(rgba[offset], rgba[offset + 1], rgba[offset + 2]);
      labPixels[index++] = lab[0];
      labPixels[index++] = lab[1];
      labPixels[index++] = lab[2];
    }
  }
  const clustered = legacyKMeansCluster(labPixels, { iterations });
  let blackCluster = 0, whiteCluster = 0;
  for (let k = 1; k < clustered.centres.length; k++) {
    if (clustered.centres[k][0] < clustered.centres[blackCluster][0]) blackCluster = k;
    if (clustered.centres[k][0] > clustered.centres[whiteCluster][0]) whiteCluster = k;
  }
  if (blackCluster === whiteCluster || clustered.counts[blackCluster] === 0 || clustered.counts[whiteCluster] === 0)
    throw new Error("The original colour detector did not separate dark and light stone clusters.");

  const board = Array.from({ length: n }, () => Array(n).fill('.'));
  const pitch = (last - first) / (n - 1);
  for (let row = 0; row < n; row++) for (let col = 0; col < n; col++) {
    const x = Math.max(0, Math.min(width - 1, Math.floor(first + col * pitch)));
    const y = Math.max(0, Math.min(height - 1, Math.floor(first + row * pitch)));
    const offset = (y * width + x) * 4;
    const lab = legacyRgbToLab(rgba[offset], rgba[offset + 1], rgba[offset + 2]);
    const local = new Float64Array(lab);
    const cluster = nearestCentre(local, 0, clustered.centres);
    if (cluster === blackCluster) board[row][col] = 'X';
    else if (cluster === whiteCluster) board[row][col] = 'O';
  }
  return {
    board,
    diagnostics: {
      algorithm: "original-go-board-fellow-lab-kmeans",
      sampleGrid: `${sampleGridSize}x${sampleGridSize}`,
      iterations,
      centresLab: clustered.centres.map(centre => centre.map(value => Number(value.toFixed(3)))),
      clusterCounts: [...clustered.counts],
      blackCluster,
      whiteCluster,
      gridFirst: first,
      gridLast: last,
      boardPitchPx: pitch,
    },
  };
}
