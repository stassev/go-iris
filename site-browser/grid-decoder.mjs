// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
/*
 * Browser port of grid_vision_19_34_3/inference.py.
 *
 * Implements the production 19.34.3 heatmap -> full-lattice decoder:
 *   - subpixel local-maximum extraction and candidate budget
 *   - connected peak components + global/component convex-hull quads
 *   - one-to-one peak/grid matching and complete-grid scoring
 *   - robust projective + Brown-Conrady fit (RANSAC initialization, soft-L1 IRLS)
 *   - residual-peak reseeding
 *   - integer-origin and bounded pitch-contraction search
 *   - D4-equivalent hypothesis deduplication and ambiguity rejection
 *   - image grid-line evidence and soft ROI containment
 *
 * Numerical optimization and image sampling are implemented in plain JS so
 * this module has no Python, server, OpenCV.js, or other runtime dependency.
 */

export const GRID_SIZE_OPTIONS = [9, 13, 19];
const CANVAS = 512;
const FIT_CENTER = 256;
const FIT_SCALE = 256;

const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const dot2 = (a, b) => a[0] * b[0] + a[1] * b[1];
const cross2 = (a, b) => a[0] * b[1] - a[1] * b[0];
const hypot2 = p => Math.hypot(p[0], p[1]);
const sq = x => x * x;

function median(values) {
  if (!values.length) return 0;
  const a = Array.from(values).sort((x, y) => x - y);
  const m = Math.floor(a.length / 2);
  return a.length & 1 ? a[m] : 0.5 * (a[m - 1] + a[m]);
}
function percentile(values, q) {
  if (!values.length) return 0;
  const a = Array.from(values).sort((x, y) => x - y);
  const x = clamp(q, 0, 100) / 100 * (a.length - 1);
  const i = Math.floor(x), f = x - i;
  return i + 1 < a.length ? a[i] * (1 - f) + a[i + 1] * f : a[i];
}
function solveLinear(a, b, eps = 1e-12) {
  const n = b.length;
  const m = a.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(m[r][col]) > Math.abs(m[pivot][col])) pivot = r;
    if (!Number.isFinite(m[pivot][col]) || Math.abs(m[pivot][col]) <= eps) throw new Error("Singular linear system in geometric fit.");
    [m[col], m[pivot]] = [m[pivot], m[col]];
    const q = m[col][col];
    for (let c = col; c <= n; c++) m[col][c] /= q;
    for (let r = 0; r < n; r++) if (r !== col) {
      const f = m[r][col];
      if (f !== 0) for (let c = col; c <= n; c++) m[r][c] -= f * m[col][c];
    }
  }
  return m.map(row => row[n]);
}
function mat3Mul(a, b) {
  const o = new Array(9).fill(0);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) o[r * 3 + c] += a[r * 3 + k] * b[k * 3 + c];
  return o;
}
function mat3Det(m) {
  return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
}
function mat3Inv(m) {
  const d = mat3Det(m);
  if (!Number.isFinite(d) || Math.abs(d) < 1e-12) throw new Error("Perspective transform is singular.");
  return [
    (m[4] * m[8] - m[5] * m[7]) / d, (m[2] * m[7] - m[1] * m[8]) / d, (m[1] * m[5] - m[2] * m[4]) / d,
    (m[5] * m[6] - m[3] * m[7]) / d, (m[0] * m[8] - m[2] * m[6]) / d, (m[2] * m[3] - m[0] * m[5]) / d,
    (m[3] * m[7] - m[4] * m[6]) / d, (m[1] * m[6] - m[0] * m[7]) / d, (m[0] * m[4] - m[1] * m[3]) / d,
  ];
}
function projectH(h, x, y) {
  const d = h[6] * x + h[7] * y + h[8];
  if (!Number.isFinite(d) || Math.abs(d) < 1e-10) return [NaN, NaN];
  return [(h[0] * x + h[1] * y + h[2]) / d, (h[3] * x + h[4] * y + h[5]) / d];
}
function hparamsToMatrix(p) { return [p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], 1]; }
function matrixToHparams(h) {
  if (!h || h.length !== 9 || !h.every(Number.isFinite) || Math.abs(h[8]) < 1e-10) throw new Error("Invalid homography hypothesis.");
  const z = h.map(v => v / h[8]);
  return [z[0], z[1], z[2], z[3], z[4], z[5], z[6], z[7], 0, 0, 0, 0];
}
function brownDistort(point, k1, k2, p1, p2, center = FIT_CENTER, scale = FIT_SCALE) {
  const x = (point[0] - center) / scale, y = (point[1] - center) / scale, r2 = x * x + y * y;
  const radial = 1 + k1 * r2 + k2 * r2 * r2;
  return [center + scale * (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)), center + scale * (y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)];
}
export function brownDistortPoint(point, distortion, center = FIT_CENTER, scale = FIT_SCALE) {
  return brownDistort(point, distortion.k1 || 0, distortion.k2 || 0, distortion.p1 || 0, distortion.p2 || 0, center, scale);
}
function distortedProject(p, xy) {
  const h = hparamsToMatrix(p), d = p.slice(8, 12), out = new Array(xy.length);
  for (let i = 0; i < xy.length; i++) out[i] = brownDistort(projectH(h, xy[i][0], xy[i][1]), ...d);
  return out;
}
function gridCoordinates(n) {
  const out = new Array(n * n);
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) out[r * n + c] = [c, r];
  return out;
}
function distance(a, b) { return Math.hypot(a[0] - b[0], a[1] - b[1]); }
function areaPolygon(p) {
  let a = 0;
  for (let i = 0; i < p.length; i++) { const q = p[(i + 1) % p.length]; a += p[i][0] * q[1] - q[0] * p[i][1]; }
  return 0.5 * a;
}

/** Homography from four corresponding points using the same 8-parameter gauge. */
export function getHomography4(source, destination) {
  if (source.length !== 4 || destination.length !== 4) throw new Error("A quadrilateral needs four source and destination points.");
  const a = [], b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = source[i], [u, v] = destination[i];
    a.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
    a.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
  }
  return [...solveLinear(a, b), 1];
}

/** Heatmap maxima and greedy centroid-NMS, byte-for-byte policy-equivalent. */
export function extractHeatmapPeaks(probability, width = 256, height = 256, threshold = 0.035, maxPeaks = 722, nmsRadius = 2) {
  if (!(probability instanceof Float32Array || probability instanceof Float64Array) || probability.length !== width * height) throw new Error("Heatmap tensor shape is invalid.");
  let pmax = 0;
  for (let i = 0; i < probability.length; i++) pmax = Math.max(pmax, probability[i]);
  const floor = Math.max(0.015, Math.min(Number(threshold), pmax * 0.06));
  const xs = [], ys = [], values = [];
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const v = probability[y * width + x]; if (v < floor) continue;
    let isMax = true;
    for (let dy = -1; dy <= 1 && isMax; dy++) for (let dx = -1; dx <= 1; dx++) {
      if (!dx && !dy) continue;
      const xx = x + dx, yy = y + dy;
      if (xx >= 0 && xx < width && yy >= 0 && yy < height && probability[yy * width + xx] > v + 1e-7) { isMax = false; break; }
    }
    if (isMax) { xs.push(x); ys.push(y); values.push(v); }
  }
  const order = values.map((v, i) => i).sort((a, b) => values[b] - values[a]);
  const cell = Math.max(nmsRadius, 1), buckets = new Map(), outXY = [], outConf = [], r2 = nmsRadius * nmsRadius;
  for (const oi of order) {
    const x = xs[oi], y = ys[oi], bx = Math.floor(x / cell), by = Math.floor(y / cell);
    let suppressed = false;
    for (let yy = by - 1; yy <= by + 1 && !suppressed; yy++) for (let xx = bx - 1; xx <= bx + 1 && !suppressed; xx++) {
      for (const q of (buckets.get(`${xx},${yy}`) || [])) if (sq(q[0] - x) + sq(q[1] - y) < r2) { suppressed = true; break; }
    }
    if (suppressed) continue;
    const conf = probability[y * width + x], x0 = Math.max(0, x - 1), x1 = Math.min(width, x + 2), y0 = Math.max(0, y - 1), y1 = Math.min(height, y + 2);
    let sw = 0, sx = 0, sy = 0;
    const wf = Math.max(floor * 0.5, conf * 0.55);
    for (let yy = y0; yy < y1; yy++) for (let xx = x0; xx < x1; xx++) {
      const w = Math.max(0, probability[yy * width + xx] - wf); sw += w; sx += xx * w; sy += yy * w;
    }
    const xf = sw > 1e-9 ? sx / sw : x, yf = sw > 1e-9 ? sy / sw : y;
    outXY.push([xf, yf]); outConf.push(conf);
    const cbx = Math.floor(xf / cell), cby = Math.floor(yf / cell), key = `${cbx},${cby}`;
    if (!buckets.has(key)) buckets.set(key, []); buckets.get(key).push([xf, yf]);
    if (outXY.length >= maxPeaks) break;
  }
  return {xy: outXY.map(p => [p[0] * 2, p[1] * 2]), confidence: outConf,
    meta: {heatmap_max_probability: pmax, raw_local_maxima: xs.length, nms_peaks: outXY.length, peak_threshold: floor, nms_radius_heatmap_px: nmsRadius}};
}

class SpatialIndex {
  constructor(points, cell = 16) {
    this.points = points; this.cell = cell; this.buckets = new Map();
    for (let i = 0; i < points.length; i++) {
      const x = Math.floor(points[i][0] / cell), y = Math.floor(points[i][1] / cell), k = `${x},${y}`;
      if (!this.buckets.has(k)) this.buckets.set(k, []); this.buckets.get(k).push(i);
    }
  }
  nearby(point, radius) {
    const x = Math.floor(point[0] / this.cell), y = Math.floor(point[1] / this.cell), span = Math.ceil(radius / this.cell), out = [], r2 = radius * radius;
    for (let yy = y - span; yy <= y + span; yy++) for (let xx = x - span; xx <= x + span; xx++) {
      for (const i of (this.buckets.get(`${xx},${yy}`) || [])) if (sq(this.points[i][0] - point[0]) + sq(this.points[i][1] - point[1]) <= r2) out.push(i);
    }
    return out;
  }
}

function projectedMinGridStep(projected, n) {
  const g = Array.from({length:n}, (_, r) => projected.slice(r * n, (r + 1) * n));
  const steps = [];
  for (let r = 0; r < n; r++) for (let c = 0; c < n - 1; c++) steps.push(distance(g[r][c], g[r][c + 1]));
  for (let r = 0; r < n - 1; r++) for (let c = 0; c < n; c++) steps.push(distance(g[r][c], g[r + 1][c]));
  const good = steps.filter(v => Number.isFinite(v) && v > 0);
  return good.length ? percentile(good, 10) : 0;
}
function localGridSpacing(projected, n) {
  const total = new Float64Array(n * n), count = new Float64Array(n * n);
  for (let r = 0; r < n; r++) for (let c = 0; c < n - 1; c++) {
    const d = distance(projected[r * n + c], projected[r * n + c + 1]);
    total[r * n + c] += d; total[r * n + c + 1] += d; count[r * n + c]++; count[r * n + c + 1]++;
  }
  for (let r = 0; r < n - 1; r++) for (let c = 0; c < n; c++) {
    const d = distance(projected[r * n + c], projected[(r + 1) * n + c]);
    total[r * n + c] += d; total[(r + 1) * n + c] += d; count[r * n + c]++; count[(r + 1) * n + c]++;
  }
  const valid = [];
  for (let i = 0; i < total.length; i++) if (count[i] > 0 && total[i] > 0 && Number.isFinite(total[i])) valid.push(total[i] / count[i]);
  const fallback = valid.length ? median(valid) : Math.max(projectedMinGridStep(projected, n), 1);
  return Array.from(total, (v, i) => count[i] > 0 && Number.isFinite(v / count[i]) && v / count[i] >= 1 ? v / count[i] : Math.max(fallback, 1));
}
function signedPolygonDistance(p, poly) {
  if (!poly) return Infinity;
  let inside = true, best = Infinity;
  const orientation = areaPolygon(poly) >= 0 ? 1 : -1;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length], dx = b[0] - a[0], dy = b[1] - a[1], len = Math.max(Math.hypot(dx, dy), 1e-9);
    const sd = orientation * (dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / len;
    if (sd < 0) inside = false;
    const t = clamp(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / Math.max(dx * dx + dy * dy, 1e-12), 0, 1);
    best = Math.min(best, distance(p, [a[0] + t * dx, a[1] + t * dy]));
  }
  return inside ? best : -best;
}
function roiLatticeDiagnostics(predicted, n, polygon) {
  if (!polygon) return {available:false, penalty:0, hard_violation:false, hard_violation_enforced:false};
  const spacing = localGridSpacing(predicted, n), signed = predicted.map(p => signedPolygonDistance(p, polygon));
  const outside = signed.map((d, i) => Math.max(0, -d / Math.max(spacing[i], 1)));
  const cornerIds = [0, n - 1, n * (n - 1), n * n - 1], cornerOutside = cornerIds.map(i => outside[i]);
  const maxCorner = Math.max(...cornerOutside), maxOutside = Math.max(...outside), farFraction = outside.filter(v => v > 1.15).length / outside.length;
  const meanOutside = outside.reduce((a, b) => a + clamp(b, 0, 1), 0) / outside.length;
  const outsideFraction = signed.filter(v => v < 0).length / signed.length;
  return {available:true, penalty:0.34 * meanOutside + 0.12 * outsideFraction + 0.08 * Math.min(maxCorner, 1),
    hard_violation:maxCorner > 1.15 || farFraction > 0.20, hard_violation_enforced:false,
    max_corner_leakage_cells:maxCorner, max_grid_point_leakage_cells:maxOutside,
    outside_grid_point_fraction:outsideFraction, points_beyond_1_15_cells_fraction:farFraction,
    mean_outside_distance_cells_capped_at_1:meanOutside, max_allowed_corner_leakage_cells:1.15};
}
function buildGray(canvas) {
  const data = canvas.getContext("2d", {willReadFrequently:true}).getImageData(0, 0, canvas.width, canvas.height).data;
  const gray = new Float32Array(canvas.width * canvas.height);
  for (let i = 0; i < gray.length; i++) gray[i] = 0.299 * data[4 * i] + 0.587 * data[4 * i + 1] + 0.114 * data[4 * i + 2];
  return gray;
}
function sampleGray(gray, x, y, width = 512, height = 512) {
  x = clamp(x, 0, width - 1); y = clamp(y, 0, height - 1);
  const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(width - 1, x0 + 1), y1 = Math.min(height - 1, y0 + 1), fx = x - x0, fy = y - y0;
  const a = gray[y0 * width + x0] * (1 - fx) + gray[y0 * width + x1] * fx;
  const b = gray[y1 * width + x0] * (1 - fx) + gray[y1 * width + x1] * fx;
  return a * (1 - fy) + b * fy;
}
function gridLineEvidence(params, n, gray) {
  if (!gray) return {available:false, score:null};
  const grid = gridCoordinates(n), predicted = distortedProject(params, grid), spacing = localGridSpacing(predicted, n);
  const s = Array.from({length:n}, (_, r) => spacing.slice(r * n, (r + 1) * n));
  const t = [0.25, 0.5, 0.75];
  function interval(horizontal) {
    const rows = horizontal ? n : n - 1, cols = horizontal ? n - 1 : n;
    const supports = Array.from({length:rows}, () => new Float32Array(cols));
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const dc = horizontal ? 1 : 0, dr = horizontal ? 0 : 1;
      const pitch = horizontal ? 0.5 * (s[r][c] + s[r][c + 1]) : 0.5 * (s[r][c] + s[r + 1][c]);
      let total = 0;
      for (const f of t) {
        const rc = [c + dc * f, r + dr * f], plus = distortedProject(params, [[rc[0] + dc * 0.04, rc[1] + dr * 0.04]])[0], minus = distortedProject(params, [[rc[0] - dc * 0.04, rc[1] - dr * 0.04]])[0];
        const center = distortedProject(params, [rc])[0], tx = plus[0] - minus[0], ty = plus[1] - minus[1], tn = Math.max(Math.hypot(tx, ty), 1e-6);
        const nx = -ty / tn, ny = tx / tn, off = clamp(0.10 * pitch, 0.9, 2.5);
        const mid = sampleGray(gray, center[0], center[1]), p = sampleGray(gray, center[0] + nx * off, center[1] + ny * off), m = sampleGray(gray, center[0] - nx * off, center[1] - ny * off);
        const contrast = 0.5 * (p + m) - mid;
        total += clamp((contrast - 1.5) / 24, 0, 1);
      }
      supports[r][c] = total / t.length;
    }
    return supports;
  }
  const hs = interval(true), vs = interval(false), per = [];
  for (let c = 0; c < n - 1; c++) { let s0 = 0; for (let r = 0; r < n; r++) s0 += hs[r][c]; per.push(s0 / n); }
  for (let r = 0; r < n - 1; r++) { let s0 = 0; for (let c = 0; c < n; c++) s0 += vs[r][c]; per.push(s0 / n); }
  const mean = per.reduce((a, b) => a + b, 0) / per.length, weak = Math.min(...per), q = percentile(per, 25);
  return {available:true, score:clamp(0.55 * mean + 0.30 * weak + 0.15 * q, 0, 1),
    mean_interval_support:mean, weakest_interval_support:weak, lower_quartile_interval_support:q,
    horizontal_interval_support:Array.from({length:n-1}, (_, c) => hs.reduce((s0, row) => s0 + row[c], 0) / n),
    vertical_interval_support:Array.from({length:n-1}, (_, r) => vs[r].reduce((a, b) => a + b, 0) / n)};
}

function scoreLattice(params, n, index, peakConf, opts = {}) {
  const coords = opts.gridCoords || gridCoordinates(n), predicted = distortedProject(params, coords);
  if (!predicted.every(p => p.every(Number.isFinite))) return {score:-1e9, info:{support_fraction:0, matched_points:0}};
  const inside = predicted.filter(p => p[0] >= 0 && p[0] <= 512 && p[1] >= 0 && p[1] <= 512).length / predicted.length;
  if (inside < 0.94) return {score:-1e9, info:{support_fraction:inside, matched_points:0}};
  const minStep = projectedMinGridStep(predicted, n);
  if (!(minStep >= 2.5 && minStep <= 160)) return {score:-1e9, info:{support_fraction:0, matched_points:0, minimum_projected_step_px:minStep}};
  const coordinateScale = Math.max(1, Number(opts.coordinateScale || 1));
  const radius = clamp(minStep * 0.40, Math.max(0.75, 1.5 / coordinateScale), 12);
  const spacing = localGridSpacing(predicted, n), roiDiag = roiLatticeDiagnostics(predicted, n, opts.roiPolygon);
  const peakLeak = opts.roiPolygon ? index.points.map(p => Math.max(0, -signedPolygonDistance(p, opts.roiPolygon))) : null;
  const gridLeak = opts.roiPolygon ? predicted.map(p => Math.max(0, -signedPolygonDistance(p, opts.roiPolygon))) : null;
  const edges = [];
  for (let gi = 0; gi < predicted.length; gi++) {
    const predLeak = gridLeak ? gridLeak[gi] / Math.max(spacing[gi], 1) : 0;
    if (predLeak > 1.15) continue;
    for (const pj of index.nearby(predicted[gi], radius)) {
      const pl = peakLeak ? peakLeak[pj] / Math.max(spacing[gi], 1) : 0;
      if (pl > 1.15) continue;
      const d = distance(predicted[gi], index.points[pj]);
      const cost = d / Math.max(radius, 1e-8) + 0.08 * (1 - peakConf[pj]) + 0.18 * pl + 0.12 * predLeak;
      edges.push({cost, gi, pj, d, pl, predLeak});
    }
  }
  edges.sort((a, b) => a.cost - b.cost);
  const usedGrid = new Set(), usedPeaks = new Set(), matches = [], matchLeak = new Map();
  for (const e of edges) {
    if (usedGrid.has(e.gi) || usedPeaks.has(e.pj)) continue;
    usedGrid.add(e.gi); usedPeaks.add(e.pj); matches.push(e); matchLeak.set(e.gi, [e.pl, e.predLeak]);
  }
  const expected = predicted.length, coverage = matches.length / expected;
  let affinity = 0, distPenalty = 3 * (expected - matches.length), matchedDistances = 0;
  const zones = new Set(), cornerZones = new Set(), peakLeakUnits = [], gridLeakUnits = [];
  for (const m of matches) {
    const conf = peakConf[m.pj], outsideWeight = Math.max(0.20, 1 - 0.42 * Math.max(m.pl, m.predLeak));
    affinity += conf * outsideWeight * Math.exp(-0.5 * sq(m.d / Math.max(radius * 0.72, 1e-5)));
    distPenalty += Math.min(m.d / Math.max(radius, 1e-8), 3) + 0.20 * Math.max(m.pl, m.predLeak);
    matchedDistances += m.d; peakLeakUnits.push(m.pl); gridLeakUnits.push(m.predLeak);
    const r = Math.floor(m.gi / n), c = m.gi % n, zone = `${Math.min(2, Math.floor(r * 3 / n))},${Math.min(2, Math.floor(c * 3 / n))}`;
    zones.add(zone); if (["0,0", "0,2", "2,0", "2,2"].includes(zone)) cornerZones.add(zone);
  }
  const meanAffinity = affinity / expected, meanDist = distPenalty / expected, zoneFraction = zones.size / 9, cornerFraction = cornerZones.size / 4;
  let score = 2 * coverage + meanAffinity - 0.08 * meanDist + 0.20 * zoneFraction + 0.08 * cornerFraction;
  if (roiDiag.available) score -= roiDiag.penalty;
  const lineDiag = opts.scoreLines ? gridLineEvidence(params, n, opts.gray) : {available:false, score:null};
  if (lineDiag.score != null) score += 0.45 * lineDiag.score;
  const effectiveStep = minStep * coordinateScale, lowSpacingPenalty = 0.25 * Math.max(0, 4.5 - effectiveStep);
  score -= Math.min(0.5, lowSpacingPenalty);
  const distortionRanges = [[-0.48,0.25],[-0.12,0.22],[-0.04,0.04],[-0.04,0.04]], distortionNames = ["k1","k2","p1","p2"], boundHits = [];
  for (let i=0;i<4;i++) if (Math.min(Math.abs(params[8+i]-distortionRanges[i][0]),Math.abs(params[8+i]-distortionRanges[i][1])) <= 0.015*(distortionRanges[i][1]-distortionRanges[i][0])) boundHits.push(distortionNames[i]);
  score -= 0.10 * boundHits.length;
  return {score, matches:matches.map(m=>({gridIndex:m.gi, peakIndex:m.pj, distance:m.d})), info:{
    support_fraction:coverage, mean_affinity:meanAffinity,
    mean_matched_distance_px:matches.length?matchedDistances/matches.length:null,
    median_matched_distance_px:percentile(matches.map(m=>m.d),50), matched_points:matches.length,
    match_radius_px:radius, minimum_projected_step_px:minStep, effective_model_step_px:effectiveStep,
    effective_heatmap_step_px:effectiveStep/2, coordinate_scale:coordinateScale,
    spatial_zone_count:zones.size, spatial_zone_fraction:zoneFraction,
    occupied_corner_zone_count:cornerZones.size, distortion_bound_hits:boundHits,
    low_spacing_penalty:Math.min(0.5,lowSpacingPenalty), roi_containment:roiDiag,
    mean_matched_peak_leakage_cells:peakLeakUnits.length?peakLeakUnits.reduce((a,b)=>a+b,0)/peakLeakUnits.length:0,
    mean_matched_grid_leakage_cells:gridLeakUnits.length?gridLeakUnits.reduce((a,b)=>a+b,0)/gridLeakUnits.length:0,
    grid_line_evidence:lineDiag,
  }};
}

function greedyMatches(predicted, peakXY, peakConf, n, options = {}) {
  const minStep = projectedMinGridStep(predicted, n), coordinateScale = Math.max(1, Number(options.coordinateScale || 1));
  const radius = clamp(minStep * (options.radiusFactor ?? 0.45), Math.max(options.radiusMin ?? 3, 0.75 / coordinateScale), options.radiusMax ?? 13);
  const index = options.index || new SpatialIndex(peakXY, 16), spacing = localGridSpacing(predicted, n);
  const gridSigned = options.roiPolygon ? predicted.map(p => signedPolygonDistance(p, options.roiPolygon)) : null;
  const peakSigned = options.roiPolygon ? peakXY.map(p => signedPolygonDistance(p, options.roiPolygon)) : null;
  const edges = [];
  for (let gi = 0; gi < predicted.length; gi++) {
    const pitch = Math.max(spacing[gi], 1), predLeak = gridSigned ? Math.max(0, -gridSigned[gi]) / pitch : 0;
    if (predLeak > 1.15) continue;
    for (const pj of index.nearby(predicted[gi], radius)) {
      const peakLeakUnits = peakSigned ? Math.max(0, -peakSigned[pj]) / pitch : 0;
      if (peakLeakUnits > 1.15) continue;
      const leakage = Math.max(0, -(peakSigned?.[pj] ?? 0), -(gridSigned?.[gi] ?? 0)) / pitch;
      const d = distance(predicted[gi], peakXY[pj]);
      edges.push({cost:d/Math.max(radius,1e-6)+0.08*(1-peakConf[pj])+0.18*leakage, gi, pj, d});
    }
  }
  edges.sort((a,b)=>a.cost-b.cost);
  const usedGrid=new Set(),usedPeak=new Set(),matches=[];
  for(const e of edges){if(usedGrid.has(e.gi)||usedPeak.has(e.pj))continue;usedGrid.add(e.gi);usedPeak.add(e.pj);
    const row=Math.floor(e.gi/n),col=e.gi%n;
    matches.push({row,col,x:peakXY[e.pj][0],y:peakXY[e.pj][1],
      confidence:Math.max(0.02,peakConf[e.pj]*Math.exp(-0.5*sq(e.d/Math.max(radius,1e-6)))),
      heatmap_confidence:peakConf[e.pj],assignment_distance_px:e.d});}
  return {matches,radius};
}

function connectedComponents(points, confidence, cutoff, radius) {
  const ids=[]; for(let i=0;i<confidence.length;i++)if(confidence[i]>=cutoff)ids.push(i);
  if(!ids.length)return [];
  const pts=ids.map(i=>points[i]), parent=pts.map((_,i)=>i), rank=new Uint8Array(pts.length);
  const find=x=>{while(parent[x]!==x){parent[x]=parent[parent[x]];x=parent[x];}return x;};
  const join=(a,b)=>{let ra=find(a),rb=find(b);if(ra===rb)return;if(rank[ra]<rank[rb])[ra,rb]=[rb,ra];parent[rb]=ra;if(rank[ra]===rank[rb])rank[ra]++;};
  const cell=Math.max(radius,1), buckets=new Map();
  for(let i=0;i<pts.length;i++){
    const bx=Math.floor(pts[i][0]/cell),by=Math.floor(pts[i][1]/cell);
    for(let yy=by-1;yy<=by+1;yy++)for(let xx=bx-1;xx<=bx+1;xx++)for(const j of buckets.get(`${xx},${yy}`)||[])
      if(sq(pts[i][0]-pts[j][0])+sq(pts[i][1]-pts[j][1])<=radius*radius)join(i,j);
    const k=`${bx},${by}`;if(!buckets.has(k))buckets.set(k,[]);buckets.get(k).push(i);
  }
  const groups=new Map();for(let i=0;i<pts.length;i++){const r=find(i);if(!groups.has(r))groups.set(r,[]);groups.get(r).push(ids[i]);}
  return Array.from(groups.values());
}
function convexHull(points) {
  const pts=Array.from(points, p=>[p[0],p[1]]).sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
  const unique=pts.filter((p,i)=>!i||p[0]!==pts[i-1][0]||p[1]!==pts[i-1][1]);
  if(unique.length<=2)return unique;
  const lower=[],upper=[];
  for(const p of unique){while(lower.length>=2&&cross2([lower.at(-1)[0]-lower.at(-2)[0],lower.at(-1)[1]-lower.at(-2)[1]],[p[0]-lower.at(-1)[0],p[1]-lower.at(-1)[1]])<=0)lower.pop();lower.push(p);}
  for(let i=unique.length-1;i>=0;i--){const p=unique[i];while(upper.length>=2&&cross2([upper.at(-1)[0]-upper.at(-2)[0],upper.at(-1)[1]-upper.at(-2)[1]],[p[0]-upper.at(-1)[0],p[1]-upper.at(-1)[1]])<=0)upper.pop();upper.push(p);}
  lower.pop();upper.pop();return lower.concat(upper);
}
function simplifyHull(hull,maxVertices=20){
  if(hull.length<=maxVertices)return hull;
  const edges=hull.map((p,i)=>distance(p,hull[(i+1)%hull.length]));const perimeter=edges.reduce((a,b)=>a+b,0),out=[];
  for(let k=0;k<maxVertices;k++){
    const target=perimeter*k/maxVertices;let sum=0,idx=0;while(idx<edges.length-1&&sum+edges[idx]<target){sum+=edges[idx++];}
    const f=(target-sum)/Math.max(edges[idx],1e-9),a=hull[idx],b=hull[(idx+1)%hull.length];out.push([a[0]*(1-f)+b[0]*f,a[1]*(1-f)+b[1]*f]);
  }
  return out;
}
function quadSignature(q){return q.map(p=>`${Math.round(p[0])},${Math.round(p[1])}`).sort().join("|");}
function gridCornerHypotheses(peakXY, peakConf, n) {
  if(peakXY.length<4)return {hypotheses:[],diagnostics:{}};
  const maxConf=Math.max(...peakConf), robust=peakXY.filter((p,i)=>peakConf[i]>=Math.max(0.12,maxConf*0.18));
  const nearest=[];
  for(let i=0;i<robust.length;i++){let best=Infinity;for(let j=0;j<robust.length;j++)if(i!==j){const d=distance(robust[i],robust[j]);if(d>1)best=Math.min(best,d);}if(Number.isFinite(best))nearest.push(best);}
  const medianStep=nearest.length?median(nearest):20, clusterRadius=clamp(medianStep*1.75,10,48), minCluster=Math.max(12,Math.ceil(n*n*0.08));
  const hulls=[],seen=new Set(),clusterTrials=[],globalTrials=[];
  for(const [frac,floor] of [[.35,.12],[.25,.08],[.17,.055],[.10,.035]]){
    const cutoff=Math.max(floor,maxConf*frac),components=connectedComponents(peakXY,peakConf,cutoff,clusterRadius);
    clusterTrials.push({cutoff,component_sizes:components.map(c=>c.length).sort((a,b)=>b-a).slice(0,8)});
    for(const ids of components){if(ids.length<minCluster)continue;let hull=simplifyHull(convexHull(ids.map(i=>peakXY[i])),20);if(hull.length<4)continue;
      const sig=quadSignature(hull);if(!seen.has(sig)){seen.add(sig);hulls.push(hull);}}
  }
  for(const [frac,floor] of [[.35,.12],[.25,.08],[.17,.055],[.10,.035]]){
    const cutoff=Math.max(floor,maxConf*frac),subset=peakXY.filter((p,i)=>peakConf[i]>=cutoff);let hull=[];
    if(subset.length>=minCluster)hull=simplifyHull(convexHull(subset),20);
    globalTrials.push({cutoff,global_peak_count:subset.length,global_hull_vertices:hull.length});
    if(hull.length>=4){const sig=quadSignature(hull);if(!seen.has(sig)){seen.add(sig);hulls.push(hull);}}
  }
  const canonical=[[0,0],[n-1,0],[n-1,n-1],[0,n-1]],grid=gridCoordinates(n),hypotheses=[],seenQuads=new Set();
  let truncated=false;
  outer: for(const hull of hulls){
    const len=hull.length;
    for(let a=0;a<len-3;a++)for(let b=a+1;b<len-2;b++)for(let c=b+1;c<len-1;c++)for(let d=c+1;d<len;d++){
      const q=[hull[a],hull[b],hull[c],hull[d]],center=[q.reduce((s,p)=>s+p[0],0)/4,q.reduce((s,p)=>s+p[1],0)/4];
      q.sort((u,v)=>Math.atan2(u[1]-center[1],u[0]-center[0])-Math.atan2(v[1]-center[1],v[0]-center[0]));
      const area=Math.abs(areaPolygon(q));if(area<0.008*512*512||area>0.88*512*512)continue;
      const sig=quadSignature(q);if(seenQuads.has(sig))continue;seenQuads.add(sig);
      try{
        const h=getHomography4(canonical,q),hp=matrixToHparams(h),projected=grid.map(rc=>projectH(h,rc[0],rc[1]));
        if(projected.some(p=>!p.every(Number.isFinite)))continue;
        const inside=projected.filter(p=>p[0]>=0&&p[0]<=512&&p[1]>=0&&p[1]<=512).length/projected.length;if(inside<0.94)continue;
        const step=projectedMinGridStep(projected,n);if(step<2.5||step>160)continue;
        hypotheses.push({params:hp,quad:q});
        // Avoid pathological browser time on images with hundreds of unrelated hull vertices.
        if(hypotheses.length>=3500){truncated=true;break outer;}
      }catch{}
    }
  }
  return {hypotheses,diagnostics:{cluster_radius_canvas_px:clusterRadius,hull_candidate_sets:hulls.length,peak_cluster_trials:clusterTrials,global_hull_trials:globalTrials,min_cluster_peaks:minCluster,quad_generation_capped:truncated}};
}

function robustResidualCutoff(errors, points) {
  const clean=errors.filter(Number.isFinite);if(!clean.length)return 4;
  const med=median(clean),mad=median(clean.map(v=>Math.abs(v-med))),robust=med+3.5*1.4826*mad;
  const cells=new Map();for(const p of points)cells.set(`${p.row},${p.col}`,[p.x,p.y]);const steps=[];
  for(const p of points){for(const k of [[p.row,p.col+1],[p.row+1,p.col]]){const v=cells.get(`${k[0]},${k[1]}`);if(v){const d=distance([p.x,p.y],v);if(d>1&&Number.isFinite(d))steps.push(d);}}}
  const pitch=steps.length?median(steps):20,lower=Math.max(0.75,Math.min(3.5,0.40*pitch)),upper=Math.max(lower,Math.min(8,0.22*pitch));
  return clamp(robust,lower,upper);
}
function viableInliers(mask, points){
  const selected=points.filter((_,i)=>mask[i]);
  return selected.length>=Math.max(10,Math.ceil(0.55*mask.length))&&new Set(selected.map(p=>p.row)).size>=4&&new Set(selected.map(p=>p.col)).size>=4;
}
function ransacHomography(points) {
  const xy=points.map(p=>[p.col,p.row]), dst=points.map(p=>[p.x,p.y]);
  let best=null;let seed=0x19_34_03;
  const rand=()=>{seed=(1664525*seed+1013904223)>>>0;return seed/4294967296;};
  const iterations=Math.min(120,Math.max(60,points.length*2));
  for(let it=0;it<iterations;it++){
    const ids=[];while(ids.length<4){const k=Math.floor(rand()*points.length);if(!ids.includes(k))ids.push(k);}
    try{
      const h=getHomography4(ids.map(i=>xy[i]),ids.map(i=>dst[i]));
      const errors=xy.map((p,i)=>distance(projectH(h,p[0],p[1]),dst[i]));
      const inliers=errors.filter(e=>e<=5).length,med=median(errors.filter(e=>e<=5));
      if(!best||inliers>best.count||(inliers===best.count&&med<best.med))best={h,count:inliers,med};
    }catch{}
  }
  if(!best||best.count<4)throw new Error("Could not initialise a projective grid mapping with RANSAC.");
  return best.h;
}
function fitResidual(params, points, activeMask) {
  const active=points.filter((_,i)=>activeMask[i]),maxConf=Math.max(...points.map(p=>Math.max(0.05,p.confidence??1))),out=[];
  for(const p of active){
    const pred=distortedProject(params,[[p.col,p.row]])[0],w=Math.sqrt(Math.max(0.05,p.confidence??1)/maxConf);
    out.push((pred[0]-p.x)*w,(pred[1]-p.y)*w);
  }
  out.push(params[8]*0.8,params[9]*0.25,params[10]*1.5,params[11]*1.5);
  for(let i=0;i<10;i++){
    const r2=1.5625*i/9,radial=1+params[8]*r2+params[9]*r2*r2,deriv=1+3*params[8]*r2+5*params[9]*r2*r2;
    out.push(Math.max(0,0.35-radial)*30,Math.max(0,0.06-deriv)*40);
  }
  return out;
}
function softL1Cost(residual, f=2){let total=0;for(const r of residual)total+=2*f*f*(Math.sqrt(1+(r/f)**2)-1);return total;}
function optimiseParams(points, activeMask, initial, iterationLimit = 45) {
  const lo=[-Infinity,-Infinity,-Infinity,-Infinity,-Infinity,-Infinity,-Infinity,-Infinity,-0.48,-0.12,-0.04,-0.04];
  const hi=[Infinity,Infinity,Infinity,Infinity,Infinity,Infinity,Infinity,Infinity,0.25,0.22,0.04,0.04];
  let p=initial.slice(),lambda=1e-3,r=fitResidual(p,points,activeMask),cost=softL1Cost(r),success=false;
  for(let iter=0;iter<iterationLimit;iter++){
    const m=r.length,J=Array.from({length:m},()=>new Float64Array(12));
    for(let k=0;k<12;k++){
      const step=1e-5*Math.max(1,Math.abs(p[k])),q=p.slice();q[k]+=step;
      const rq=fitResidual(q,points,activeMask);for(let i=0;i<m;i++)J[i][k]=(rq[i]-r[i])/step;
    }
    const A=Array.from({length:12},()=>new Array(12).fill(0)),g=new Array(12).fill(0);
    for(let i=0;i<m;i++){
      const z=(r[i]/2)**2,w=1/Math.sqrt(1+z);
      for(let a=0;a<12;a++){g[a]+=w*J[i][a]*r[i];for(let b=0;b<=a;b++)A[a][b]+=w*J[i][a]*J[i][b];}
    }
    for(let a=0;a<12;a++)for(let b=0;b<a;b++)A[b][a]=A[a][b];
    for(let k=0;k<12;k++)A[k][k]+=lambda*Math.max(A[k][k],1e-8);
    let delta;try{delta=solveLinear(A,g.map(v=>-v));}catch{lambda*=10;if(lambda>1e8)break;continue;}
    const candidate=p.map((v,i)=>clamp(v+delta[i],lo[i],hi[i])),r2=fitResidual(candidate,points,activeMask),cost2=softL1Cost(r2);
    if(Number.isFinite(cost2)&&cost2<cost){const improvement=cost-cost2;p=candidate;r=r2;cost=cost2;lambda=Math.max(1e-8,lambda*0.35);
      const normDelta=Math.sqrt(delta.reduce((s,v)=>s+v*v,0));if(normDelta<1e-6||improvement<1e-7){success=true;break;}}
    else{lambda=Math.min(1e9,lambda*5);if(lambda>=1e8)break;}
  }
  return {params:p,success,cost};
}
/** Canonical controls for manual grid calibration. Four corners establish the
 * board frame. Sixteen additional observations (four on each edge) give the
 * camera fit spatial leverage to distinguish perspective from radial and
 * tangential Brown–Conrady distortion. The controls lie on actual integer
 * intersections so the user can align them to visible grid marks.
 */
export function manualGridAnchorCoordinates(n) {
  n = Number(n);
  if (!GRID_SIZE_OPTIONS.includes(n)) throw new Error(`Unsupported board size ${n}.`);
  const last = n - 1;
  const slots = [...new Set([1, 2, 3, 4].map(i => Math.round(last * i / 5)))];
  const anchors = [
    { id: "corner-tl", kind: "corner", label: "Top-left outer grid intersection", shortLabel: "TL", col: 0, row: 0 },
    { id: "corner-tr", kind: "corner", label: "Top-right outer grid intersection", shortLabel: "TR", col: last, row: 0 },
    { id: "corner-br", kind: "corner", label: "Bottom-right outer grid intersection", shortLabel: "BR", col: last, row: last },
    { id: "corner-bl", kind: "corner", label: "Bottom-left outer grid intersection", shortLabel: "BL", col: 0, row: last },
  ];
  for (let i = 0; i < slots.length; i++) anchors.push({ id: `edge-top-${i+1}`, kind: "distortion", label: `Top edge control T${i+1}`, shortLabel: `T${i+1}`, col: slots[i], row: 0 });
  for (let i = 0; i < slots.length; i++) anchors.push({ id: `edge-right-${i+1}`, kind: "distortion", label: `Right edge control R${i+1}`, shortLabel: `R${i+1}`, col: last, row: slots[i] });
  for (let i = 0; i < slots.length; i++) anchors.push({ id: `edge-bottom-${i+1}`, kind: "distortion", label: `Bottom edge control B${i+1}`, shortLabel: `B${i+1}`, col: slots[3-i], row: last });
  for (let i = 0; i < slots.length; i++) anchors.push({ id: `edge-left-${i+1}`, kind: "distortion", label: `Left edge control L${i+1}`, shortLabel: `L${i+1}`, col: 0, row: slots[3-i] });
  return anchors;
}

/** Project one canonical (column,row) point through a fitted/manual model. */
export function projectManualGridPoint(params, col, row) {
  if (!Array.isArray(params) || params.length !== 12 || !params.every(Number.isFinite)) {
    throw new Error("Manual grid calibration parameters are invalid.");
  }
  return distortedProject(params, [[Number(col), Number(row)]])[0];
}

/** Seed the twenty draggable manual anchors from an ordered TL,TR,BR,BL quad. */
export function seedManualGridAnchors(n, corners) {
  if (!GRID_SIZE_OPTIONS.includes(Number(n))) throw new Error(`Unsupported board size ${n}.`);
  if (!Array.isArray(corners) || corners.length !== 4 || corners.some(p => !Array.isArray(p) || p.length !== 2 || !p.every(Number.isFinite))) {
    throw new Error("Manual grid needs four finite outermost grid-corner positions.");
  }
  const last = Number(n) - 1;
  const canonical = [[0, 0], [last, 0], [last, last], [0, last]];
  const h = getHomography4(canonical, corners);
  const params = matrixToHparams(h);
  return manualGridAnchorCoordinates(n).map(anchor => ({
    ...anchor,
    x: projectManualGridPoint(params, anchor.col, anchor.row)[0],
    y: projectManualGridPoint(params, anchor.col, anchor.row)[1],
    confidence: 1,
  }));
}

/**
 * Fit a distortion-aware model from twenty user-placed anchors. The robust
 * soft-L1 objective limits the effect of an imprecisely dragged handle while
 * preserving all observations. The same projective + Brown–Conrady camera
 * model used by automatic fitting is optimized against four corners and four
 * controls along each edge.
 */
export function fitManualGridCalibration(anchors, n) {
  const layout = manualGridAnchorCoordinates(n);
  if (!Array.isArray(anchors) || anchors.length !== layout.length) {
    throw new Error(`Manual calibration requires ${layout.length} anchors (four corners and four edge controls).`);
  }
  const points = layout.map((spec, i) => {
    const p = anchors[i];
    if (![p?.x, p?.y].every(Number.isFinite)) throw new Error(`${spec.label} is missing a valid image position.`);
    return { col: spec.col, row: spec.row, x: Number(p.x), y: Number(p.y), confidence: 1 };
  });
  const corners = points.filter(p => (p.row === 0 || p.row === Number(n) - 1) && (p.col === 0 || p.col === Number(n) - 1));
  const order = [[0, 0], [Number(n) - 1, 0], [Number(n) - 1, Number(n) - 1], [0, Number(n) - 1]];
  const cornerPoints = order.map(([col, row]) => points.find(p => p.col === col && p.row === row));
  const signedArea = cornerPoints.reduce((sum, p, i) => {
    const q = cornerPoints[(i + 1) % 4]; return sum + p.x * q.y - q.x * p.y;
  }, 0) / 2;
  if (Math.abs(signedArea) < 100) throw new Error("The manual grid quadrilateral is too small or degenerate.");
  const turns = cornerPoints.map((p, i) => {
    const q = cornerPoints[(i + 1) % 4], r = cornerPoints[(i + 2) % 4];
    return (q.x - p.x) * (r.y - q.y) - (q.y - p.y) * (r.x - q.x);
  });
  if (!(turns.every(v => v > 1e-4) || turns.every(v => v < -1e-4))) {
    throw new Error("The four manual grid corners must form a convex, non-crossing quadrilateral.");
  }
  const last = Number(n) - 1;
  const h0 = getHomography4([[0, 0], [last, 0], [last, last], [0, last]], cornerPoints.map(p => [p.x, p.y]));
  const initial = matrixToHparams(h0);
  const active = points.map(() => true);
  const fit = optimiseParams(points, active, initial, 32);
  const predicted = distortedProject(fit.params, points.map(p => [p.col, p.row]));
  const errors = predicted.map((p, i) => distance(p, [points[i].x, points[i].y]));
  const rmse = Math.sqrt(errors.reduce((sum, e) => sum + e * e, 0) / errors.length);
  const params = fit.params, homography = hparamsToMatrix(params);
  const distortion = { k1: params[8], k2: params[9], p1: params[10], p2: params[11] };
  return {
    homography, params, distortion,
    diagnostics: {
      mode: "manual-multipoint", anchors_used: points.length,
      reprojection_rmse_px: rmse, all_points_reprojection_rmse_px: rmse,
      point_reprojection_errors_px: errors, point_inlier_mask: points.map(() => true),
      inlier_fraction: 1, points_used: points.length, points_inlier: points.length,
      points_outlier: 0, optimizer_success: fit.success, objective_cost: fit.cost,
      distortion_parameters: distortion,
      warning: rmse > 5 ? "Manual controls are not mutually consistent; inspect the edge and corner handles." : null,
    },
  };
}

export function fitDistortionAwareGrid(points) {
  if(points.length<12)throw new Error(`Only ${points.length} grid intersections; at least 12 are required.`);
  if(new Set(points.map(p=>p.row)).size<4||new Set(points.map(p=>p.col)).size<4)throw new Error("Detected points do not span enough rows and columns.");
  if(points.some(p=>![p.x,p.y,p.row,p.col].every(Number.isFinite)))throw new Error("Detected grid points contain non-finite coordinates.");
  const h0=ransacHomography(points),initial=matrixToHparams(h0),allMask=points.map(()=>true);
  let result=optimiseParams(points,allMask,initial),pred=distortedProject(result.params,points.map(p=>[p.col,p.row]));
  let errors=pred.map((p,i)=>distance(p,[points[i].x,points[i].y])),cutoff=robustResidualCutoff(errors,points),inliers=errors.map(e=>Number.isFinite(e)&&e<=cutoff);
  if(!viableInliers(inliers,points))throw new Error(`Robust fit retained only ${inliers.filter(Boolean).length}/${points.length} inliers.`);
  if(inliers.some(v=>!v)){
    result=optimiseParams(points,inliers,result.params);pred=distortedProject(result.params,points.map(p=>[p.col,p.row]));
    errors=pred.map((p,i)=>distance(p,[points[i].x,points[i].y]));const nextCutoff=robustResidualCutoff(errors,points),nextMask=errors.map(e=>Number.isFinite(e)&&e<=nextCutoff);
    if(viableInliers(nextMask,points)){
      if(nextMask.some((v,i)=>v!==inliers[i])){result=optimiseParams(points,nextMask,result.params);pred=distortedProject(result.params,points.map(p=>[p.col,p.row]));errors=pred.map((p,i)=>distance(p,[points[i].x,points[i].y]));}
      cutoff=nextCutoff;inliers=errors.map(e=>Number.isFinite(e)&&e<=cutoff);
    }else inliers=errors.map(e=>Number.isFinite(e)&&e<=cutoff);
  }
  if(!viableInliers(inliers,points))throw new Error("Robust distortion fit lost inlier coverage after refinement.");
  const ie=errors.filter((_,i)=>inliers[i]),rmse=Math.sqrt(ie.reduce((s,v)=>s+v*v,0)/ie.length),allRMSE=Math.sqrt(errors.reduce((s,v)=>s+v*v,0)/errors.length),p=result.params;
  const h=hparamsToMatrix(p),distortion={k1:p[8],k2:p[9],p1:p[10],p2:p[11]};
  return {homography:h,params:p,distortion,diagnostics:{reprojection_rmse_px:rmse,inlier_reprojection_rmse_px:rmse,all_points_reprojection_rmse_px:allRMSE,
    points_used:points.length,points_inlier:inliers.filter(Boolean).length,points_outlier:inliers.filter(v=>!v).length,inlier_fraction:inliers.filter(Boolean).length/inliers.length,
    inlier_threshold_px:cutoff,median_reprojection_error_px:median(errors),inlier_median_reprojection_error_px:median(ie),p90_reprojection_error_px:percentile(errors,90),
    point_inlier_mask:inliers,point_reprojection_errors_px:errors,ransac_inlier_points:null,optimizer_success:result.success}};
}

function refineHypothesis(initialParams, initialScore, n, peakXY, peakConf, index, options = {}, maxRefinements=3) {
  let params=initialParams.slice(),lastFit=null,matches=[];
  for(let iteration=0;iteration<Math.max(1,maxRefinements);iteration++){
    const predicted=distortedProject(params,gridCoordinates(n));
    const res=greedyMatches(predicted,peakXY,peakConf,n,{radiusFactor:iteration===0?0.52:0.40,radiusMin:Math.max(0.75,1.5/Math.max(1,options.coordinateScale||1)),radiusMax:iteration===0?16:12,
      coordinateScale:options.coordinateScale,roiPolygon:options.roiPolygon,index});
    matches=res.matches;const minFit=Math.max(12,Math.ceil(n*n*0.16));
    if(matches.length<minFit||new Set(matches.map(p=>p.row)).size<4||new Set(matches.map(p=>p.col)).size<4)return null;
    try{lastFit=fitDistortionAwareGrid(matches);params=lastFit.params.slice();}catch{return null;}
  }
  const grid=gridCoordinates(n),predicted=distortedProject(params,grid),final=greedyMatches(predicted,peakXY,peakConf,n,{radiusFactor:0.40,radiusMin:Math.max(0.75,1.5/Math.max(1,options.coordinateScale||1)),radiusMax:12,coordinateScale:options.coordinateScale,roiPolygon:options.roiPolygon,index});
  matches=final.matches;const scoreInfo=scoreLattice(params,n,index,peakConf,{...options,gridCoords:grid,scoreLines:true});
  let score=scoreInfo.score;const rows=new Set(matches.map(p=>p.row)).size,cols=new Set(matches.map(p=>p.col)).size,fitRMSE=lastFit.diagnostics.reprojection_rmse_px;
  score-=0.035*Math.min(fitRMSE,30);score+=0.14*Math.min(rows,cols)/n;if(matches.length<Math.max(12,Math.ceil(n*n*0.16)))score-=0.8;
  const cornersRC=[[0,0],[n-1,0],[n-1,n-1],[0,n-1]],corners=distortedProject(params,cornersRC);
  const errors=matches.map(p=>distance(distortedProject(params,[[p.col,p.row]])[0],[p.x,p.y])),th=lastFit.diagnostics.inlier_threshold_px;
  const allXY=matches.map(p=>[p.x,p.y]),inlierXY=matches.filter((p,i)=>errors[i]<=th).map(p=>[p.x,p.y]);
  const distortion=lastFit.distortion;
  const info={score,initial_score:initialScore,matched_points:matches.length,row_span:rows,column_span:cols,fit_rmse_px:fitRMSE,
    fit_diagnostics:lastFit.diagnostics,...scoreInfo.info,distortion,fitted_grid_corners_canvas_xy:corners,
    parameters:params,matched_peak_xy:allXY,inlier_matched_peak_xy:inlierXY,
    fit_outlier_peak_xy:allXY.filter((_,i)=>errors[i]>th),matched_grid_rc:matches.map(p=>[p.row,p.col])};
  return {score,matches,params,info};
}

function shiftLatticeParams(params,dc,dr,sc=1,sr=1){
  const h=hparamsToMatrix(params),phase=[sc,0,sc*dc,0,sr,sr*dr,0,0,1],out=matrixToHparams(mat3Mul(h,phase));out.splice(8,4,...params.slice(8,12));return out;
}
function phaseSearchSpecs(n){
  const offsets=[-1,0,1],scales=[1,(n-1)/n,(n-1)/(n+1)],specs=new Map();
  for(let dr=-2;dr<=2;dr++)for(let dc=-2;dc<=2;dc++)if(dc||dr)specs.set(`${dc},${dr},1,1`,[dc,dr,1,1]);
  for(const dr of offsets)for(const dc of offsets)for(const sr of scales)for(const sc of scales){if(sr===1&&sc===1)continue;specs.set(`${dc},${dr},${sc},${sr}`,[dc,dr,sc,sr]);}
  return Array.from(specs.values()).sort((a,b)=>((a[2]!==1||a[3]!==1)?1:0)-((b[2]!==1||b[3]!==1)?1:0)||(Math.abs(a[0])+Math.abs(a[1]))-(Math.abs(b[0])+Math.abs(b[1]))||a[1]-b[1]||a[0]-b[0]||a[2]-b[2]||a[3]-b[3]);
}
const D4_ORDERS=[[0,1,2,3],[1,2,3,0],[2,3,0,1],[3,0,1,2],[0,3,2,1],[3,2,1,0],[2,1,0,3],[1,0,3,2]];
function d4CornerDistance(a,b){return Math.min(...D4_ORDERS.map(order=>a.reduce((s,p,i)=>s+distance(p,b[order[i]]),0)/4));}
function dedupeD4(candidates){
  const ordered=[...candidates].sort((a,b)=>b.score-a.score),unique=[],duplicates=[];
  for(const c of ordered){let found=null;const corners=c.info.fitted_grid_corners_canvas_xy,step=Math.max(1,c.info.minimum_projected_step_px||0);
    for(let i=0;i<unique.length;i++){const other=unique[i],d=d4CornerDistance(corners,other.info.fitted_grid_corners_canvas_xy),tol=Math.max(1.25,0.08*Math.min(step,Math.max(1,other.info.minimum_projected_step_px||0)));if(d<=tol){found={i,d,tol};break;}}
    if(!found)unique.push(c);else duplicates.push({duplicate_score:c.score,kept_score:unique[found.i].score,d4_corner_distance_px:found.d,tolerance_px:found.tol,duplicate_seed_source:c.info.seed_source,kept_seed_source:unique[found.i].info.seed_source});
  }
  return {unique,duplicates};
}

/** Full production-style 19.34.3 geometric grid decoder. */
export function decodeGlobalLattice({probability, heatmapWidth=256, heatmapHeight=256, boardSize, threshold=0.035, peakBudget, coordinateScale=1, roiPolygonCanvas=null, scoringCanvas=null, preExtracted=null}) {
  if(!GRID_SIZE_OPTIONS.includes(Number(boardSize)))throw new Error(`Unsupported board size ${boardSize}.`);
  const n=Number(boardSize),peaks=preExtracted||extractHeatmapPeaks(probability,heatmapWidth,heatmapHeight,threshold,peakBudget||Math.max(2*n*n,162));
  const peakXY=peaks.xy,peakConf=peaks.confidence,diag={...peaks.meta,board_size:n,decoder:"19.34.3-js-global-lattice-hypotheses-unique-support-residual-phase-search",
    candidate_quad_count:0,refined_hypothesis_count:0,residual_seed_candidate_count:0,residual_peaks_after_provisional_fit:0,selected_score:null,grid_support_fraction:0,matched_intersections:0,row_span:0,column_span:0,top_hypotheses:[],top_refined_hypotheses:[]};
  if(peakXY.length<12){diag.failure="too_few_heatmap_peaks";return {points:[],diagnostics:diag};}
  const hull=gridCornerHypotheses(peakXY,peakConf,n);diag.hull_diagnostics=hull.diagnostics;diag.candidate_quad_count=hull.hypotheses.length;
  if(!hull.hypotheses.length){diag.failure="no_valid_convex_quadrilateral_from_heatmap_peaks";return {points:[],diagnostics:diag};}
  const index=new SpatialIndex(peakXY,16),gridCoords=gridCoordinates(n),gray=scoringCanvas?buildGray(scoringCanvas):null;
  const opts={coordinateScale,roiPolygon:roiPolygonCanvas,gray,gridCoords};
  const quick=[],seen=new Set();
  const add=(hyps,source)=>{let added=0;for(const h of hyps){const scored=scoreLattice(h.params,n,index,peakConf,{...opts,scoreLines:false});if(scored.score<=-1e8)continue;
      const sig=quadSignature(h.quad);if(seen.has(sig))continue;seen.add(sig);quick.push({score:scored.score,params:h.params,info:scored.info,quad:h.quad,source});added++;}return added;};
  add(hull.hypotheses,"all_peaks");quick.sort((a,b)=>b.score-a.score);
  diag.top_hypotheses=quick.slice(0,8).map(q=>({initial_score:q.score,support_fraction:q.info.support_fraction,matched_points:q.info.matched_points,
    spatial_zone_fraction:q.info.spatial_zone_fraction,occupied_corner_zone_count:q.info.occupied_corner_zone_count,minimum_projected_step_px:q.info.minimum_projected_step_px,seed_source:q.source,quad_canvas_xy:q.quad}));
  if(!quick.length){diag.failure="all_quadrilateral_hypotheses_failed_geometry_checks";return {points:[],diagnostics:diag};}
  const refined=[];
  const refineEntries=(entries,limit)=>{for(const q of entries.slice(0,limit)){const r=refineHypothesis(q.params,q.score,n,peakXY,peakConf,index,opts,3);if(r){r.info.seed_source=q.source;refined.push(r);}}};
  refineEntries(quick,8);
  if(!refined.length){diag.refined_hypothesis_count=0;diag.failure="no_hypothesis_had_enough_consistent_grid_matches";return {points:[],diagnostics:diag};}
  refined.sort((a,b)=>b.score-a.score);const provisional=refined[0],allIds=new Set(),inlierIds=new Set();
  for(const p of provisional.info.matched_peak_xy){let best=Infinity,bestI=-1;for(let i=0;i<peakXY.length;i++){const d=distance(p,peakXY[i]);if(d<best){best=d;bestI=i;}}if(bestI>=0)allIds.add(bestI);}
  for(const p of provisional.info.inlier_matched_peak_xy){let best=Infinity,bestI=-1;for(let i=0;i<peakXY.length;i++){const d=distance(p,peakXY[i]);if(d<best){best=d;bestI=i;}}if(bestI>=0)inlierIds.add(bestI);}
  const residualIds=peakXY.map((_,i)=>i).filter(i=>!inlierIds.has(i));diag.residual_peaks_after_provisional_fit=residualIds.length;
  diag.residual_peak_sources={assigned_but_fit_rejected:Array.from(allIds).filter(i=>!inlierIds.has(i)).length,not_assigned_to_provisional_grid:peakXY.length-allIds.size,total_seed_peaks:residualIds.length};
  let residualAdded=0;const minResidual=Math.max(12,Math.ceil(n*n*0.08));
  if(residualIds.length>=minResidual){const rh=gridCornerHypotheses(residualIds.map(i=>peakXY[i]),residualIds.map(i=>peakConf[i]),n);diag.residual_hull_diagnostics=rh.diagnostics;
    residualAdded=add(rh.hypotheses,"provisional_residual_peaks");const entries=quick.filter(q=>q.source==="provisional_residual_peaks").sort((a,b)=>b.score-a.score);refineEntries(entries,4);}
  diag.residual_seed_candidate_count=residualAdded;

  const phaseDiag={performed:false,source_hypotheses:0,coarse_candidates_generated:0,coarse_offsets_scored:0,line_rescored_candidate_count:0,refined_offset_count:0,offsets:[],offset_range:[-2,2],pitch_scale_factors_tested:[]};
  refined.sort((a,b)=>b.score-a.score);const phaseSources=refined.slice(0,2),specs=phaseSearchSpecs(n),phaseScales=[1,(n-1)/n,(n-1)/(n+1)],quickPhases=[],seenPhase=new Set();let generated=0;
  for(let sourceRank=0;sourceRank<phaseSources.length;sourceRank++)for(const [dc,dr,sc,sr] of specs){generated++;let shifted;try{shifted=shiftLatticeParams(phaseSources[sourceRank].params,dc,dr,sc,sr);}catch{continue;}
    const corners=distortedProject(shifted,[[0,0],[n-1,0],[n-1,n-1],[0,n-1]]),sig=corners.flat().map(v=>v.toFixed(1)).join(",");if(seenPhase.has(sig))continue;seenPhase.add(sig);
    const s=scoreLattice(shifted,n,index,peakConf,{...opts,scoreLines:false});if(s.score<=-1e8)continue;
    quickPhases.push({score:s.score,params:shifted,dc,dr,sc,sr,sourceRank,info:s.info});}
  quickPhases.sort((a,b)=>b.score-a.score);const coarse=[];
  for(const q of quickPhases.slice(0,16)){const s=scoreLattice(q.params,n,index,peakConf,{...opts,scoreLines:true});if(s.score<=-1e8)continue;coarse.push({...q,score:s.score,info:s.info});}
  coarse.sort((a,b)=>b.score-a.score);phaseDiag.performed=true;phaseDiag.source_hypotheses=phaseSources.length;phaseDiag.coarse_candidates_generated=generated;phaseDiag.coarse_offsets_scored=quickPhases.length;phaseDiag.line_rescored_candidate_count=coarse.length;phaseDiag.pitch_scale_factors_tested=phaseScales;
  phaseDiag.coarse_top_offsets=coarse.slice(0,8).map(q=>({columns:q.dc,rows:q.dr,pitch_scale_columns:q.sc,pitch_scale_rows:q.sr,source_rank:q.sourceRank,score:q.score,matched_points:q.info.matched_points,line_evidence:q.info.grid_line_evidence?.score}));
  const phaseAdded=[];
  for(const q of coarse.slice(0,4)){const r=refineHypothesis(q.params,q.score,n,peakXY,peakConf,index,opts,2);if(!r)continue;r.info.seed_source="integer_phase_search";Object.assign(r.info,{phase_offset_columns:q.dc,phase_offset_rows:q.dr,phase_scale_columns:q.sc,phase_scale_rows:q.sr,phase_source_rank:q.sourceRank});refined.push(r);
    phaseAdded.push({columns:q.dc,rows:q.dr,pitch_scale_columns:q.sc,pitch_scale_rows:q.sr,source_rank:q.sourceRank,coarse_score:q.score,refined_score:r.score,matched_points:r.matches.length,line_evidence:r.info.grid_line_evidence?.score});}
  phaseDiag.refined_offset_count=phaseAdded.length;phaseDiag.offsets=phaseAdded;diag.integer_phase_search=phaseDiag;diag.candidate_hypotheses_scored_total=quick.length;
  refined.sort((a,b)=>b.score-a.score);const d4=dedupeD4(refined);const candidates=d4.unique;diag.d4_equivalent_hypotheses_removed=d4.duplicates.length;diag.d4_equivalent_hypothesis_details=d4.duplicates.slice(0,20);diag.refined_hypothesis_count_before_d4_dedup=refined.length;diag.refined_hypothesis_count=candidates.length;
  const compact=q=>{const i=q.info;return {score:q.score,initial_score:i.initial_score,matched_points:i.matched_points,row_span:i.row_span,column_span:i.column_span,support_fraction:i.support_fraction,
    spatial_zone_count:i.spatial_zone_count,spatial_zone_fraction:i.spatial_zone_fraction,occupied_corner_zone_count:i.occupied_corner_zone_count,mean_affinity:i.mean_affinity,
    mean_matched_distance_px:i.mean_matched_distance_px,median_matched_distance_px:i.median_matched_distance_px,fit_rmse_px:i.fit_rmse_px,minimum_projected_step_px:i.minimum_projected_step_px,
    effective_model_step_px:i.effective_model_step_px,effective_heatmap_step_px:i.effective_heatmap_step_px,coordinate_scale:i.coordinate_scale,distortion_bound_hits:i.distortion_bound_hits,
    low_spacing_penalty:i.low_spacing_penalty,distortion:i.distortion,seed_source:i.seed_source,phase_offset_columns:i.phase_offset_columns,phase_offset_rows:i.phase_offset_rows,
    phase_scale_columns:i.phase_scale_columns,phase_scale_rows:i.phase_scale_rows,phase_source_rank:i.phase_source_rank,roi_containment:i.roi_containment,grid_line_evidence:i.grid_line_evidence,fitted_grid_corners_canvas_xy:i.fitted_grid_corners_canvas_xy};};
  diag.top_refined_hypotheses=candidates.slice(0,5).map(compact);
  const best=candidates[0];if(!best){diag.failure="no_refined_hypotheses";return {points:[],diagnostics:diag};}
  const competitors=[];for(const other of candidates.slice(1)){const gap=best.score-other.score,delta=d4CornerDistance(best.info.fitted_grid_corners_canvas_xy,other.info.fitted_grid_corners_canvas_xy),thresholdPx=Math.max(8,0.30*Math.min(best.info.minimum_projected_step_px||0,other.info.minimum_projected_step_px||0));
    if(gap<=0.08&&delta>=thresholdPx)competitors.push({score_gap:gap,mean_corner_displacement_px:delta,ambiguity_distance_threshold_px:thresholdPx,score:other.score,seed_source:other.info.seed_source,phase_offset_columns:other.info.phase_offset_columns,phase_offset_rows:other.info.phase_offset_rows,support_fraction:other.info.support_fraction,matched_points:other.info.matched_points,grid_line_evidence:other.info.grid_line_evidence?.score});}
  diag.hypothesis_ambiguity={competing_plausible_alternatives:competitors,is_ambiguous:competitors.length>0,rule:"alternative within 0.08 score and D4-aligned mean fitted-corner displacement >= max(8px, 0.30 projected cell)"};
  diag.selected_score=best.score;diag.grid_support_fraction=best.info.support_fraction;diag.matched_intersections=best.matches.length;diag.row_span=best.info.row_span;diag.column_span=best.info.column_span;diag.selected_fit_rmse_px=best.info.fit_rmse_px;diag.selected_distortion=best.info.distortion;diag.selected_lattice_score=compact(best);
  const minStep=best.info.minimum_projected_step_px,effective=minStep*Math.max(1,coordinateScale);diag.minimum_projected_step_px=minStep;diag.effective_model_step_px=effective;diag.effective_heatmap_step_px=effective/2;diag.coordinate_scale=Math.max(1,coordinateScale);
  if(best.matches.length<Math.max(12,Math.ceil(n*n*0.16))||best.info.row_span<4||best.info.column_span<4)diag.failure="insufficient_global_grid_support";
  else if(best.info.support_fraction<0.35)diag.failure="insufficient_unique_grid_support";
  else if(effective<4)diag.failure="projected_grid_spacing_below_reliable_heatmap_resolution";
  else if(competitors.length)diag.failure="ambiguous_competing_grid_hypotheses";
  return {points:best.matches,params:best.params,diagnostics:diag,allCandidates:candidates};
}

export function fitGridOverlay(canvas, calibration, n, points = [], inlierThreshold = 3.5) {
  const out=document.createElement("canvas");out.width=512;out.height=512;const ctx=out.getContext("2d");ctx.drawImage(canvas,0,0);
  const p=calibration.params,samples=Math.max(64,n*8),sample=Array.from({length:samples},(_,i)=>(n-1)*i/(samples-1));
  ctx.strokeStyle="rgb(235,65,205)";ctx.lineWidth=1;
  for(let r=0;r<n;r++){const line=distortedProject(p,sample.map(c=>[c,r]));ctx.beginPath();line.forEach((q,i)=>i?ctx.lineTo(q[0],q[1]):ctx.moveTo(q[0],q[1]));ctx.stroke();}
  for(let c=0;c<n;c++){const line=distortedProject(p,sample.map(r=>[c,r]));ctx.beginPath();line.forEach((q,i)=>i?ctx.lineTo(q[0],q[1]):ctx.moveTo(q[0],q[1]));ctx.stroke();}
  const grid=distortedProject(p,gridCoordinates(n));for(const q of grid)if(q[0]>=-4&&q[0]<516&&q[1]>=-4&&q[1]<516){ctx.beginPath();ctx.arc(q[0],q[1],2,0,Math.PI*2);ctx.strokeStyle="#ffe16b";ctx.stroke();}
  for(const point of points){const pred=distortedProject(p,[[point.col,point.row]])[0],err=distance(pred,[point.x,point.y]);ctx.beginPath();ctx.arc(point.x,point.y,3.8,0,Math.PI*2);ctx.strokeStyle=err<=inlierThreshold?"#17d75a":"#ff403d";ctx.stroke();}
  return out;
}
