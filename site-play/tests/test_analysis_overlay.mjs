// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { compactVisits, kataGoCandidateOverlay, policyOverlay, candidateLossStyle } from "../analysis-overlay.mjs";

assert.equal(compactVisits(0), "0");
assert.equal(compactVisits(999), "999");
assert.equal(compactVisits(1_000), "1.0k");
assert.equal(compactVisits(10_000), "10k");
assert.equal(compactVisits(1_000_000), "1.0m");

const candidates = kataGoCandidateOverlay([
  { loc: 0, visits: 1200, wr: 0.63, score: 4.8 },
  { loc: 10, visits: 300, wr: 0.48, score: 1.3 },
  { loc: -1, visits: 9000, wr: 0.9 }, // pass is not an on-board marker
  { loc: 1000, visits: 2000, wr: 0.5 }, // invalid for 9x9
  { loc: 8, visits: 0, wr: Number.NaN },
], 9, 2);
assert.equal(candidates.length, 2);
assert.deepEqual(candidates.map(item => [item.row, item.col]), [[0, 0], [1, 1]]);
assert.equal(candidates[0].visitLabel, "1.2k");
assert.equal(candidates[0].percentLabel, "63%");
assert.equal(candidates[1].percentLabel, "48%");
assert.equal(candidates[0].kind, "search");
assert.equal(candidates[0].pointLoss, 0);
assert.equal(candidates[0].pointLossLabel, "0.0pt");
assert.equal(candidates[0].severity, "best");
assert.equal(candidates[1].pointLoss, 3.5);
assert.equal(candidates[1].pointLossLabel, "−3.5pt");
assert.equal(candidates[1].severity, "large");
assert.equal(candidates[0].percentLabel, "63%");
const negativeScores = kataGoCandidateOverlay([
  { loc: 2, visits: 30, wr: 0.55, score: -7.0 },
  { loc: 3, visits: 20, wr: 0.57, score: -4.0 },
], 9);
assert.equal(negativeScores[0].pointLoss, 3);
assert.equal(negativeScores[1].pointLoss, 0);
assert.equal(candidateLossStyle(12).severity, "huge");
const fallback = kataGoCandidateOverlay([
  { loc: 4, visits: 10, wr: 0.60 },
  { loc: 5, visits: 5, wr: 0.55 },
], 9);
assert.equal(fallback[1].pointLoss, null);
assert.equal(fallback[1].pointLossLabel, "−5pp");
assert.equal(fallback[1].hasScore, false);
assert.equal(fallback[1].severity, "unknown");
assert.match(fallback[1].fillColor, /95,105,100/);
const explicitNullScore = kataGoCandidateOverlay([
  { loc: 6, visits: 9, wr: 0.51, score: null },
  { loc: 7, visits: 8, wr: 0.49, score: null },
], 9);
assert.equal(explicitNullScore[0].hasScore, false, "an explicit null score must not become a fabricated 0-point score");
assert.equal(explicitNullScore[0].pointLoss, null);
assert.equal(kataGoCandidateOverlay([], 7).length, 0);

const policy = new Float32Array(9 * 9 + 1);
policy[3] = 0.2;
policy[8] = 0.4;
policy[9 * 9] = 0.99; // pass probability deliberately omitted from board overlay
const marks = policyOverlay(policy, 9, 4);
assert.equal(marks.length, 2);
assert.equal(marks[0].row, 0);
assert.equal(marks[0].col, 8);
assert.equal(marks[0].percentLabel, "40%");
assert.equal(marks[1].percentLabel, "20%");
assert.equal(marks.every(mark => mark.kind === "policy" && mark.visits === null), true);
assert.equal(policyOverlay(null, 9).length, 0);
console.log("KataGo visits/win-rate and Human SL policy overlay tests passed");
