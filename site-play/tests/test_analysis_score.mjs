// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { blackPerspectiveLead, scoreLeadGraphPoints, scoreLeadGraphLinePoints, normalizeAnalysisVisits, symmetricLeadAxis } from "../analysis-score.mjs";

assert.equal(blackPerspectiveLead(3.5, "B"), 3.5);
assert.equal(blackPerspectiveLead(3.5, "W"), -3.5, "white-to-play scoreLead is converted to Black perspective");
assert.equal(blackPerspectiveLead("bad", "B"), null);
assert.equal(blackPerspectiveLead(null, "B"), null, "missing scoreLead must not be rendered as a zero-point lead");
assert.equal(blackPerspectiveLead(1, "X"), null);
const path = [
  { analysis: { blackLead: 2.5 } },
  { analysis: { blackLead: -1.5 } },
  { analysis: {} },
  { analysis: { blackLead: null } },
];
assert.deepEqual(scoreLeadGraphPoints(path, "B"), [
  { ply: 0, lead: 2.5 }, { ply: 1, lead: -1.5 }, { ply: 2, lead: null }, { ply: 3, lead: null },
]);
assert.deepEqual(scoreLeadGraphPoints(path, "W"), [
  { ply: 0, lead: -2.5 }, { ply: 1, lead: 1.5 }, { ply: 2, lead: null }, { ply: 3, lead: null },
]);
assert.deepEqual(scoreLeadGraphLinePoints(scoreLeadGraphPoints([
  { analysis: { blackLead: 4.25 } },
  { analysis: {} },
  { analysis: { blackLead: null } },
  { analysis: { blackLead: -2.5 } },
  { analysis: {} },
], "B")), [
  { ply: 0, lead: 4.25 },
  { ply: 3, lead: -2.5 },
], "the graph connects real estimates across multiple unevaluated plies without inventing intermediate values");
assert.deepEqual(scoreLeadGraphLinePoints([{ ply: 1, lead: null }, { ply: 2, lead: Number.NaN }]), []);
assert.equal(normalizeAnalysisVisits("250"), 250);
assert.equal(normalizeAnalysisVisits("0"), 1);
assert.equal(normalizeAnalysisVisits("250000"), 100000);
assert.equal(normalizeAnalysisVisits("12.5"), 250);
assert.deepEqual(symmetricLeadAxis([2.1, -7.3]), { min: -10, max: 10, step: 5 });
assert.deepEqual(symmetricLeadAxis([]), { min: -5, max: 5, step: 2.5 });
console.log("KataGo scoreLead perspective conversion, graph series, and independent analysis visit validation passed");
