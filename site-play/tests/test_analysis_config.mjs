// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { DEFAULT_ANALYSIS_NETWORK, analysisNodesForGame, resolveAnalysisNetwork, winratePerspectiveColor } from "../analysis-config.mjs";

assert.equal(DEFAULT_ANALYSIS_NETWORK, "b6c96");
assert.equal(resolveAnalysisNetwork(undefined, {}), "b6c96", "B6/C96 is the independent analysis default");
assert.equal(resolveAnalysisNetwork("b10c128", { b10c128: false }), "b6c96", "an unavailable B10 cannot be selected");
assert.equal(resolveAnalysisNetwork("b10c128", { b10c128: true }), "b10c128", "an installed B10 can be selected");
assert.equal(resolveAnalysisNetwork("tf3b11c768", { tf3b11c768: false }), "b6c96", "TF3 is unavailable until downloaded");
assert.equal(resolveAnalysisNetwork("tf3b11c768", { tf3b11c768: true }), "tf3b11c768", "an installed TF3 transformer can be selected");
assert.equal(resolveAnalysisNetwork("humanSL", { b10c128: true, tf3b11c768: true }), "b6c96", "Human SL is not an evaluation network");
assert.equal(winratePerspectiveColor("human", "katago-b6c96"), "B");
assert.equal(winratePerspectiveColor("katago-b6c96", "humanSL"), "B", "AI-vs-AI uses Black");
assert.equal(winratePerspectiveColor("katago-b6c96", "human"), "W", "human White sees White win probability");
assert.equal(winratePerspectiveColor("human", "human"), "B", "human-vs-human keeps conventional Black perspective");
{
  const root = { id: "root", children: ["main-1", "variation-1"] };
  const main = { id: "main-1", children: ["main-2"] };
  const main2 = { id: "main-2", children: [] };
  const variation = { id: "variation-1", children: ["variation-2"] };
  const variation2 = { id: "variation-2", children: [] };
  const tree = { rootId: "root", nodes: [root, main, main2, variation, variation2] };
  assert.deepEqual(analysisNodesForGame(tree).map(node => node.id),
    ["root", "main-1", "main-2", "variation-1", "variation-2"],
    "whole-game analysis must include the root and every position on every variation");
  assert.throws(() => analysisNodesForGame({ rootId: "root", nodes: [root, main] }), /missing node/,
    "a malformed variation must fail explicitly rather than silently omitting positions");
}
console.log("Independent KataGo analysis selection and win-rate perspective tests passed.");
