// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { appendGameTreeMove, createPlayGame, navigateGameTree } from "../play-core.mjs";
import { analysisBranchPath } from "../analysis-branch-path.mjs";

const tree = createPlayGame({ boardSize: 9, rules: "japanese", komi: 6.5 });
const main1 = appendGameTreeMove(tree, "B", [4, 4], "test");
const main2 = appendGameTreeMove(tree, "W", [3, 4], "test");
const main3 = appendGameTreeMove(tree, "B", [3, 5], "test");
const main4 = appendGameTreeMove(tree, "W", [2, 5], "test");

// Create an alternative first move at the root, with a continuation and a
// nested sibling that must not leak into that straight branch's graph.
navigateGameTree(tree, tree.rootId);
const alt1 = appendGameTreeMove(tree, "B", [5, 5], "test");
const alt2 = appendGameTreeMove(tree, "W", [5, 4], "test");
const alt3 = appendGameTreeMove(tree, "B", [6, 4], "test");
const alt4 = appendGameTreeMove(tree, "W", [6, 3], "test");
navigateGameTree(tree, alt2.id);
const alt2Sibling = appendGameTreeMove(tree, "B", [4, 5], "test");

// Add a second branch below the main line to verify ancestor-selected paths
// take the main continuation and do not include later alternatives.
navigateGameTree(tree, main2.id);
const main2Sibling = appendGameTreeMove(tree, "B", [1, 1], "test");

const ids = node => analysisBranchPath(tree, node.id).map(item => item.id);
assert.deepEqual(ids(main1), [tree.rootId, main1.id, main2.id, main3.id, main4.id]);
assert.deepEqual(ids(main2), [tree.rootId, main1.id, main2.id, main3.id, main4.id],
  "selecting an earlier move on the main line retains its later straight continuation");
assert.deepEqual(ids(main2Sibling), [tree.rootId, main1.id, main2.id, main2Sibling.id],
  "selecting another branch switches to that branch and follows its straight continuation");
assert.deepEqual(ids(alt1), [tree.rootId, alt1.id, alt2.id, alt3.id, alt4.id],
  "a selected alternate first move includes the rest of its main continuation");
assert.deepEqual(ids(alt2), [tree.rootId, alt1.id, alt2.id, alt3.id, alt4.id],
  "clicking an earlier move within a sub-branch does not truncate its later moves");
assert.deepEqual(ids(alt3), [tree.rootId, alt1.id, alt2.id, alt3.id, alt4.id]);
assert.ok(!ids(alt2).includes(alt2Sibling.id), "sibling variations are excluded from the selected branch graph");
assert.ok(!ids(main2).includes(main2Sibling.id), "a branch that diverts below the selected line is excluded");

// Evaluations are intentionally sparse: the path retains all positions but
// only evaluated nodes become graph dots in the renderer.
for (const id of [tree.rootId, main2.id, main4.id, alt1.id, alt3.id])
  tree.nodes.find(node => node.id === id).analysis = { blackWinrate: 0.5 };
const altPath = analysisBranchPath(tree, alt2.id);
assert.equal(altPath.length, 5);
assert.deepEqual(altPath.filter(node => Number.isFinite(node.analysis?.blackWinrate)).map(node => node.id),
  [tree.rootId, alt1.id, alt3.id]);
assert.deepEqual(analysisBranchPath(tree, tree.rootId).map(node => node.id),
  [tree.rootId, main1.id, main2.id, main3.id, main4.id],
  "the root position defaults to the main line when no branch has yet been selected");
assert.deepEqual(analysisBranchPath(null), []);
console.log("Selected-variation analysis branch-path tests passed");
