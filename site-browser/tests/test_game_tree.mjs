// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from 'node:assert/strict';
import {
  appendGameTreeMove, createGameTree, gameTreeChoices, gameTreePath,
  gameTreeSummary, getGameTreeNode, navigateGameTree, parseSgfGame,
  serializeGameTreeSgf,
} from '../go-game.mjs';

const empty = n => Array.from({ length: n }, () => Array(n).fill('.'));
const tree = createGameTree(empty(9), 'B');
const black = appendGameTreeMove(tree, 'B', [4, 4], 'Player');
const whiteMain = appendGameTreeMove(tree, 'W', [3, 3], 'Player');
const mainId = whiteMain.id;
// Undo is a cursor change; the original child remains in the tree.
navigateGameTree(tree, black.id);
assert.equal(gameTreeChoices(tree, black.id).length, 1);
const whiteAlt = appendGameTreeMove(tree, 'W', [5, 5], 'Player');
assert.notEqual(whiteAlt.id, mainId);
assert.equal(gameTreeChoices(tree, black.id).length, 2);
assert.equal(gameTreePath(tree, whiteAlt.id).length, 2);
// Revisiting a previous child selects it instead of creating a duplicate.
navigateGameTree(tree, black.id);
const same = appendGameTreeMove(tree, 'W', [3, 3], 'Player');
assert.equal(same.id, mainId);
assert.equal(gameTreeChoices(tree, black.id).length, 2);

const sgf = serializeGameTreeSgf(tree);
assert.match(sgf, /\(;W\[dd\]\)\(;W\[ff\]\)/);
const roundTrip = parseSgfGame(sgf);
assert.equal(roundTrip.nodes.length, tree.nodes.length);
assert.equal(roundTrip.nodes.filter(node => node.children.length > 1).length, 1);
const importedRoot = getGameTreeNode(roundTrip, roundTrip.rootId);
const importedBlack = getGameTreeNode(roundTrip, importedRoot.children[0]);
assert.equal(importedBlack.children.length, 2);
assert.equal(serializeGameTreeSgf(roundTrip, { currentPathOnly: true }).includes('(;W[dd])'), false);
assert.match(serializeGameTreeSgf(roundTrip, { currentPathOnly: true }), /;B\[ee\]/);

const withComment = serializeGameTreeSgf(tree).replace(';B[ee]', ';B[ee]C[main line\\] comment]');
const parsedComment = parseSgfGame(withComment);
assert.equal(getGameTreeNode(parsedComment, getGameTreeNode(parsedComment, parsedComment.rootId).children[0]).comment, 'main line] comment');

// Non-empty photo/setup positions are the SGF root; black/white setup stones
// and the selected next player survive export/import without an empty-board assumption.
const seededBoard = empty(9); seededBoard[2][3] = 'X'; seededBoard[6][5] = 'O';
const seededTree = createGameTree(seededBoard, 'W');
const seededSgf = serializeGameTreeSgf(seededTree);
assert.match(seededSgf, /PL\[W\]AB\[dc\]AW\[fg\]/);
const seededRoundTrip = parseSgfGame(seededSgf);
assert.deepEqual(getGameTreeNode(seededRoundTrip, seededRoundTrip.rootId).board, seededBoard);
assert.equal(getGameTreeNode(seededRoundTrip, seededRoundTrip.rootId).nextColor, 'W');

// Standard SGF compressed setup rectangles and pass moves are accepted.
const setup = parseSgfGame('(;GM[1]FF[4]SZ[9]PL[W]AB[aa:bb]AW[cc];W[];B[dd])');
assert.equal(getGameTreeNode(setup, setup.rootId).board[1][1], 'X');
assert.equal(getGameTreeNode(setup, setup.rootId).nextColor, 'W');
assert.equal(getGameTreePathEnd(setup).nextColor, 'W');
function getGameTreePathEnd(t) { return getGameTreeNode(t, t.currentId); }

assert.throws(() => parseSgfGame('not SGF'), /SGF/i);
console.log('branched SGF tree, undo/rebranch, SGF import/export, setup and pass tests passed');
