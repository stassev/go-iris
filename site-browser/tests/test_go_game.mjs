// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from 'node:assert/strict';
import {applyGoMove,boardSignature,gtpVertexToMove,positionSgf,replayMoves} from '../go-game.mjs';

const empty = n => Array.from({length:n},()=>Array(n).fill('.'));
let board = empty(9);
let result = applyGoMove(board,'B',[4,4]);
assert.equal(result.board[4][4],'X');
board=result.board;
result=applyGoMove(board,'W',[4,5]);
assert.equal(result.board[4][5],'O');

// Capture a one-liberty white stone.
board=empty(5);board[1][1]='O';board[0][1]='X';board[1][0]='X';board[1][2]='X';
result=applyGoMove(board,'B',[2,1]);
assert.equal(result.captures,1);assert.equal(result.board[1][1],'.');assert.equal(result.board[2][1],'X');

// Suicide is rejected.
board=empty(5);board[0][1]='O';board[1][0]='O';board[1][2]='O';board[2][1]='O';
assert.throws(()=>applyGoMove(board,'B',[1,1],new Set([boardSignature(board)])),/suicide/);

// A classic one-stone ko recapture is stopped by Japanese simple ko.
board=empty(5);board[0][1]='X';board[1][0]='X';board[1][2]='X';board[1][1]='O';
board[2][0]='O';board[2][2]='O';board[3][1]='O';
const initial=boardSignature(board),capture=applyGoMove(board,'B',[2,1]);
assert.equal(capture.captures,1);
assert.equal(capture.koBanSignature,initial);
assert.throws(()=>applyGoMove(capture.board,'W',[1,1],capture.koBanSignature),/immediate ko/);
// A pass clears simple-ko prohibition, as does any intervening non-capture move.
const passed=applyGoMove(capture.board,'W',null,capture.koBanSignature);
assert.equal(passed.koBanSignature,null);
assert.doesNotThrow(()=>applyGoMove(capture.board,'W',[1,1],null));

assert.deepEqual(gtpVertexToMove('D4',9),[5,3]);
assert.deepEqual(gtpVertexToMove('T19',19),[0,18]);
assert.equal(gtpVertexToMove('pass',9),null);
assert.equal(gtpVertexToMove('resign',9),'resign');
const setup=empty(9);setup[0][0]='X';setup[8][8]='O';
const sgf=positionSgf(setup, 'B');
assert.match(sgf,/AB\[aa\]/);assert.match(sgf,/AW\[ii\]/);assert.match(sgf,/PL\[B\]/);assert.match(sgf,/RU\[Japanese\]/);
const n9=empty(9), replay=replayMoves(n9,'B',[{color:'B',move:[4,4]},{color:'W',move:[4,5]}]);
assert.equal(replay.board[4][4],'X');assert.equal(replay.board[4][5],'O');assert.equal(replay.color,'B');
console.log('Go game rules, SGF, GTP coordinates: PASS');
