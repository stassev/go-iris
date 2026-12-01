// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { solveHistoryBalance } from "../history-balance.mjs";

// No handicap, Black started, Black to move: the 2-stone imbalance is
// explained by two White stones captured by Black.
{
  const result = solveHistoryBalance({ blackStones: 10, whiteStones: 8, nextPlayer: "B" });
  assert.equal(result.ok, true);
  assert.equal(result.firstPlayer, "B");
  assert.equal(result.history.blackPrisonersBeforeRoot, 2);
  assert.equal(result.history.whitePrisonersBeforeRoot, 0);
  assert.equal(result.blackMoves, result.whiteMoves);
}

// With Black to move after White has started, Black has one fewer move; the
// minimal one-sided explanation is one Black stone captured by White.
{
  const result = solveHistoryBalance({ blackStones: 8, whiteStones: 8, firstPlayer: "B", nextPlayer: "W" });
  assert.equal(result.ok, true);
  assert.equal(result.history.whitePrisonersBeforeRoot, 1);
  assert.equal(result.blackMoves - result.whiteMoves, 1);
}

// Handicap stones are setup stones, not Black moves; White starts a handicap game.
{
  const result = solveHistoryBalance({ blackStones: 2, whiteStones: 0, handicap: 2, nextPlayer: "W" });
  assert.equal(result.ok, true);
  assert.equal(result.firstPlayer, "W");
  assert.equal(result.history.handicap, 2);
  assert.equal(result.history.blackPrisonersBeforeRoot, 0);
}

// Passes contribute moves even though they do not add stones to the board.
{
  const result = solveHistoryBalance({ blackStones: 5, whiteStones: 5, nextPlayer: "B", blackPassesBeforeRoot: 1 });
  assert.equal(result.ok, true);
  assert.equal(result.history.blackPrisonersBeforeRoot, 1);
  assert.equal(result.blackMoves, result.whiteMoves);
}

// A manually supplied count can force the other prisoner's count to be derived.
{
  const result = solveHistoryBalance({ blackStones: 10, whiteStones: 8, nextPlayer: "B", whitePrisonersBeforeRoot: 0 });
  assert.equal(result.ok, true);
  assert.equal(result.history.whitePrisonersBeforeRoot, 0);
  assert.equal(result.history.blackPrisonersBeforeRoot, 2);
}

// Contradictory manual prisoner totals and impossible one-sided derivations
// are rejected only when the caller asks to apply the completed form.
{
  const result = solveHistoryBalance({ blackStones: 10, whiteStones: 8, nextPlayer: "B",
    blackPrisonersBeforeRoot: 0, whitePrisonersBeforeRoot: 0 });
  assert.equal(result.ok, false);
  assert.match(result.error, /do not balance/);
}
{
  const result = solveHistoryBalance({ blackStones: 10, whiteStones: 8, nextPlayer: "B",
    blackPrisonersBeforeRoot: 0 });
  assert.equal(result.ok, false);
  assert.match(result.error, /equation requires -2/);
}

// Handicap stones can be captured, so the remaining Black stones may be
// fewer than the original handicap. The move ledger must still imply a
// plausible capturing move by White (here: one White pass is also entered).
{
  const result = solveHistoryBalance({ blackStones: 0, whiteStones: 1, handicap: 2,
    nextPlayer: "B" });
  assert.equal(result.ok, true);
  assert.equal(result.blackMoves, 0);
  assert.equal(result.whiteMoves, 1);
  assert.equal(result.history.whitePrisonersBeforeRoot, 2);
}
assert.match(solveHistoryBalance({ blackStones: 0, whiteStones: 0, handicap: 2, nextPlayer: "B" }).error, /move count/i);
assert.match(solveHistoryBalance({ blackStones: 2, whiteStones: 0, handicap: 1, nextPlayer: "W" }).error, /one-stone handicap/);
assert.match(solveHistoryBalance({ blackStones: 2, whiteStones: 0, handicap: 2, firstPlayer: "B", nextPlayer: "W" }).error, /White must play first/);
assert.match(solveHistoryBalance({ blackStones: 0, whiteStones: 0, firstPlayer: "W", nextPlayer: "W" }).error, /Black to play first/);

console.log("history-balance tests passed");
