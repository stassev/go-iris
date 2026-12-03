// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Reconcile the move ledger that must have produced a photographed root board.
 * Black/white prisoner fields use the application's convention: Black's
 * prisoners are White stones captured by Black; White's prisoners are Black
 * stones captured by White. A pass is a turn but does not leave a stone.
 *
 * Null historical fields mean "calculate/default". Unspecified passes and
 * handicap default to zero; the first player follows standard handicap rules;
 * missing prisoner counts are solved with the smallest one-sided capture
 * total consistent with alternating turns.
 */
export function solveHistoryBalance({
  blackStones,
  whiteStones,
  firstPlayer = null,
  nextPlayer,
  handicap = null,
  blackPrisonersBeforeRoot = null,
  whitePrisonersBeforeRoot = null,
  blackPassesBeforeRoot = null,
  whitePassesBeforeRoot = null,
} = {}) {
  const fail = (error, details = {}) => ({ ok: false, error, ...details });
  const validCount = (value, maximum = 100000) => Number.isInteger(value) && value >= 0 && value <= maximum;
  if (!validCount(blackStones, 361) || !validCount(whiteStones, 361) || blackStones + whiteStones > 361)
    return fail("The detected Black and White stone counts must be whole numbers whose combined total is from 0 to 361.");
  if (nextPlayer !== "B" && nextPlayer !== "W")
    return fail("Choose Black or White as the next player to move.");

  const h = handicap === null ? 0 : handicap;
  if (!validCount(h, 9)) return fail("Handicap must be a whole number from 0 to 9.");
  if (h === 1) return fail("A one-stone handicap is not a standard Go handicap. Use an even game (0) or at least two handicap stones.");
  const first = firstPlayer ?? (h >= 2 ? "W" : "B");
  if (first !== "B" && first !== "W") return fail("Choose Black or White as the first player.");
  if (h === 0 && first !== "B")
    return fail("With no handicap, standard Go rules require Black to play first. Correct the first player or the handicap.");
  if (h >= 2 && first !== "W")
    return fail(`With ${h} Black handicap stones, White must play first. Correct the first player or the handicap.`);

  const blackPasses = blackPassesBeforeRoot === null ? 0 : blackPassesBeforeRoot;
  const whitePasses = whitePassesBeforeRoot === null ? 0 : whitePassesBeforeRoot;
  if (!validCount(blackPasses) || !validCount(whitePasses))
    return fail("Pass counts must be non-negative whole numbers.");
  const blackPrisonersManual = blackPrisonersBeforeRoot !== null;
  const whitePrisonersManual = whitePrisonersBeforeRoot !== null;
  if (blackPrisonersManual && !validCount(blackPrisonersBeforeRoot))
    return fail("White stones captured by Black must be a non-negative whole number.");
  if (whitePrisonersManual && !validCount(whitePrisonersBeforeRoot))
    return fail("Black stones captured by White must be a non-negative whole number.");

  // Black moves minus White moves. Starting player and next player encode the
  // exact alternation balance: +1, 0, or -1.
  const requiredMoveDifference = first === "B"
    ? (nextPlayer === "W" ? 1 : 0)
    : (nextPlayer === "B" ? -1 : 0);

  // B - H + (Black stones captured by White) + Black passes
  //   - W - (White stones captured by Black) - White passes = required diff.
  // Thus W-prisoners - B-prisoners must equal this residual.
  const requiredCaptureDifference = requiredMoveDifference
    - (blackStones - h + blackPasses)
    + (whiteStones + whitePasses);

  let blackPrisoners = blackPrisonersManual ? blackPrisonersBeforeRoot : null;
  let whitePrisoners = whitePrisonersManual ? whitePrisonersBeforeRoot : null;
  if (blackPrisonersManual && whitePrisonersManual) {
    const suppliedDifference = whitePrisoners - blackPrisoners;
    if (suppliedDifference !== requiredCaptureDifference) {
      return fail(
        `The entered capture totals do not balance. The board and other entries require (Black stones captured by White) − (White stones captured by Black) = ${requiredCaptureDifference}, but your entries give ${suppliedDifference}. Change one or more capture, pass, handicap, first-player or next-player values.`,
        { requiredMoveDifference, requiredCaptureDifference, suppliedDifference },
      );
    }
  } else if (blackPrisonersManual) {
    whitePrisoners = blackPrisoners + requiredCaptureDifference;
    if (whitePrisoners < 0) {
      return fail(
        `No non-negative number of Black stones captured by White can balance these entries. The equation requires ${whitePrisoners}, but a capture count cannot be negative. Recheck the captured-stone count, passes, handicap and whose turn it is.`,
        { requiredMoveDifference, requiredCaptureDifference },
      );
    }
  } else if (whitePrisonersManual) {
    blackPrisoners = whitePrisoners - requiredCaptureDifference;
    if (blackPrisoners < 0) {
      return fail(
        `No non-negative number of White stones captured by Black can balance these entries. The equation requires ${blackPrisoners}, but a capture count cannot be negative. Recheck the captured-stone count, passes, handicap and whose turn it is.`,
        { requiredMoveDifference, requiredCaptureDifference },
      );
    }
  } else if (requiredCaptureDifference >= 0) {
    blackPrisoners = 0;
    whitePrisoners = requiredCaptureDifference;
  } else {
    blackPrisoners = -requiredCaptureDifference;
    whitePrisoners = 0;
  }

  const blackMoves = blackStones - h + whitePrisoners + blackPasses;
  const whiteMoves = whiteStones + blackPrisoners + whitePasses;
  if (blackMoves < 0 || whiteMoves < 0) {
    const side = blackMoves < 0 ? "Black" : "White";
    const moves = blackMoves < 0 ? blackMoves : whiteMoves;
    return fail(
      `The entered values imply ${moves} ${side} moves before the photographed position. A move count cannot be negative. For Black, recheck handicap, Black stones captured by White and Black passes; for White, recheck White stones captured by Black and White passes. Also verify the detected board and whose turn it is.`,
      { blackMoves, whiteMoves, requiredMoveDifference, requiredCaptureDifference },
    );
  }
  // A prisoner count proves that the capturing player made at least one move.
  // One move may capture several stones, so this is a lower-bound check only.
  if (whitePrisoners > 0 && whiteMoves - whitePasses === 0)
    return fail("The entries say White captured one or more Black stones, but also imply that White made no stone-placing move (only passes or none). A pass cannot capture. Recheck White's board stones, White stones captured by Black, White passes, and the next player.",
      { blackMoves, whiteMoves, requiredMoveDifference, requiredCaptureDifference });
  if (blackPrisoners > 0 && blackMoves - blackPasses === 0)
    return fail("The entries say Black captured one or more White stones, but also imply that Black made no stone-placing move (only passes or none). A pass cannot capture. Recheck Black's board stones, handicap, Black stones captured by White, Black passes, and the next player.",
      { blackMoves, whiteMoves, requiredMoveDifference, requiredCaptureDifference });
  const actualMoveDifference = blackMoves - whiteMoves;
  if (actualMoveDifference !== requiredMoveDifference) {
    return fail("The calculated move counts still do not match the selected turn order. Recheck the manual entries.",
      { requiredMoveDifference, actualMoveDifference, blackMoves, whiteMoves });
  }

  return {
    ok: true,
    firstPlayer: first,
    nextPlayer,
    blackStones,
    whiteStones,
    blackMoves,
    whiteMoves,
    requiredMoveDifference,
    actualMoveDifference,
    history: {
      blackPrisonersBeforeRoot: blackPrisoners,
      whitePrisonersBeforeRoot: whitePrisoners,
      blackPassesBeforeRoot: blackPasses,
      whitePassesBeforeRoot: whitePasses,
      handicap: h,
      complete: true,
      source: "physical-root-history-balance",
    },
    assumptions: {
      handicapDefaulted: handicap === null,
      passesDefaulted: blackPassesBeforeRoot === null || whitePassesBeforeRoot === null,
      prisonersCalculated: !blackPrisonersManual || !whitePrisonersManual,
      firstPlayerDefaulted: firstPlayer === null,
    },
  };
}
