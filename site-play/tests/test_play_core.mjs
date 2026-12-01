// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { appendGameTreeMove, candidateHeatmap, createGameTree, createPlayGame, emptyBoard, handicapPoints, navigateGameTree, parseSgfGame, readSgfMetadata, scorePosition, scoreAllMethods, inferScoringHistory, sgfNeedsRootHistoryPrompt, defaultScoringHistory, endgameOfferState, engineKomiForPosition, countActivePathHistory, serializePlaySgf, classifyDeadStoneGroups, editBoardIntersection, encodeKataGoPosition } from "../play-core.mjs";
// Repeated SGF variations must retain distinct comments without substring de-duplication.
{
  const commentTree = createGameTree(emptyBoard(9), "B");
  const parentId = commentTree.rootId;
  const first = appendGameTreeMove(commentTree, "B", [2, 3], "sgf", "Good move");
  navigateGameTree(commentTree, parentId);
  const sameMove = appendGameTreeMove(commentTree, "B", [2, 3], "sgf", "Good");
  assert.equal(sameMove.id, first.id, "a repeated move should reuse the same tree node");
  assert.equal(sameMove.comment, "Good move · Good", "a distinct shorter comment must not be dropped as a substring");
  navigateGameTree(commentTree, parentId);
  appendGameTreeMove(commentTree, "B", [2, 3], "sgf", "Good");
  assert.equal(sameMove.comment, "Good move · Good", "an exact duplicate comment entry must not be appended twice");
  assert.equal(commentTree.nodes.length, 2, "comment merging must not create a duplicate move node");
}

const knownZeroHistory = { blackPrisonersBeforeRoot: 0, whitePrisonersBeforeRoot: 0,
  blackPassesBeforeRoot: 0, whitePassesBeforeRoot: 0, handicap: 0, complete: true };
{
  const passHistoryTree = createGameTree(emptyBoard(9), "B");
  const rootId = passHistoryTree.rootId;
  const blackPass = appendGameTreeMove(passHistoryTree, "B", null, "test");
  const blackPassId = blackPass.id;
  const whitePass = appendGameTreeMove(passHistoryTree, "W", null, "test");
  const whitePassId = whitePass.id;
  assert.equal(countActivePathHistory(passHistoryTree, rootId).blackPasses, 0);
  assert.equal(countActivePathHistory(passHistoryTree, blackPassId).blackPasses, 1);
  assert.equal(countActivePathHistory(passHistoryTree, whitePassId).whitePasses, 1);
  assert.equal(engineKomiForPosition(passHistoryTree, "aga-territory", 7.5, knownZeroHistory, rootId), 7.5,
    "the root position's AGA compensation must exclude later passes");
  assert.equal(engineKomiForPosition(passHistoryTree, "aga-territory", 7.5, knownZeroHistory, blackPassId), 8.5,
    "the position after Black's pass gets its own one-pass komi compensation");
  assert.equal(engineKomiForPosition(passHistoryTree, "aga-territory", 7.5, knownZeroHistory, whitePassId), 7.5,
    "the position after alternating Black/White passes has zero net pass-stone offset");
}
for (const n of [9,13,19]) {
  assert.equal(handicapPoints(n,0).length,0);
  assert.equal(handicapPoints(n,2).length,2);
  assert.equal(handicapPoints(n,9).length,9);
  const tree=createPlayGame({boardSize:n,rules:"japanese",komi:6.5,handicap:2});
  assert.equal(tree.nodes[0].nextColor,"W");
  assert.equal(tree.handicap,2);
  assert.equal(tree.nodes[0].board.flat().filter(x=>x==="X").length,2);
}
// Practice/setup roots may choose either player to move regardless of stone
// counts. This is intentionally separate from the standard handicap inference.
{
  const setup = emptyBoard(9);
  setup[0][0] = "X"; setup[8][8] = "X"; setup[4][4] = "O";
  const whiteToPlay = createGameTree(setup, "W");
  assert.equal(whiteToPlay.nodes.length, 1);
  assert.equal(whiteToPlay.handicap, undefined);
  assert.equal(whiteToPlay.nodes[0].nextColor, "W");
  assert.deepEqual(whiteToPlay.nodes[0].board, setup);
  const enginePosition = encodeKataGoPosition(whiteToPlay, whiteToPlay.currentId, 6.5, "japanese");
  assert.equal(enginePosition.initialToPlay, 2, "the explicit White-to-play choice must become the engine root player");
  assert.equal(enginePosition.toPlay, 2);
  assert.deepEqual(enginePosition.stones, setup.flat().map(v => v === "X" ? 1 : v === "O" ? 2 : 0));
  const setupSgf = serializePlaySgf(whiteToPlay, { rules: "japanese", komi: 6.5, handicap: 0 });
  assert.match(setupSgf, /PL\[W\]/, "SGF must preserve the explicitly selected next player");
}
const tree=createPlayGame({boardSize:9,rules:"chinese",komi:7.5,handicap:2});
appendGameTreeMove(tree,"W",[4,4],"test");
const sgf=serializePlaySgf(tree,{rules:"chinese",komi:7.5,handicap:2,blackName:"B Test",whiteName:"W Test"});
assert.match(sgf,/RU\[Chinese\]/);assert.match(sgf,/KM\[7\.5\]/);assert.match(sgf,/HA\[2\]/);assert.match(sgf,/PB\[B Test\]/);
const meta=readSgfMetadata(sgf);assert.deepEqual(meta,{boardSize:9,rules:"chinese",komi:7.5,komiKnown:true,handicap:2,handicapKnown:true,scoringHistory:{blackPrisonersBeforeRoot:0,whitePrisonersBeforeRoot:0,blackPassesBeforeRoot:0,whitePassesBeforeRoot:0,handicap:2,complete:true,source:"sgf-metadata"},blackName:"B Test",whiteName:"W Test"});
const imported=parseSgfGame(sgf);assert.equal(imported.boardSize,9);assert.equal(imported.nodes.length,2);
assert.equal(sgfNeedsRootHistoryPrompt(imported, meta), false,
  "a standard handicap setup with a declared HA count is a complete SGF starting position");
{
  const blankSgf = "(;GM[1]FF[4]SZ[9]RU[Japanese]KM[6.5];B[aa];W[bb])";
  const blankTree = parseSgfGame(blankSgf);
  assert.equal(sgfNeedsRootHistoryPrompt(blankTree, readSgfMetadata(blankSgf)), false,
    "an SGF that begins with an empty board already contains the complete pre-root history");

  const setupSgf = "(;GM[1]FF[4]SZ[9]RU[Japanese]KM[6.5]PL[W]AB[aa]AB[bb];W[cc])";
  const setupTree = parseSgfGame(setupSgf);
  const setupMeta = readSgfMetadata(setupSgf);
  assert.equal(inferScoringHistory(setupTree, setupMeta).complete, true,
    "the old inference can provide a balanced provisional history for a setup root");
  assert.equal(sgfNeedsRootHistoryPrompt(setupTree, setupMeta), true,
    "a balanced inferred history does not make a non-handicap setup into a full SGF game record");

  const mismatchHandicapSgf = "(;GM[1]FF[4]SZ[9]HA[2]KM[0.5]PL[W]AB[aa]AB[bb]AB[cc];W[dd])";
  assert.equal(sgfNeedsRootHistoryPrompt(parseSgfGame(mismatchHandicapSgf), readSgfMetadata(mismatchHandicapSgf)), true,
    "a declared handicap whose stone count does not match the SGF root still needs history reconciliation");
  const wrongTurnHandicap = "(;GM[1]FF[4]SZ[9]HA[2]PL[B]AB[aa]AB[bb];B[cc])";
  assert.equal(sgfNeedsRootHistoryPrompt(parseSgfGame(wrongTurnHandicap), readSgfMetadata(wrongTurnHandicap)), true,
    "a handicap root that explicitly says Black is next is not accepted as a standard complete handicap start");

  const handicapWithoutPl = parseSgfGame("(;GM[1]FF[4]SZ[9]HA[2]AB[aa]AB[bb];W[cc])");
  assert.equal(handicapWithoutPl.nodes[0].nextColor, "W",
    "standard handicap SGFs without an explicit PL root property start with White");
}
const missingKomiSgf = "(;GM[1]FF[4]SZ[9]RU[Japanese];B[aa])";
const missingKomiMeta = readSgfMetadata(missingKomiSgf);
assert.equal(missingKomiMeta.komiKnown, false, "an SGF without KM must not silently acquire a known komi");
const chineseHandicapNoKomi = readSgfMetadata("(;GM[1]FF[4]SZ[9]RU[Chinese]HA[2])");
assert.equal(chineseHandicapNoKomi.komi, 0.5,
  "a Chinese handicap SGF without KM uses the half-point handicap default, not even-game komi");
assert.equal(chineseHandicapNoKomi.komiKnown, false,
  "the conventional default must remain provisional when the source SGF omitted KM");
const chineseEvenNoKomi = readSgfMetadata("(;GM[1]FF[4]SZ[9]RU[Chinese])");
assert.equal(chineseEvenNoKomi.komi, 7.5, "Chinese even games retain the selected ruleset's normal komi default");
const japaneseHandicapNoKomi = readSgfMetadata("(;GM[1]FF[4]SZ[9]RU[Japanese]HA[2])");
assert.equal(japaneseHandicapNoKomi.komi, 0.5, "Japanese handicap imports use the half-point handicap default when KM is absent");
const missingKomiTree = parseSgfGame(missingKomiSgf);
// Explicit HA[0] is known historical information. Non-empty setup roots now
// receive editable one-sided-capture / no-pass / no-handicap assumptions.
{
  const zeroHandicapBlank = readSgfMetadata("(;GM[1]FF[4]SZ[9]RU[Japanese]HA[0])");
  assert.equal(zeroHandicapBlank.handicap, 0);
  assert.equal(zeroHandicapBlank.handicapKnown, true, "explicit HA[0] must preserve known zero handicap metadata");
  const blankTree = parseSgfGame("(;GM[1]FF[4]SZ[9]RU[Japanese]HA[0])");
  const blankHistory = inferScoringHistory(blankTree, zeroHandicapBlank);
  assert.deepEqual(blankHistory, { ...knownZeroHistory, source: "empty-root" });
  const nonblankSgf = "(;GM[1]FF[4]SZ[9]RU[Japanese]HA[0]AB[aa])";
  const nonblankMeta = readSgfMetadata(nonblankSgf);
  const nonblankTree = parseSgfGame(nonblankSgf);
  const nonblankHistory = inferScoringHistory(nonblankTree, nonblankMeta);
  assert.equal(nonblankHistory.handicap, 0, "HA[0] remains known for an imported nonblank setup");
  assert.equal(nonblankHistory.blackPrisonersBeforeRoot, 1, "Black-to-play with one root Black stone assumes one White stone was captured by Black");
  assert.equal(nonblankHistory.whitePrisonersBeforeRoot, 0);
  assert.equal(nonblankHistory.blackPassesBeforeRoot, 0);
  assert.equal(nonblankHistory.whitePassesBeforeRoot, 0);
  assert.equal(nonblankHistory.complete, true);
  const omittedHandicapSgf = "(;GM[1]FF[4]SZ[9]RU[Japanese]AB[aa])";
  const omittedHandicapMeta = readSgfMetadata(omittedHandicapSgf);
  assert.equal(omittedHandicapMeta.handicapKnown, false, "an omitted HA property does not assert zero handicap");
  const omittedHandicapHistory = inferScoringHistory(parseSgfGame(omittedHandicapSgf), omittedHandicapMeta);
  assert.equal(omittedHandicapHistory.handicap, 0, "a nonblank setup without HA defaults to the requested no-handicap assumption");
  assert.equal(omittedHandicapHistory.complete, true);
  assert.equal(omittedHandicapHistory.blackPrisonersBeforeRoot, 1);
  assert.equal(omittedHandicapHistory.blackPassesBeforeRoot, 0);
}
const missingKomiExport = serializePlaySgf(missingKomiTree, { ...missingKomiMeta, komiKnown: false });
assert.doesNotMatch(missingKomiExport, /KM\[/, "export must not invent KM for an imported record that omitted it");
const unknownKomiScores = scoreAllMethods(missingKomiTree, { komi: null, history: knownZeroHistory });
assert.equal(unknownKomiScores.komiKnown, false);
assert.ok(unknownKomiScores.methods.every(row => !row.available && row.reason.includes("komi is unknown")),
  "every final score must remain N/A while the game's komi is unknown");
assert.throws(() => scoreAllMethods(missingKomiTree, { komi: 6.25 }), /half-point/);
const score=scorePosition(tree,"chinese",7.5);assert.equal(score.rules,"chinese");assert.equal(score.provisional,true);assert.ok(Number.isFinite(score.lead));
// Japanese prisoner points belong to the player who made the capture.
for (const [capturer, expectedBlack, expectedWhite] of [["B",1,0],["W",0,1]]) {
  const board=emptyBoard(9), enemy=capturer==="B"?"O":"X", own=capturer==="B"?"X":"O";
  board[0][1]=own;board[1][0]=own;board[2][1]=own;board[1][1]=enemy;
  const captureTree=createGameTree(board,capturer);
  const capture=appendGameTreeMove(captureTree,capturer,[1,2],"capture test");
  assert.equal(capture.captures,1);
  const japanese=scorePosition(captureTree,"japanese",0,{ history: knownZeroHistory });
  assert.equal(japanese.blackPrisoners,expectedBlack);
  assert.equal(japanese.whitePrisoners,expectedWhite);
  assert.equal(japanese.black,japanese.blackTerritory+expectedBlack);
  assert.equal(japanese.white,japanese.whiteTerritory+expectedWhite);
  const chinese=scorePosition(captureTree,"chinese",0,{ history: knownZeroHistory });
  assert.equal(chinese.black,chinese.blackStones+chinese.blackTerritory,
    "Chinese area counts living stones plus owned empty points, not captures");
  assert.equal(chinese.white,chinese.whiteStones+chinese.whiteTerritory,
    "Chinese area does not add prisoners to either player's score");
}

// AGA territory and area must yield the same lead when the recording is
// complete: include a real capture, equal played/pass turns, and a handicap.
{
  const agaGame = createPlayGame({ boardSize: 9, rules: "aga-territory", komi: 0.5, handicap: 2 });
  const sequence = [
    ["W", [4,4]], ["B", [3,4]], ["W", [0,1]], ["B", [5,4]],
    ["W", [1,0]], ["B", [4,3]], ["W", [8,7]], ["B", [4,5]],
    ["W", null], ["B", null], ["W", null],
  ];
  let captured = 0;
  for (const [color, move] of sequence) {
    const node = appendGameTreeMove(agaGame, color, move, "AGA score parity test");
    captured += node.captures || 0;
  }
  assert.equal(captured, 1, "the test game includes one real capture");
  const history = { ...knownZeroHistory, handicap: 2 };
  const scores = scoreAllMethods(agaGame, { komi: 0.5, history, selectedRules: "aga-territory" });
  const territory = scores.methods.find(row => row.id === "aga-territory");
  const area = scores.methods.find(row => row.id === "aga-area");
  assert.equal(territory.available, true);
  assert.equal(area.available, true);
  assert.equal(territory.lead, area.lead,
    "AGA territory and area lead must match when captures, passes, final White pass and handicap are recorded");
  assert.equal(territory.capturedBlack, 1, "Black receives the White stone captured on the active path");
  assert.equal(territory.passStonesBlack, 2, "two White passes transfer two stones to Black");
  assert.equal(territory.passStonesWhite, 1, "one Black pass transfers one stone to White");
  assert.equal(area.passStonesIncluded, false, "AGA area tracks but does not separately add passed stones");
  assert.equal(area.whiteHandicapBonus, 1, "AGA area awards N−1 points for two handicap stones");
  assert.equal(territory.whiteHandicapBonus, 0, "AGA territory has no additional handicap area bonus");
  const chinese = scores.methods.find(row => row.id === "chinese");
  const japanese = scores.methods.find(row => row.id === "japanese");
  assert.equal(chinese.whiteHandicapBonus, 2, "Chinese area applies KataGo's N-stone handicap bonus");
  assert.equal(japanese.whiteHandicapBonus, 0, "Japanese territory has no extra handicap compensation");
}

// KataGo ownership is white-positive / black-negative. Only uniformly
// opponent-owned whole groups are removed; neutral groups are not guessed dead.
{
  const board = emptyBoard(9);
  board[4][4] = "X"; // a single black stone with four liberties
  board[4][5] = "O"; // a living white stone with several liberties
  const ownership = new Float32Array(81).fill(0.0);
  ownership[4 * 9 + 4] = 0.96;  // white owns the intersection occupied by black
  ownership[4 * 9 + 5] = 0.96;  // white owns its own stone
  const groups = classifyDeadStoneGroups(board, ownership);
  assert.equal(groups.deadBlack, 1);
  assert.equal(groups.deadWhite, 0);
  assert.equal(groups.deadGroups.length, 1);
  assert.equal(groups.deadGroups[0].color, "X");
  const editedTree = createGameTree(board, "B");
  const japanese = scorePosition(editedTree, "japanese", 0, { ownership, history: knownZeroHistory });
  assert.equal(japanese.deadBlack, 1);
  assert.equal(japanese.whitePrisoners, 1, "a likely dead black stone is credited to White as a provisional prisoner");
  assert.equal(japanese.ownershipBased, true);

  const uncertainBoard = emptyBoard(9);
  uncertainBoard[0][0] = "X"; uncertainBoard[0][1] = "X"; uncertainBoard[0][2] = "O";
  const uncertain = classifyDeadStoneGroups(uncertainBoard, new Float32Array(81).fill(0));
  assert.equal(uncertain.deadBlack, 0, "uncertain ownership must not declare a group dead");
  assert.ok(uncertain.unresolvedGroups.some(group => group.color === "X"), "a low-liberty ambiguous black group remains unresolved");
  assert.throws(() => classifyDeadStoneGroups(board, new Float32Array(80)), /must contain 81/);
  const invalid = new Float32Array(81); invalid[0] = 1.2;
  assert.throws(() => classifyDeadStoneGroups(board, invalid), /Invalid ownership value/);
}

assert.deepEqual(candidateHeatmap([{loc:0,visits:10},{loc:8,visits:5}],9).map(x=>x.weight),[1,.5]);
assert.throws(()=>handicapPoints(19,1),/one-stone handicap/);

// Board editor actions replace directly, capture opposing groups in atari, and
// reject suicide without mutating the caller's original root board.
{
  const blank = emptyBoard(9);
  const blackAdded = editBoardIntersection(blank, 4, 4, "cycle");
  assert.equal(blackAdded.board[4][4], "X");
  assert.equal(blank[4][4], ".", "board editor must not mutate the old tree node");
  const whiteAdded = editBoardIntersection(blackAdded.board, 4, 4, "cycle");
  assert.equal(whiteAdded.board[4][4], "O");
  const cleared = editBoardIntersection(whiteAdded.board, 4, 4, "cycle");
  assert.equal(cleared.board[4][4], ".");
  assert.equal(editBoardIntersection(blank, 0, 0, "white").board[0][0], "O");
  assert.equal(editBoardIntersection(blank, 0, 0, "black").board[0][0], "X");
  assert.equal(editBoardIntersection(blackAdded.board, 4, 4, "delete").board[4][4], ".");

  const captureBoard = emptyBoard(9);
  captureBoard[4][4] = "X";
  captureBoard[3][4] = "O"; captureBoard[5][4] = "O"; captureBoard[4][3] = "O";
  const capture = editBoardIntersection(captureBoard, 4, 5, "white");
  assert.equal(capture.board[4][4], ".", "last-liberty placement removes the opposing group");
  assert.equal(capture.capturedBlack, 1);
  assert.equal(capture.capturedWhite, 0);

  const suicideBoard = emptyBoard(9);
  suicideBoard[3][4] = "O"; suicideBoard[5][4] = "O"; suicideBoard[4][3] = "O"; suicideBoard[4][5] = "O";
  assert.throws(() => editBoardIntersection(suicideBoard, 4, 4, "black"), /suicide/);
  assert.throws(() => editBoardIntersection(blank, 9, 0, "black"), /outside the board/);
}

// Ownership-assisted area and conservative dead-group estimation use actual
// per-intersection white-perspective KataGo values, not candidate visits/win rate.
{
  const board = emptyBoard(9);
  board[4][4] = "X"; board[4][5] = "X";
  const ownership = new Float32Array(81);
  ownership[4 * 9 + 4] = 0.96; ownership[4 * 9 + 5] = 0.91;
  const classified = classifyDeadStoneGroups(board, ownership);
  assert.equal(classified.deadBlack, 2);
  assert.equal(classified.deadWhite, 0);
  assert.equal(classified.deadGroups.length, 1);
  const territoryTree = createGameTree(board, "B");
  const japanese = scorePosition(territoryTree, "japanese", 0, { ownership, history: knownZeroHistory });
  assert.equal(japanese.blackStones, 0, "high-confidence dead black stones are removed from the scoring board");
  assert.equal(japanese.whitePrisoners, 2, "dead black stones are counted as white prisoners under Japanese scoring");
  assert.equal(japanese.deadBlack, 2);
  assert.equal(japanese.ownershipBased, true);
  assert.equal(japanese.provisional, true);

  const uncertainBoard = emptyBoard(9);
  uncertainBoard[4][4] = "X";
  for (const [r, c] of [[3,4],[5,4],[4,3]]) uncertainBoard[r][c] = "O";
  const uncertainMap = new Float32Array(81); // ownership around zero is ambiguous
  const unresolvedTree = createGameTree(uncertainBoard, "B");
  const uncertain = scorePosition(unresolvedTree, "chinese", 7.5, { ownership: uncertainMap, history: knownZeroHistory });
  assert.equal(uncertain.deadBlack, 0, "uncertain groups are never automatically removed");
  assert.equal(uncertain.blackStones, 1, "uncertain stones stay on the board");
  assert.ok(uncertain.unresolvedGroups.some(group => group.color === "X"), "uncertain one-liberty group remains explicitly unresolved");
  assert.throws(() => classifyDeadStoneGroups(board, new Float32Array(80)), /81 intersections/);
  const invalid = new Float32Array(81); invalid[0] = 2;
  assert.throws(() => scorePosition(territoryTree, "japanese", 6.5, { ownership: invalid, history: knownZeroHistory }), /Invalid ownership value/);
}
console.log("play-core tests passed");


// Four methods are calculated independently. Area counts living stones and
// territory; Japanese territory adds captured prisoners; AGA territory also
// adds pass stones, including its required final White pass when Black passed last.
{
  const game = createPlayGame({ boardSize: 9, rules: "aga-territory", komi: 0, handicap: 0 });
  const blackPass = appendGameTreeMove(game, "B", null, "test");
  const whitePass = appendGameTreeMove(game, "W", null, "test");
  assert.equal(endgameOfferState(game, "aga-territory").ready, true);
  assert.equal(endgameOfferState(game, "aga-territory").requiresAgaWhitePass, false,
    "White's pass is already last when the sequence is Black then White");
  const passScore = scoreAllMethods(game, { komi: 0 });
  const agaTerritory = passScore.methods.find(row => row.id === "aga-territory");
  const japaneseTerritory = passScore.methods.find(row => row.id === "japanese");
  assert.equal(agaTerritory.passStonesBlack, 1, "White's pass gives Black one pass stone");
  assert.equal(agaTerritory.passStonesWhite, 1, "Black's pass gives White one pass stone");
  assert.equal(agaTerritory.pathPassesBlack, 1);
  assert.equal(agaTerritory.pathPassesWhite, 1);
  assert.equal(agaTerritory.recordedCapturesBlack, 0);
  assert.equal(agaTerritory.historicalPrisonersBlack, 0);
  assert.equal(japaneseTerritory.passStonesIncluded, false, "Japanese counting does not add pass stones");
  const agaArea = passScore.methods.find(row => row.id === "aga-area");
  assert.equal(agaArea.passStonesTracked, true, "AGA area keeps pass stones visible even though they do not affect area totals");
  assert.equal(agaArea.passStonesBlack, 1);
  assert.equal(agaArea.passStonesWhite, 1);

  // If Black passes last, AGA requires a final White pass. The estimate can
  // project it without mutating the actual SGF game tree.
  const blackLast = createPlayGame({ boardSize: 9, rules: "aga-territory", komi: 0, handicap: 0 });
  appendGameTreeMove(blackLast, "B", null, "test");
  appendGameTreeMove(blackLast, "W", null, "test");
  // Add a normal move to reset consecutive passes, then a two-pass ending with Black.
  appendGameTreeMove(blackLast, "B", [4, 4], "test");
  appendGameTreeMove(blackLast, "W", null, "test");
  appendGameTreeMove(blackLast, "B", null, "test");
  const state = endgameOfferState(blackLast, "aga-territory");
  assert.equal(state.requiresAgaWhitePass, true);
  const beforeCount = blackLast.nodes.length;
  const projection = scoreAllMethods(blackLast, { komi: 0, finalizeAga: true });
  assert.equal(blackLast.nodes.length, beforeCount, "projected final pass must not mutate the game tree");
  assert.equal(projection.history.projectedAgaFinalWhitePass, true);
  assert.equal(projection.history.blackPassStones, 3, "the final White pass is credited to Black");
  const japaneseGameProjection = scoreAllMethods(blackLast, { komi: 0, finalizeAga: true, selectedRules: "japanese" });
  assert.equal(japaneseGameProjection.history.projectedAgaFinalWhitePass, true,
    "the all-rules comparison projects AGA's required final White pass even if the selected game uses Japanese rules");
  assert.equal(japaneseGameProjection.methods.find(row => row.id === "aga-territory").passStonesBlack, 3);

  // The AGA dispute procedure waits for two further passes after a resumed
  // position. Three passes are not a second offer; four leave every stone on
  // the board for counting and do not add a third/final White pass.
  const dispute = createPlayGame({ boardSize: 9, rules: "aga-territory", komi: 0 });
  appendGameTreeMove(dispute, "B", null, "test");
  appendGameTreeMove(dispute, "W", null, "test");
  assert.equal(endgameOfferState(dispute, "aga-territory").ready, true);
  // The UI marks the final node of the first pass pair when the players choose
  // Continue. The resumed dispute may contain moves or further passes before
  // its later two-pass ending.
  const disputeResumeNode = dispute.nodes.find(node => node.id === dispute.currentId);
  disputeResumeNode.agaDisputeResumed = true;
  assert.equal(disputeResumeNode.nextColor, "B", "in a normal even game, Black is the opponent of White's last pass");
  appendGameTreeMove(dispute, "B", [4, 4], "resumed dispute");
  appendGameTreeMove(dispute, "W", null, "resumed dispute");
  assert.equal(endgameOfferState(dispute, "aga-territory").ready, false, "do not offer after only the first pass in the resumed phase");
  appendGameTreeMove(dispute, "B", null, "resumed dispute");
  const fourPassState = endgameOfferState(dispute, "aga-territory");
  assert.equal(fourPassState.ready, true);
  assert.equal(fourPassState.agaDisputeFinal, true, "two further passes end the dispute even with a move between pass pairs");
  assert.equal(fourPassState.agaFourPassesUnresolved, true);
  assert.equal(fourPassState.canResume, false);
  assert.equal(fourPassState.requiresAgaWhitePass, true, "Rule 11 requires White to make the final move when Black passed last");

  // Imported AGA records that already include Rule 11's final White pass end
  // W-B-W. The active path therefore has three consecutive passes, not two,
  // but it still represents a completed scoring offer and needs no new pass.
  const finalWhitePassTree = createPlayGame({ boardSize: 9, rules: "aga-area", komi: 7.5, firstToMove: "W" });
  appendGameTreeMove(finalWhitePassTree, "W", null, "first pass");
  appendGameTreeMove(finalWhitePassTree, "B", null, "second pass");
  appendGameTreeMove(finalWhitePassTree, "W", null, "Rule 11 final White pass");
  const finalWhiteState = endgameOfferState(finalWhitePassTree, "aga-area");
  assert.equal(finalWhiteState.ready, true, "an imported W-B-W record must still offer scoring");
  assert.equal(finalWhiteState.recordedAgaFinalWhitePass, true);
  assert.equal(finalWhiteState.requiresAgaWhitePass, false, "do not append a duplicate final White pass");
  assert.equal(finalWhiteState.agaDisputeFinal, false, "the first two-pass offer is not a resumed-dispute ending");
  const finalWhiteRoundTrip = parseSgfGame(serializePlaySgf(finalWhitePassTree, { rules: "aga-area", komi: 7.5, scoringHistory: knownZeroHistory }));
  assert.equal(endgameOfferState(finalWhiteRoundTrip, "aga-area").ready, true,
    "the three-pass Rule 11 ending remains recognized after SGF round trip");

  const disputedSgf = serializePlaySgf(dispute, { rules: "aga-territory", komi: 0, scoringHistory: knownZeroHistory });
  const disputedRoundTrip = parseSgfGame(disputedSgf);
  assert.equal(endgameOfferState(disputedRoundTrip, "aga-territory").agaDisputeFinal, true,
    "the resumed-dispute marker survives SGF export/import");

  // If White is the first player in the imported/setup position, the first
  // consecutive-pass pair can be White then Black. AGA Rule 10 still resumes
  // with Black, and that mid-tree PL override must survive an SGF round trip.
  const whiteStartedAga = createPlayGame({ boardSize: 9, rules: "aga-area", komi: 7.5, firstToMove: "W" });
  appendGameTreeMove(whiteStartedAga, "W", null, "first pass");
  appendGameTreeMove(whiteStartedAga, "B", null, "second pass");
  const whiteStartedResumeNode = whiteStartedAga.nodes.find(node => node.id === whiteStartedAga.currentId);
  assert.equal(whiteStartedResumeNode.nextColor, "W", "Rule 10 gives the move to the opponent of the last passer, here White");
  whiteStartedResumeNode.agaDisputeResumed = true;
  appendGameTreeMove(whiteStartedAga, "W", [4, 4], "AGA dispute resumes with White");
  const whiteStartedSgf = serializePlaySgf(whiteStartedAga, { rules: "aga-area", komi: 7.5, scoringHistory: knownZeroHistory });
  assert.match(whiteStartedSgf, /XAD\[1\]PL\[W\]/, "SGF explicitly stores the opponent of the last passer after AGA dispute resumption");
  const whiteStartedRoundTrip = parseSgfGame(whiteStartedSgf);
  const importedResumeNode = whiteStartedRoundTrip.nodes.find(node => node.agaDisputeResumed);
  assert.equal(importedResumeNode.nextColor, "W", "move-level PL restores AGA's Rule 10 next player after import");
  assert.equal(whiteStartedRoundTrip.nodes.find(node => node.id === whiteStartedRoundTrip.currentId).color, "W");

  // A foreign SGF may not contain our XAD extension. Two prior passes followed
  // by resumed play and a later pass pair still give enough path evidence.
  const importedDispute = createPlayGame({ boardSize: 9, rules: "aga-area", komi: 0 });
  for (const move of [["B", null], ["W", null], ["B", [4, 4]], ["W", null], ["B", null]])
    appendGameTreeMove(importedDispute, move[0], move[1], "external SGF");
  assert.equal(endgameOfferState(importedDispute, "aga-area").agaDisputeFinal, true,
    "an external SGF's resumed pass-pair sequence is recognized without XAD");

  const unresumedFourPasses = createPlayGame({ boardSize: 9, rules: "aga-area", komi: 0 });
  for (const color of ["B", "W"]) appendGameTreeMove(unresumedFourPasses, color, null, "four pass test");
  unresumedFourPasses.nodes.find(node => node.id === unresumedFourPasses.currentId).agaDisputeResumed = true;
  for (const color of ["B", "W"]) appendGameTreeMove(unresumedFourPasses, color, null, "four pass test");
  assert.equal(endgameOfferState(unresumedFourPasses, "aga-area").agaDisputeFinal, true,
    "four uninterrupted passes after the user elects to resume resolve the dispute");
  const disputeBoard = emptyBoard(9); disputeBoard[4][4] = "X";
  const disputeTree = createGameTree(disputeBoard, "B");
  disputeTree.metadata = { rules: "aga-territory" };
  appendGameTreeMove(disputeTree, "B", null, "test");
  appendGameTreeMove(disputeTree, "W", null, "test");
  appendGameTreeMove(disputeTree, "B", null, "test");
  appendGameTreeMove(disputeTree, "W", null, "test");
  // A map that would otherwise mark the black stone as dead must not remove it
  // or turn it into a prisoner after AGA's resumed-dispute ending.
  const disputeOwnership = new Float32Array(81); disputeOwnership[4 * 9 + 4] = 0.98;
  const disputeScores = scoreAllMethods(disputeTree, { komi: 0, ownership: disputeOwnership, history: knownZeroHistory });
  assert.equal(disputeScores.agaFourPassesUnresolved, true);
  assert.equal(disputeScores.deadBlack, 1, "the ownership model can still flag a likely-dead group for review");
  assert.equal(disputeScores.agaDeadBlackRemoved, 0, "AGA resumed-dispute result retains the flagged stone");
  assert.equal(disputeScores.methods.find(row => row.id === "aga-territory").capturedWhite, 0);
  assert.equal(disputeScores.area.blackStones, 1, "the board stone remains counted as an area stone");
  // The same pass pattern in a Japanese/Chinese game must not be treated as an
  // AGA Rule 10 dispute merely because the comparison table includes AGA rows.
  disputeTree.metadata.rules = "japanese";
  const nonAgaComparison = scoreAllMethods(disputeTree, { komi: 0, ownership: disputeOwnership, history: knownZeroHistory });
  assert.equal(nonAgaComparison.agaDisputeFinal, false, "AGA dispute adjudication applies only when the selected game uses AGA rules");
  assert.equal(nonAgaComparison.agaDeadBlackRemoved, 1, "the hypothetical AGA row must not silently override non-AGA dead-stone estimates");

  // A handicap AGA dispute can end after the resumed pair with Black passing last.
  // Rule 11 still requires White's final pass, including in this dispute path.
  const handicapDispute = createPlayGame({ boardSize: 9, rules: "aga-area", komi: 0.5, handicap: 2 });
  for (const color of ["W", "B"]) appendGameTreeMove(handicapDispute, color, null, "initial pass pair");
  const handicapResumeNode = handicapDispute.nodes.find(node => node.id === handicapDispute.currentId);
  handicapResumeNode.agaDisputeResumed = true;
  assert.equal(handicapResumeNode.nextColor, "W", "the opponent of Black's last pass resumes a handicap game");
  appendGameTreeMove(handicapDispute, "W", [4, 4], "dispute cleanup move");
  appendGameTreeMove(handicapDispute, "B", [4, 5], "dispute cleanup move");
  for (const color of ["W", "B"]) appendGameTreeMove(handicapDispute, color, null, "resolved dispute pair");
  const handicapDisputeState = endgameOfferState(handicapDispute, "aga-area");
  assert.equal(handicapDisputeState.agaDisputeFinal, true);
  assert.equal(handicapDisputeState.requiresAgaWhitePass, true, "Rule 11 applies after the resumed-dispute ending too");
  const beforeHandicapFinal = handicapDispute.nodes.length;
  const handicapDisputeScores = scoreAllMethods(handicapDispute, { komi: 0.5, history: inferScoringHistory(handicapDispute), finalizeAga: true });
  assert.equal(handicapDispute.nodes.length, beforeHandicapFinal, "the AGA final pass is projected until the user confirms scoring");
  assert.equal(handicapDisputeScores.history.projectedAgaFinalWhitePass, true);
  const agaTerritoryDisputeRow = handicapDisputeScores.methods.find(row => row.id === "aga-territory");
  const agaAreaDisputeRow = handicapDisputeScores.methods.find(row => row.id === "aga-area");
  assert.equal(agaTerritoryDisputeRow.passStonesBlack, 3);
  assert.equal(agaTerritoryDisputeRow.passStonesWhite, 2);
  assert.equal(agaTerritoryDisputeRow.lead, agaAreaDisputeRow.lead, "AGA area and territory methods yield the same lead when the Rule 11 pass and handicap compensation are applied");
  appendGameTreeMove(handicapDispute, "W", null, "procedural Rule 11 final pass");
  const afterFinalPass = endgameOfferState(handicapDispute, "aga-area");
  assert.equal(afterFinalPass.agaDisputeFinal, true, "a recorded Rule 11 White pass must preserve the already-resolved AGA dispute state");
  assert.equal(afterFinalPass.recordedAgaFinalWhitePass, true);
  const afterFinalPassScores = scoreAllMethods(handicapDispute, { komi: 0.5, history: inferScoringHistory(handicapDispute), selectedRules: "aga-area" });
  assert.equal(afterFinalPassScores.agaDeadBlackRemoved, 0, "the final White pass must not make the AGA dispute ending forget that all remaining stones are alive");
  handicapDispute.nodes.find(node => node.id === handicapDispute.currentId).agaGameFinalized = true;
  const finalizedSgf = serializePlaySgf(handicapDispute, { rules: "aga-area", komi: 0.5, handicap: 2 });
  assert.match(finalizedSgf, /XAF\[1\]/, "accepted AGA scoring is stored on the finalized branch node");
  const finalizedRoundTrip = parseSgfGame(finalizedSgf);
  assert.equal(finalizedRoundTrip.nodes.find(node => node.id === finalizedRoundTrip.currentId).agaGameFinalized, true,
    "the game-finalized marker survives SGF export/import");
  assert.equal(endgameOfferState(finalizedRoundTrip, "aga-area").canResume, false,
    "an accepted AGA score offer cannot be resumed as another move on the same branch");

  // KataGo receives rules and komi, but cannot receive its own historical pass
  // stone/prisoner ledger. The app converts only the missing history into komi.
  const engineLedger = createPlayGame({ boardSize: 9, rules: "aga-territory", komi: 7.5 });
  appendGameTreeMove(engineLedger, "B", null, "test");
  appendGameTreeMove(engineLedger, "W", null, "test");
  const engineHistory = { ...knownZeroHistory, blackPrisonersBeforeRoot: 3, whitePrisonersBeforeRoot: 1,
    blackPassesBeforeRoot: 4, whitePassesBeforeRoot: 2 };
  assert.equal(engineKomiForPosition(engineLedger, "aga-territory", 7.5, engineHistory), 7.5 - 2 + (4 - 2) + (1 - 1),
    "engine komi includes pre-root net prisoners plus known pass-stone balance on and before the active path");
  assert.equal(engineKomiForPosition(engineLedger, "japanese", 6.5, engineHistory), 4.5,
    "Japanese engine komi offsets only the pre-root net prisoners");
  assert.equal(engineKomiForPosition(engineLedger, "chinese", 7.5, engineHistory), 7.5,
    "area scoring has no prisoner/pass-stone history adjustment");
  assert.equal(engineKomiForPosition(engineLedger, "aga-area", 0.5, engineHistory), 0.5,
    "AGA area records pass stones but does not add them to the area score");

  // Captures and passes are counted on the active variation only. Undoing to
  // an earlier point and playing another branch must not retain abandoned facts.
  const branch = createPlayGame({ boardSize: 9, rules: "aga-territory", komi: 0, handicap: 0 });
  const b1 = appendGameTreeMove(branch, "B", null, "branch A");
  const w1 = appendGameTreeMove(branch, "W", null, "branch A");
  const pathA = countActivePathHistory(branch);
  assert.deepEqual([pathA.blackPasses, pathA.whitePasses], [1, 1]);
  branch.currentId = b1.id;
  appendGameTreeMove(branch, "W", [4, 4], "branch B");
  const pathB = countActivePathHistory(branch);
  assert.deepEqual([pathB.blackPasses, pathB.whitePasses], [1, 0]);

  // A nonblank photo/import root receives editable default assumptions. With
  // one Black stone and White to play, alternation already balances the root.
  const setup = emptyBoard(9); setup[4][4] = "X";
  const importedPosition = createGameTree(setup, "W");
  const unknown = inferScoringHistory(importedPosition);
  assert.equal(unknown.complete, true);
  assert.deepEqual(unknown, { blackPrisonersBeforeRoot: 0, whitePrisonersBeforeRoot: 0,
    blackPassesBeforeRoot: 0, whitePassesBeforeRoot: 0, handicap: 0, complete: true,
    source: "nonblank-default-assumption" });
  const assumedCapturesBoard = emptyBoard(9);
  assumedCapturesBoard[0][0] = "X"; assumedCapturesBoard[0][1] = "X";
  assumedCapturesBoard[0][2] = "X"; assumedCapturesBoard[8][8] = "O";
  const assumedCaptures = defaultScoringHistory(createGameTree(assumedCapturesBoard, "B"));
  assert.equal(assumedCaptures.blackPrisonersBeforeRoot, 2, "Black stones exceed White by two with Black to play, so assume Black captured two");
  assert.equal(assumedCaptures.whitePrisonersBeforeRoot, 0);
  assert.equal(assumedCaptures.handicap, 0);
  assert.equal(assumedCaptures.blackPassesBeforeRoot + assumedCaptures.whitePassesBeforeRoot, 0);
  const whiteCapturesBoard = emptyBoard(9);
  whiteCapturesBoard[0][0] = "X";
  whiteCapturesBoard[0][1] = "O"; whiteCapturesBoard[0][2] = "O"; whiteCapturesBoard[0][3] = "O";
  const whiteCaptures = defaultScoringHistory(createGameTree(whiteCapturesBoard, "W"));
  assert.equal(whiteCaptures.whitePrisonersBeforeRoot, 3,
    "with White to play, the Black-move lead is subtracted before attributing the remaining imbalance to White captures");
  assert.equal(whiteCaptures.blackPrisonersBeforeRoot, 0);
  const supplied = { blackPrisonersBeforeRoot: 2, whitePrisonersBeforeRoot: 1,
    blackPassesBeforeRoot: 3, whitePassesBeforeRoot: 4, handicap: 0, complete: true };
  const unknownKomiScores = scoreAllMethods(importedPosition, { komi: null, history: supplied, selectedRules: "japanese" });
  assert.equal(unknownKomiScores.komiKnown, false);
  assert.equal(unknownKomiScores.area.black, unknownKomiScores.area.blackStones + unknownKomiScores.area.blackTerritory,
    "area/territory estimates remain visible even when the final komi is unknown");
  assert.ok(unknownKomiScores.methods.every(row => !row.available && /komi is unknown/.test(row.reason)),
    "all final totals remain N/A until an unknown komi is supplied");
  const unknownKomiChinese = unknownKomiScores.methods.find(row => row.id === "chinese");
  assert.equal(unknownKomiChinese.countAvailable, true, "independent area counts remain calculable without komi");
  assert.ok(Number.isInteger(unknownKomiChinese.blackBeforeKomi) && Number.isInteger(unknownKomiChinese.whiteBeforeKomi),
    "the score breakdown retains the area subtotals while the final komi-adjusted totals are N/A");
  assert.equal(unknownKomiChinese.komi, null, "unknown komi remains null, not a displayed zero");
  const missingKomiSgf = "(;GM[1]FF[4]SZ[9]RU[Japanese];B[aa])";
  assert.equal(readSgfMetadata(missingKomiSgf).komiKnown, false,
    "an SGF with no KM property must not silently treat a default as the game's known komi");
  const missingKomiTree = parseSgfGame(missingKomiSgf);
  const omittedKomiExport = serializePlaySgf(missingKomiTree, { ...readSgfMetadata(missingKomiSgf), komiKnown: false });
  assert.doesNotMatch(omittedKomiExport, /KM\[/, "export preserves unknown komi instead of writing a guessed default");
  const assumedScores = scoreAllMethods(importedPosition, { komi: 6.5, history: unknown });
  assert.equal(assumedScores.methods.every(row => row.available), true,
    "non-empty roots can produce all four provisional estimates from the displayed defaults");
  const knownCapturesAndPassesUnknownHandicap = scoreAllMethods(importedPosition, {
    komi: 6.5, history: { ...supplied, handicap: null },
  });
  assert.equal(knownCapturesAndPassesUnknownHandicap.methods.find(row => row.id === "japanese").available, true,
    "Japanese territory does not need a handicap bonus if its actual komi is known");
  assert.equal(knownCapturesAndPassesUnknownHandicap.methods.find(row => row.id === "aga-territory").available, true,
    "AGA territory does not need an area handicap bonus if its actual komi and pass/prisoner history are known");
  assert.equal(knownCapturesAndPassesUnknownHandicap.methods.find(row => row.id === "chinese").available, false,
    "Chinese area needs the number of handicap stones for its N-point compensation");
  assert.equal(knownCapturesAndPassesUnknownHandicap.methods.find(row => row.id === "aga-area").available, false,
    "AGA area needs the number of handicap stones for its N-1 compensation");
  assert.ok(Number.isInteger(knownCapturesAndPassesUnknownHandicap.methods.find(row => row.id === "chinese").blackBeforeKomi),
    "the Chinese area subtotal remains available to inspect when the handicap bonus is unknown");
  const calculated = scoreAllMethods(importedPosition, { komi: 6.5, history: supplied });
  assert.equal(calculated.methods.every(row => row.available), true);
  assert.equal(calculated.history.blackPrisoners, 2);
  assert.equal(calculated.history.whitePrisoners, 1);
  assert.equal(calculated.history.blackPassStones, 4, "White's pre-root passes give Black pass stones");
  assert.equal(calculated.history.whitePassStones, 3, "Black's pre-root passes give White pass stones");

  const sgfWithHistory = serializePlaySgf(importedPosition, {
    rules: "aga-territory", komi: 0.5, handicap: 0,
    scoringHistory: { ...supplied },
  });
  assert.match(sgfWithHistory, /RU\[AGA Territory\]/);
  assert.match(sgfWithHistory, /XCB\[2\].*XCW\[1\].*XBP\[3\].*XWP\[4\].*XH\[0\]/);
  const roundTrip = readSgfMetadata(sgfWithHistory);
  assert.equal(roundTrip.rules, "aga-territory");
  assert.deepEqual(roundTrip.scoringHistory, { ...supplied, source: "sgf-metadata" });

  const explicitlyUnknownHistory = {
    ...supplied,
    blackPrisonersBeforeRoot: null,
    unknownFields: ["blackPrisonersBeforeRoot"],
  };
  const unknownHistorySgf = serializePlaySgf(importedPosition, {
    rules: "japanese", komi: 6.5, komiKnown: false, scoringHistory: explicitlyUnknownHistory,
  });
  assert.match(unknownHistorySgf, /XUNK\[blackPrisonersBeforeRoot\]/,
    "the SGF records a field deliberately reset to unknown");
  assert.match(unknownHistorySgf, /XKU\[1\]/,
    "the SGF records explicitly unknown komi separately from a legacy omitted KM");
  const unknownRoundTripMeta = readSgfMetadata(unknownHistorySgf);
  assert.equal(unknownRoundTripMeta.komiKnown, false);
  assert.equal(unknownRoundTripMeta.komiExplicitlyUnknown, true);
  const unknownRoundTripHistory = inferScoringHistory(parseSgfGame(unknownHistorySgf), unknownRoundTripMeta);
  assert.equal(unknownRoundTripHistory.blackPrisonersBeforeRoot, null);
  assert.equal(unknownRoundTripHistory.whitePrisonersBeforeRoot, 1);
  assert.deepEqual(unknownRoundTripHistory.unknownFields, ["blackPrisonersBeforeRoot"]);

}

// Handicap defaults when no KM value is present: AGA/Japanese territory uses
// 0.5; Chinese keeps its standard 7.5 and KataGo applies its N bonus.
{
  assert.equal(readSgfMetadata("(;GM[1]FF[4]SZ[9]RU[AGA Territory]HA[4])").komi, 0.5);
  assert.equal(readSgfMetadata("(;GM[1]FF[4]SZ[9]RU[AGA Area]HA[4])").komi, 0.5);
  assert.equal(readSgfMetadata("(;GM[1]FF[4]SZ[9]RU[Japanese]HA[4])").komi, 0.5);
  assert.equal(readSgfMetadata("(;GM[1]FF[4]SZ[9]RU[Chinese]HA[4])").komi, 0.5,
    "Chinese handicap setup defaults to the half-point tiebreaker; the N bonus is separately supplied by the rules preset");
  const withHaZero = readSgfMetadata("(;GM[1]FF[4]SZ[9]HA[0]XCB[2])");
  assert.equal(withHaZero.scoringHistory.handicap, 0, "an explicit SGF HA[0] is known rather than unknown");
}
