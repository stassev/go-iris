// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import {
  appendGameTreeMove, createGameTree, gameTreeChoices, gameTreePath,
  gameTreeSummary, getGameTreeNode, navigateGameTree, otherColor,
  parseSgfGame,
} from "./lib/go-game.mjs";
import { encodeKataGoPosition } from "./lib/browser-katago.mjs";

export { appendGameTreeMove, createGameTree, gameTreeChoices, gameTreePath,
  gameTreeSummary, getGameTreeNode, navigateGameTree, otherColor,
  parseSgfGame, encodeKataGoPosition };

export function emptyBoard(size) {
  const n = Number(size);
  if (![9, 13, 19].includes(n)) throw new Error("Board size must be 9, 13 or 19.");
  return Array.from({ length: n }, () => Array(n).fill("."));
}

/**
 * Apply one manual board-editor action to a setup position. Direct colour tools
 * replace the clicked intersection; adjacent opposing groups with no liberties
 * are removed as captures. Suicide is rejected. This is an edit to the root
 * setup (not a historical move), so callers decide how to reset game metadata.
 */
export function editBoardIntersection(board, row, col, mode = "cycle") {
  if (!Array.isArray(board) || ![9, 13, 19].includes(board.length) ||
      board.some(line => !Array.isArray(line) || line.length !== board.length || line.some(v => ![".", "X", "O"].includes(v))))
    throw new Error("Board editing needs a valid square Go board.");
  const n = board.length;
  if (!Number.isInteger(row) || !Number.isInteger(col) || row < 0 || col < 0 || row >= n || col >= n)
    throw new Error("Board edit intersection is outside the board.");
  if (!["cycle", "white", "black", "delete"].includes(mode))
    throw new Error(`Unknown board-edit mode: ${String(mode)}.`);

  const next = board.map(line => [...line]);
  const before = next[row][col];
  const target = mode === "cycle" ? (before === "." ? "X" : before === "X" ? "O" : ".")
    : mode === "white" ? "O" : mode === "black" ? "X" : ".";
  if (target === before) return { board: next, changed: false, capturedBlack: 0, capturedWhite: 0 };
  next[row][col] = target;

  const groupAt = (startRow, startCol) => {
    const color = next[startRow][startCol], seen = new Set(), liberties = new Set(), points = [];
    const stack = [[startRow, startCol]];
    while (stack.length) {
      const [r, c] = stack.pop(), index = r * n + c;
      if (seen.has(index)) continue;
      seen.add(index); points.push([r, c]);
      for (const [nr, nc] of [[r - 1, c], [r + 1, c], [r, c - 1], [r, c + 1]]) {
        if (nr < 0 || nr >= n || nc < 0 || nc >= n) continue;
        const adjacent = next[nr][nc], key = nr * n + nc;
        if (adjacent === ".") liberties.add(key);
        else if (adjacent === color && !seen.has(key)) stack.push([nr, nc]);
      }
    }
    return { color, points, liberties };
  };

  let capturedBlack = 0, capturedWhite = 0;
  if (target !== ".") {
    const opponent = target === "X" ? "O" : "X", checked = new Set();
    for (const [nr, nc] of [[row - 1, col], [row + 1, col], [row, col - 1], [row, col + 1]]) {
      if (nr < 0 || nr >= n || nc < 0 || nc >= n || next[nr][nc] !== opponent) continue;
      const group = groupAt(nr, nc), key = group.points.map(([r, c]) => r * n + c).sort((a,b) => a-b).join(",");
      if (checked.has(key)) continue;
      checked.add(key);
      if (group.liberties.size === 0) {
        for (const [r, c] of group.points) next[r][c] = ".";
        if (opponent === "X") capturedBlack += group.points.length;
        else capturedWhite += group.points.length;
      }
    }
    const ownGroup = groupAt(row, col);
    if (ownGroup.liberties.size === 0)
      throw new Error("That placement would be suicide: the new stone group would have no liberties.");
  }

  // A valid Go setup must not contain unrelated zero-liberty groups either.
  const seen = new Set();
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    const color = next[r][c], index = r * n + c;
    if (color === "." || seen.has(index)) continue;
    const group = groupAt(r, c);
    for (const [gr, gc] of group.points) seen.add(gr * n + gc);
    if (group.liberties.size === 0)
      throw new Error("That edit would leave a connected stone group with no liberties. The board was not changed.");
  }
  return { board: next, changed: true, capturedBlack, capturedWhite };
}

export function handicapPoints(size, count) {
  const n = Number(size), h = Number(count);
  if (![9, 13, 19].includes(n) || !Number.isInteger(h) || h < 0 || h > 9) throw new Error("Invalid board size or handicap count.");
  if (h === 0) return [];
  if (h === 1) throw new Error("A one-stone handicap is not standard; use an even komi game or at least two handicap stones.");
  const edge = n === 9 ? 2 : 3, far = n - 1 - edge, mid = Math.floor(n / 2);
  const ordered = [[far, edge], [edge, far], [edge, edge], [far, far], [mid, mid],
    [mid, edge], [mid, far], [edge, mid], [far, mid]];
  return ordered.slice(0, h).map(([r, c]) => [r, c]);
}

export function createPlayGame({ boardSize = 19, rules = "japanese", komi = 6.5, handicap = 0, firstToMove = "B" } = {}) {
  const n = Number(boardSize), count = Number(handicap);
  if (!["japanese", "chinese", "aga-territory", "aga-area"].includes(rules)) throw new Error("Choose Japanese, Chinese, AGA Territory or AGA Area rules.");
  const board = emptyBoard(n);
  for (const [r, c] of handicapPoints(n, count)) board[r][c] = "X";
  const next = count >= 2 ? "W" : firstToMove;
  const tree = createGameTree(board, next);
  tree.handicap = count;
  tree.metadata = { rules, komi: Number(komi), komiKnown: true, handicap: count, handicapKnown: true, blackName: "Black", whiteName: "White" };
  tree.metadata.scoringHistory = {
    blackPrisonersBeforeRoot: 0, whitePrisonersBeforeRoot: 0,
    blackPassesBeforeRoot: 0, whitePassesBeforeRoot: 0,
    handicap: count, complete: true, source: "new-game",
  };
  return tree;
}

export function readSgfMetadata(source) {
  const root = String(source).match(/^\s*\(\s*;([\s\S]*?)(?=;|\))/)?.[1] || "";
  const get = key => {
    const m = root.match(new RegExp(`${key}\\[((?:\\\\.|[^\\]])*)\\]`));
    return m ? m[1].replace(/\\([\\\]])/g, "$1") : "";
  };
  const rulesRaw = get("RU").toLowerCase();
  const haRaw = get("HA");
  const kmRaw = get("KM");
  const kmParsed = Number(kmRaw);
  const komiKnown = kmRaw !== "" && Number.isFinite(kmParsed) && Math.abs(kmParsed) <= 100 && Number.isInteger(kmParsed * 2);
  const handicap = haRaw === "" ? 0 : Number(haRaw);
  const readCount = key => get(key) === "" ? null : Number(get(key));
  const unknownHistoryFields = get("XUNK").split(",").map(value => value.trim()).filter(Boolean);
  const unknownSet = new Set(unknownHistoryFields);
  const historyValues = {
    blackPrisonersBeforeRoot: unknownSet.has("blackPrisonersBeforeRoot") ? null : readCount("XCB"),
    whitePrisonersBeforeRoot: unknownSet.has("whitePrisonersBeforeRoot") ? null : readCount("XCW"),
    blackPassesBeforeRoot: unknownSet.has("blackPassesBeforeRoot") ? null : readCount("XBP"),
    whitePassesBeforeRoot: unknownSet.has("whitePassesBeforeRoot") ? null : readCount("XWP"),
    handicap: unknownSet.has("handicap") ? null : (readCount("XH") ?? (haRaw !== "" ? handicap : (handicap >= 2 ? handicap : null))),
  };
  const hasHistoryTag = ["XCB", "XCW", "XBP", "XWP", "XH", "XUNK"].some(key => get(key) !== "");
  return {
    boardSize: Number(get("SZ") || 19),
    rules: rulesRaw.includes("aga") ? (rulesRaw.includes("area") ? "aga-area" : "aga-territory")
      : rulesRaw.includes("chinese") ? "chinese" : "japanese",
    komi: komiKnown ? kmParsed
      : handicap >= 2 ? 0.5
        : (rulesRaw.includes("chinese") || rulesRaw.includes("aga") ? 7.5 : 6.5),
    komiKnown,
    ...(get("XKU") === "1" ? { komiExplicitlyUnknown: true } : {}),
    handicap,
    handicapKnown: haRaw !== "" && Number.isInteger(handicap) && handicap >= 0 && handicap <= 9,
    scoringHistory: hasHistoryTag ? { ...historyValues,
      ...(unknownHistoryFields.length ? { unknownFields: unknownHistoryFields } : {}),
      complete: Object.values(historyValues).every(value => value !== null && Number.isInteger(value) && value >= 0), source: "sgf-metadata" } : null,
    blackName: get("PB") || "Black",
    whiteName: get("PW") || "White",
  };
}

function sgfEscape(value) { return String(value ?? "").replace(/\\/g, "\\\\").replace(/\]/g, "\\]").replace(/\r?\n/g, "\\n"); }
function coord([r, c]) { return String.fromCharCode(97 + c, 97 + r); }
function setupProps(board) {
  const black = [], white = [];
  board.forEach((row, r) => row.forEach((v, c) => { if (v === "X") black.push(coord([r, c])); else if (v === "O") white.push(coord([r, c])); }));
  return `${black.length ? `AB${black.map(p => `[${p}]`).join("")}` : ""}${white.length ? `AW${white.map(p => `[${p}]`).join("")}` : ""}`;
}
function moveNode(node) {
  const p = node.move === null ? "" : coord(node.move);
  // XAD is a private-but-valid SGF extension marking that the players resumed
  // after an AGA two-pass scoring offer to resolve a disputed position. It lets
  // the later two-pass ending survive export/import, including when a move was
  // played between the two pairs of passes.
  const agaDispute = node.agaDisputeResumed ? `XAD[1]PL[${node.nextColor || "B"}]` : "";
  const agaFinalized = node.agaGameFinalized ? "XAF[1]" : "";
  return `;${node.color}[${p}]${node.comment ? `C[${sgfEscape(node.comment)}]` : ""}${agaDispute}${agaFinalized}`;
}
export function serializePlaySgf(tree, metadata = tree.metadata || {}, { currentPathOnly = false } = {}) {
  if (!tree?.nodes?.length) throw new Error("There is no game to export.");
  const root = getGameTreeNode(tree, tree.rootId), map = new Map(tree.nodes.map(node => [node.id, node]));
  const n = Number(tree.boardSize), rules = ({
    japanese: "Japanese", chinese: "Chinese", "aga-territory": "AGA Territory", "aga-area": "AGA Area",
  })[metadata.rules] || "Japanese";
  const km = Number(metadata.komi ?? 6.5);
  if (!Number.isFinite(km)) throw new Error("Komi must be numeric.");
  const komiProp = metadata.komiKnown === false ? "" : `KM[${km}]`;
  const komiUnknownProp = metadata.komiKnown === false ? "XKU[1]" : "";
  const history = metadata.scoringHistory || tree.metadata?.scoringHistory || null;
  const historyFields = [
    ["XCB", "blackPrisonersBeforeRoot"], ["XCW", "whitePrisonersBeforeRoot"],
    ["XBP", "blackPassesBeforeRoot"], ["XWP", "whitePassesBeforeRoot"], ["XH", "handicap"],
  ];
  const historyProps = history ? historyFields
    .filter(([, field]) => Number.isInteger(history[field]) && history[field] >= 0)
    .map(([tag, field]) => `${tag}[${history[field]}]`).join("") : "";
  const unknownFields = history ? [...new Set([
    ...(Array.isArray(history.unknownFields) ? history.unknownFields : []),
    ...historyFields.map(([, field]) => field).filter(field => history[field] === null),
  ])].filter(field => historyFields.some(([, candidate]) => candidate === field)) : [];
  const unknownHistoryProp = unknownFields.length ? `XUNK[${unknownFields.join(",")}]` : "";
  const props = `GM[1]FF[4]CA[UTF-8]AP[Go-Board-Fellow-NN:Play]SZ[${n}]${komiProp}${komiUnknownProp}RU[${rules}]PB[${sgfEscape(metadata.blackName || "Black")}]PW[${sgfEscape(metadata.whiteName || "White")}]${tree.handicap ? `HA[${tree.handicap}]` : ""}PL[${root.nextColor}]${historyProps}${unknownHistoryProp}${setupProps(root.board)}`;
  if (currentPathOnly) return `(;${props}${gameTreePath(tree).map(moveNode).join("")})`;
  const children = parent => {
    const rows = parent.children.map(id => map.get(id)).filter(Boolean);
    if (!rows.length) return "";
    if (rows.length === 1) return moveNode(rows[0]) + children(rows[0]);
    return rows.map(node => `(${moveNode(node)}${children(node)})`).join("");
  };
  return `(;${props}${children(root)})`;
}

function validateOwnershipMap(ownership, size) {
  if (ownership == null) return null;
  const expected = size * size;
  if (typeof ownership.length !== "number" || ownership.length !== expected)
    throw new Error(`KataGo ownership map must contain ${expected} intersections.`);
  const values = new Float32Array(expected);
  for (let i = 0; i < expected; i++) {
    const value = Number(ownership[i]);
    if (!Number.isFinite(value) || value < -1.001 || value > 1.001)
      throw new Error(`Invalid ownership value at intersection ${i}.`);
    values[i] = Math.max(-1, Math.min(1, value));
  }
  return values;
}

/**
 * Conservatively infer dead groups from KataGo's tree-averaged ownership map.
 * Values are white-perspective in [-1,1]. A group is removed only if at least
 * 80% of its stones are strongly owned by the opponent and its mean opposing
 * ownership is >= 0.82. Ambiguous/seki-like groups remain on the board.
 */
export function classifyDeadStoneGroups(board, ownership, {
  deadGroupThreshold = 0.82, deadStoneFraction = 0.8, strongPointThreshold = 0.7,
} = {}) {
  if (!Array.isArray(board) || ![9, 13, 19].includes(board.length) ||
      board.some(row => !Array.isArray(row) || row.length !== board.length || row.some(v => ![".", "X", "O"].includes(v))))
    throw new Error("Dead-stone estimation needs a valid square Go board.");
  const n = board.length, values = validateOwnershipMap(ownership, n);
  if (!values) throw new Error("A KataGo ownership map is required for automatic dead-stone estimation.");
  const seen = new Set(), deadPoints = new Set(), groups = [], unresolved = [];
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    const color = board[r][c], first = r * n + c;
    if (color === "." || seen.has(first)) continue;
    const stack = [[r, c]], points = [], boundaryLiberties = new Set();
    let opposingSum = 0, stronglyOpposed = 0;
    while (stack.length) {
      const [rr, cc] = stack.pop(), index = rr * n + cc;
      if (seen.has(index)) continue;
      seen.add(index); points.push(index);
      const whiteOwnership = values[index];
      const opponentOwnership = color === "X" ? whiteOwnership : -whiteOwnership;
      opposingSum += opponentOwnership;
      if (opponentOwnership >= strongPointThreshold) stronglyOpposed++;
      for (const [nr, nc] of [[rr - 1, cc], [rr + 1, cc], [rr, cc - 1], [rr, cc + 1]]) {
        if (nr < 0 || nr >= n || nc < 0 || nc >= n) continue;
        const adjacent = board[nr][nc], key = nr * n + nc;
        if (adjacent === ".") boundaryLiberties.add(key);
        else if (adjacent === color && !seen.has(key)) stack.push([nr, nc]);
      }
    }
    const meanOpponentOwnership = opposingSum / points.length;
    const stronglyOpposedFraction = stronglyOpposed / points.length;
    const group = {
      color, points, size: points.length, liberties: boundaryLiberties.size,
      meanOpponentOwnership, stronglyOpposedFraction,
    };
    if (meanOpponentOwnership >= deadGroupThreshold && stronglyOpposedFraction >= deadStoneFraction) {
      groups.push(group);
      for (const index of points) deadPoints.add(index);
    } else if (meanOpponentOwnership > 0.35 || boundaryLiberties.size <= 2) {
      // Do not automatically declare ambiguous groups dead. This includes many
      // seki-like and unsettled positions, which require move/history adjudication.
      unresolved.push(group);
    }
  }
  return {
    deadPoints, deadGroups: groups, unresolvedGroups: unresolved,
    deadBlack: groups.filter(group => group.color === "X").reduce((sum, group) => sum + group.size, 0),
    deadWhite: groups.filter(group => group.color === "O").reduce((sum, group) => sum + group.size, 0),
  };
}

/**
 * Provisional rules-aware score. With a KataGo ownership map, empty intersections
 * are assigned by the model's expected owner (weak values remain neutral), and
 * only high-confidence whole groups are removed as likely dead stones. Without a
 * map, this preserves the previous board-boundary estimate.
 */
/**
 * Build the suggested history for a non-empty setup root. This is explicitly
 * an assumption, not a claim that the earlier game is known: assume Black
 * started, no passes, no handicap, and that only one color captured stones.
 * Alternation determines the move-count difference from the color to play.
 */
export function defaultScoringHistory(tree) {
  const root = getGameTreeNode(tree, tree?.rootId);
  if (!root?.board) throw new Error("A game-tree root is required to estimate starting history.");
  const black = root.board.flat().filter(cell => cell === "X").length;
  const white = root.board.flat().filter(cell => cell === "O").length;
  const turnsBalance = root.nextColor === "W" ? 1 : 0; // Black moves minus White moves.
  const captureBalance = black - white - turnsBalance;
  return {
    blackPrisonersBeforeRoot: Math.max(0, captureBalance),
    whitePrisonersBeforeRoot: Math.max(0, -captureBalance),
    blackPassesBeforeRoot: 0,
    whitePassesBeforeRoot: 0,
    handicap: 0,
    complete: true,
    source: "default-starting-position-assumptions",
  };
}

/**
 * Infer a complete suggested history for the root position, then overlay
 * explicit SGF/application history where supplied. A blank root implies zero
 * captures/passes. A non-empty setup defaults to the best one-sided-capture
 * explanation of the stone-count imbalance, with zero passes and no handicap
 * unless an explicit handicap value is available. All such non-empty-root
 * values are assumptions that the History dialog can reset or edit.
 */
export function inferScoringHistory(tree, metadata = tree?.metadata || {}) {
  const root = getGameTreeNode(tree, tree.rootId), board = root.board;
  const supplied = metadata.scoringHistory || tree.metadata?.scoringHistory;
  const valid = value => Number.isInteger(value) && value >= 0;
  const black = board.flat().filter(cell => cell === "X").length;
  const white = board.flat().filter(cell => cell === "O").length;
  const empty = black === 0 && white === 0;
  // `HA` omitted from an SGF is not enough to infer a formal handicap in a
  // historical root. In this app's default assumptions, omitted HA means 0.
  const treeHandicapKnown = valid(tree.handicap) && tree.handicap <= 9;
  const metadataHandicapKnown = metadata.handicapKnown === true ||
    (metadata.handicapKnown === undefined && valid(metadata.handicap) && metadata.handicap <= 9);
  const declaredRaw = treeHandicapKnown ? tree.handicap : metadataHandicapKnown ? metadata.handicap : null;
  const declaredHandicap = valid(declaredRaw) && declaredRaw <= 9 ? declaredRaw : null;
  const validHandicapSetup = declaredHandicap >= 2 && black === declaredHandicap && white === 0;
  const turnsBalance = root.nextColor === "W" ? 1 : 0;
  const captureBalance = black - white - turnsBalance;

  const inferred = empty || validHandicapSetup
    ? {
        blackPrisonersBeforeRoot: 0, whitePrisonersBeforeRoot: 0,
        blackPassesBeforeRoot: 0, whitePassesBeforeRoot: 0,
        handicap: validHandicapSetup ? declaredHandicap : (empty ? (declaredHandicap ?? 0) : declaredHandicap),
        source: empty ? "empty-root" : "handicap-root",
      }
    : {
        blackPrisonersBeforeRoot: Math.max(0, captureBalance),
        whitePrisonersBeforeRoot: Math.max(0, -captureBalance),
        blackPassesBeforeRoot: 0,
        whitePassesBeforeRoot: 0,
        handicap: declaredHandicap ?? 0,
        source: "nonblank-default-assumption",
      };

  const fields = ["blackPrisonersBeforeRoot", "whitePrisonersBeforeRoot",
    "blackPassesBeforeRoot", "whitePassesBeforeRoot", "handicap"];
  const explicitUnknown = new Set(Array.isArray(supplied?.unknownFields) ? supplied.unknownFields : []);
  const merged = {};
  for (const key of fields) {
    const value = supplied?.[key];
    merged[key] = explicitUnknown.has(key) ? null
      : valid(value) && (key !== "handicap" || value <= 9) ? value : inferred[key];
  }
  const unknownFields = fields.filter(key => merged[key] === null);
  return {
    ...merged,
    ...(unknownFields.length ? { unknownFields } : {}),
    complete: fields.every(key => valid(merged[key])),
    source: supplied?.source || inferred.source,
  };
}

/**
 * An SGF whose root contains an arbitrary setup diagram does not contain the
 * move history from an initially empty board, even if the app can calculate a
 * numerically balanced default capture count for that diagram. Ask the user to
 * confirm or replace those assumptions. A standard handicap root is the one
 * exception: HA plus exactly that many Black setup stones and no White setup
 * stones is a complete Go starting position.
 */
export function sgfNeedsRootHistoryPrompt(tree, metadata = tree?.metadata || {}) {
  if (!tree?.nodes?.length) return false;
  const root = getGameTreeNode(tree, tree.rootId);
  if (!root?.board) return false;
  const black = root.board.flat().filter(cell => cell === "X").length;
  const white = root.board.flat().filter(cell => cell === "O").length;
  if (black === 0 && white === 0) return false;

  const validHandicap = value => Number.isInteger(value) && value >= 2 && value <= 9;
  const declaredHandicap = metadata.handicapKnown === true
    ? metadata.handicap
    : (Number.isInteger(tree.handicap) ? tree.handicap : metadata.scoringHistory?.handicap);
  return !(validHandicap(declaredHandicap) && black === declaredHandicap && white === 0 && root.nextColor === "W");
}

/**
 * Count captures and passes only along the selected root-to-current branch.
 * Alternate SGF branches are never merged into the active game's score.
 */
export function countActivePathHistory(tree, nodeId = tree?.currentId) {
  const history = { blackCaptures: 0, whiteCaptures: 0, blackPasses: 0, whitePasses: 0 };
  for (const move of gameTreePath(tree, nodeId)) {
    if (move.move === null || move.pass) {
      if (move.color === "B") history.blackPasses++;
      else if (move.color === "W") history.whitePasses++;
    } else if (move.color === "B") history.blackCaptures += Number(move.captures || 0);
    else if (move.color === "W") history.whiteCaptures += Number(move.captures || 0);
  }
  return history;
}

/**
 * Convert known history that is absent from KataGo's replayed root-to-current
 * branch into an equivalent White-komi offset. KataGo replays captures on the
 * active branch itself; only pre-root prisoners need an offset. KataGo has no
 * pass-stone rule, so AGA-territory pass exchanges (both pre-root and on the
 * active branch) must be represented by komi. Area scoring ignores prisoners
 * and pass stones, so Chinese and AGA-area positions need no history offset.
 */
export function engineKomiForPosition(tree, rules, komi, history = null, nodeId = tree?.currentId) {
  const base = Number(komi);
  if (!Number.isFinite(base)) throw new Error("Komi must be a finite number.");
  const baseline = history || inferScoringHistory(tree);
  const path = countActivePathHistory(tree, nodeId);
  const valid = value => Number.isInteger(value) && value >= 0;
  let offset = 0;
  if (rules === "japanese" || rules === "aga-territory") {
    if (valid(baseline.blackPrisonersBeforeRoot) && valid(baseline.whitePrisonersBeforeRoot))
      offset += baseline.whitePrisonersBeforeRoot - baseline.blackPrisonersBeforeRoot;
  }
  if (rules === "aga-territory") {
    // Current-path passes are replayed as moves by KataGo, but their prisoner
    // exchange is not part of KataGo's scoring model.
    offset += path.blackPasses - path.whitePasses;
    if (valid(baseline.blackPassesBeforeRoot) && valid(baseline.whitePassesBeforeRoot))
      offset += baseline.blackPassesBeforeRoot - baseline.whitePassesBeforeRoot;
  }
  return base + offset;
}

export function endgameOfferState(tree, rules = "japanese") {
  const node = getGameTreeNode(tree), path = gameTreePath(tree);
  const passes = Number(node.consecutivePasses || 0);
  const isAga = rules === "aga-territory" || rules === "aga-area";
  // The app writes XAD onto the pass node when players explicitly resume after
  // the first two-pass offer. A later pair ends that resumed dispute even when
  // a move was played between the pairs. Also recognize common external SGFs
  // with four uninterrupted passes, where no app-specific marker exists.
  const lastMove = path.at(-1);
  // AGA Rule 11 may append a procedural White pass after a final pair that
  // ended with Black. In that case the active path ends W-B-W (three passes),
  // while the actual dispute-ending pair is the first two of those moves.
  const hasRecordedFinalWhitePass = isAga && passes >= 3 &&
    path.at(-1)?.color === "W" && (path.at(-1)?.pass || path.at(-1)?.move === null) &&
    path.at(-2)?.color === "B" && (path.at(-2)?.pass || path.at(-2)?.move === null) &&
    path.at(-3)?.color === "W" && (path.at(-3)?.pass || path.at(-3)?.move === null);
  const finalPairStart = Math.max(0, path.length - (hasRecordedFinalWhitePass ? 3 : 2));
  const hasPriorResumeMarker = path.some((move, index) => index < finalPairStart && move.agaDisputeResumed);
  let priorPairThenPlay = false, sawPassPair = false, run = 0;
  for (const move of path) {
    if (move.pass || move.move === null) {
      run++;
      if (run >= 2) sawPassPair = true;
    } else {
      if (sawPassPair) priorPairThenPlay = true;
      run = 0;
    }
  }
  const consecutivePairReady = passes >= 2 && passes % 2 === 0 && path.length >= 2;
  // AGA Rule 11 can make a completed game end W-B-W: the first two moves
  // are the pair of passes and White's third pass is the required final move.
  const ready = consecutivePairReady || hasRecordedFinalWhitePass;
  const hasDisputeEndingEvidence = passes >= 4 || hasPriorResumeMarker || priorPairThenPlay;
  const agaDisputeFinal = isAga && hasDisputeEndingEvidence &&
    (consecutivePairReady || hasRecordedFinalWhitePass);
  return {
    ready,
    isAga,
    agaDisputeFinal,
    // Keep the old property for callers from earlier 2.1.11 previews.
    agaFourPassesUnresolved: agaDisputeFinal,
    canResume: !agaDisputeFinal && !node.agaGameFinalized,
    gameFinalized: Boolean(node.agaGameFinalized),
    requiresAgaWhitePass: isAga && consecutivePairReady && lastMove?.color === "B",
    lastPassColor: lastMove?.color || null,
    consecutivePasses: passes,
    recordedAgaFinalWhitePass: hasRecordedFinalWhitePass,
  };
}

/**
 * Estimate all four requested scoring systems from one conservative ownership
 * adjudication. `history` fields describe the history before the SGF/setup root;
 * null means unknown, not zero. That distinction is important for photo and
 * mid-game imports.
 */
export function scoreAllMethods(tree, { komi = 6.5, ownership = null, history = null, finalizeAga = false,
  selectedRules = tree?.metadata?.rules || "japanese" } = {}) {
  const node = getGameTreeNode(tree), sourceBoard = node.board, n = sourceBoard.length;
  // null/blank is deliberately different from 0 komi: imported mid-game
  // positions can have a usable provisional engine komi but no known game komi.
  const komiInputKnown = komi !== null && komi !== undefined && String(komi).trim() !== "";
  const komiValue = komiInputKnown ? Number(komi) : 0;
  const komiKnown = komiInputKnown && Number.isFinite(komiValue) && Math.abs(komiValue) <= 100 && Number.isInteger(komiValue * 2);
  if (komiInputKnown && !komiKnown) throw new Error("Komi must be a half-point value between -100 and 100.");
  const values = validateOwnershipMap(ownership, n);
  // The AGA Rule 10 all-stones-alive dispute result applies only when the
  // selected game itself is being played under AGA procedure. The comparison
  // rows may still show hypothetical AGA scores in Japanese/Chinese games.
  const isSelectedAga = selectedRules === "aga-area" || selectedRules === "aga-territory";
  const endgame = isSelectedAga ? endgameOfferState(tree, selectedRules) : { agaDisputeFinal: false };
  // Rule 11's final White pass is projected for the AGA comparison rows even
  // when the selected game's rules are Japanese or Chinese.
  const agaComparisonEndgame = endgameOfferState(tree, "aga-territory");
  const dead = values ? classifyDeadStoneGroups(sourceBoard, values) : {
    deadPoints: new Set(), deadGroups: [], unresolvedGroups: [], deadBlack: 0, deadWhite: 0,
  };
  // Ordinary Japanese/Chinese comparisons assume the high-confidence dead
  // groups have been agreed and removed. Under AGA Rule 10, after a resumed
  // dispute a subsequent two-pass ending deems all remaining stones alive. Keep two
  // independent count boards so that the AGA rows do not change the hypothetical
  // Japanese/Chinese counts (and vice versa).
  const retainAllStonesForAgaDispute = endgame.agaDisputeFinal;
  const standardBoard = sourceBoard.map(row => [...row]);
  for (const index of dead.deadPoints) standardBoard[Math.floor(index / n)][index % n] = ".";
  const agaBoard = retainAllStonesForAgaDispute ? sourceBoard : standardBoard;
  const measureBoard = board => {
    const seen = new Set(); let blackTerritory = 0, whiteTerritory = 0, dame = 0;
    let blackStones = 0, whiteStones = 0, confidentOwnership = 0, ownershipSamples = 0;
    const territoryThreshold = 0.20;
    for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
      const index = r * n + c, v = board[r][c];
      if (v === "X") blackStones++; else if (v === "O") whiteStones++;
      if (v !== ".") continue;
      if (values) {
        const owner = values[index];
        ownershipSamples++; if (Math.abs(owner) >= 0.5) confidentOwnership++;
        if (owner <= -territoryThreshold) blackTerritory++;
        else if (owner >= territoryThreshold) whiteTerritory++;
        else dame++;
        continue;
      }
      if (seen.has(index)) continue;
      const stack = [[r, c]], region = [], borders = new Set();
      while (stack.length) {
        const [rr, cc] = stack.pop(), key = rr * n + cc;
        if (seen.has(key)) continue;
        seen.add(key); region.push(key);
        for (const [nr, nc] of [[rr - 1, cc], [rr + 1, cc], [rr, cc - 1], [rr, cc + 1]]) {
          if (nr < 0 || nr >= n || nc < 0 || nc >= n) continue;
          const cell = board[nr][nc];
          if (cell === ".") stack.push([nr, nc]); else borders.add(cell);
        }
      }
      if (borders.size === 1 && borders.has("X")) blackTerritory += region.length;
      else if (borders.size === 1 && borders.has("O")) whiteTerritory += region.length;
      else dame += region.length;
    }
    return { blackStones, whiteStones, blackTerritory, whiteTerritory, dame,
      black: blackStones + blackTerritory, white: whiteStones + whiteTerritory,
      confidentOwnership, ownershipSamples };
  };
  const standard = measureBoard(standardBoard);
  const aga = measureBoard(agaBoard);
  // In a resolved AGA dispute, those stones stay on the board and
  // are not converted into prisoners. Japanese/Chinese rows retain their own
  // estimated-dead adjudication and prisoner counts.
  const baseline = history || inferScoringHistory(tree);
  const validCount = value => Number.isInteger(value) && value >= 0;
  const capturesKnown = validCount(baseline.blackPrisonersBeforeRoot) && validCount(baseline.whitePrisonersBeforeRoot);
  const passesKnown = validCount(baseline.blackPassesBeforeRoot) && validCount(baseline.whitePassesBeforeRoot);
  const handicapKnown = validCount(baseline.handicap);
  const path = countActivePathHistory(tree);
  const blackPrisonersStandard = capturesKnown ? baseline.blackPrisonersBeforeRoot + path.blackCaptures + dead.deadWhite : null;
  const whitePrisonersStandard = capturesKnown ? baseline.whitePrisonersBeforeRoot + path.whiteCaptures + dead.deadBlack : null;
  const blackPrisonersAga = capturesKnown ? baseline.blackPrisonersBeforeRoot + path.blackCaptures + (retainAllStonesForAgaDispute ? 0 : dead.deadWhite) : null;
  const whitePrisonersAga = capturesKnown ? baseline.whitePrisonersBeforeRoot + path.whiteCaptures + (retainAllStonesForAgaDispute ? 0 : dead.deadBlack) : null;
  const projectedAgaFinalWhitePass = Boolean(finalizeAga && agaComparisonEndgame.requiresAgaWhitePass);
  const blackPassStones = passesKnown ? baseline.whitePassesBeforeRoot + path.whitePasses + (projectedAgaFinalWhitePass ? 1 : 0) : null;
  const whitePassStones = passesKnown ? baseline.blackPassesBeforeRoot + path.blackPasses : null;
  const handicap = handicapKnown ? baseline.handicap : null;

  const makeRow = (id, label, kind, bonus, extra) => {
    const reasons = [
      extra.available ? "" : extra.reason,
      extra.scoreAvailable === false ? extra.scoreReason : "",
      komiKnown ? "" : "Game komi is unknown; enter the komi to calculate a final score.",
    ].filter(Boolean);
    const available = reasons.length === 0;
    const blackBeforeKomi = extra.available ? extra.black : null;
    const whiteBeforeKomi = extra.available ? extra.white : null;
    const black = available ? blackBeforeKomi : null;
    const white = available ? whiteBeforeKomi + komiValue + bonus : null;
    return {
      id, label, kind, available, reason: reasons.join(" "),
      // Keep the independently-known count breakdown visible even when the
      // final result is N/A because komi, handicap, or pre-root history is
      // unknown. The UI must never turn an unknown input into an apparent zero.
      countAvailable: Boolean(extra.available),
      blackBeforeKomi, whiteBeforeKomi,
      black, white, lead: available ? white - black : null,
      komi: komiKnown ? komiValue : null, komiKnown,
      whiteHandicapBonus: Number.isFinite(bonus) ? bonus : null,
      ...extra.components,
    };
  };
  const methods = [
    makeRow("chinese", "Chinese · area", "area", handicapKnown ? handicap : null, {
      available: true,
      scoreAvailable: handicapKnown,
      scoreReason: "Unknown handicap count at the imported starting position; Chinese N-stone handicap compensation is unavailable.",
      black: standard.black, white: standard.white,
      components: { blackStones: standard.blackStones, whiteStones: standard.whiteStones, blackTerritory: standard.blackTerritory, whiteTerritory: standard.whiteTerritory, dame: standard.dame,
        capturedBlack: null, capturedWhite: null, passStonesBlack: null, passStonesWhite: null,
        recordedCapturesBlack: path.blackCaptures, recordedCapturesWhite: path.whiteCaptures,
        estimatedDeadBlack: dead.deadBlack, estimatedDeadWhite: dead.deadWhite,
        historicalPrisonersBlack: baseline.blackPrisonersBeforeRoot, historicalPrisonersWhite: baseline.whitePrisonersBeforeRoot,
        historicalPassesBlack: baseline.blackPassesBeforeRoot, historicalPassesWhite: baseline.whitePassesBeforeRoot,
        pathPassesBlack: path.blackPasses, pathPassesWhite: path.whitePasses,
        prisonersIncluded: false, passStonesIncluded: false, passStonesTracked: false, handicapBonusRule: "N", handicapKnown, handicapRequired: true },
    }),
    makeRow("japanese", "Japanese · territory", "territory", 0, {
      available: capturesKnown,
      reason: capturesKnown ? "" : "Captured-stone totals before this imported/setup position are unknown.",
      black: standard.blackTerritory + blackPrisonersStandard, white: standard.whiteTerritory + whitePrisonersStandard,
      components: { blackStones: standard.blackStones, whiteStones: standard.whiteStones, blackTerritory: standard.blackTerritory, whiteTerritory: standard.whiteTerritory, dame: standard.dame,
        capturedBlack: blackPrisonersStandard, capturedWhite: whitePrisonersStandard,
        passStonesBlack: 0, passStonesWhite: 0,
        recordedCapturesBlack: path.blackCaptures, recordedCapturesWhite: path.whiteCaptures,
        estimatedDeadBlack: dead.deadBlack, estimatedDeadWhite: dead.deadWhite,
        historicalPrisonersBlack: baseline.blackPrisonersBeforeRoot, historicalPrisonersWhite: baseline.whitePrisonersBeforeRoot,
        historicalPassesBlack: baseline.blackPassesBeforeRoot, historicalPassesWhite: baseline.whitePassesBeforeRoot,
        pathPassesBlack: path.blackPasses, pathPassesWhite: path.whitePasses,
        prisonersIncluded: true, passStonesIncluded: false, handicapBonusRule: "0", handicapKnown, handicapRequired: false },
    }),
    makeRow("aga-territory", "AGA · territory", "territory", 0, {
      available: capturesKnown && passesKnown,
      reason: !capturesKnown ? "Captured-stone totals before this imported/setup position are unknown."
        : !passesKnown ? "Pass totals before this imported/setup position are unknown." : "",
      black: aga.blackTerritory + blackPrisonersAga + blackPassStones,
      white: aga.whiteTerritory + whitePrisonersAga + whitePassStones,
      components: { blackStones: aga.blackStones, whiteStones: aga.whiteStones, blackTerritory: aga.blackTerritory, whiteTerritory: aga.whiteTerritory, dame: aga.dame,
        capturedBlack: blackPrisonersAga, capturedWhite: whitePrisonersAga,
        passStonesBlack: blackPassStones, passStonesWhite: whitePassStones,
        recordedCapturesBlack: path.blackCaptures, recordedCapturesWhite: path.whiteCaptures,
        estimatedDeadBlack: retainAllStonesForAgaDispute ? 0 : dead.deadBlack,
        estimatedDeadWhite: retainAllStonesForAgaDispute ? 0 : dead.deadWhite,
        historicalPrisonersBlack: baseline.blackPrisonersBeforeRoot, historicalPrisonersWhite: baseline.whitePrisonersBeforeRoot,
        historicalPassesBlack: baseline.blackPassesBeforeRoot, historicalPassesWhite: baseline.whitePassesBeforeRoot,
        pathPassesBlack: path.blackPasses, pathPassesWhite: path.whitePasses,
        prisonersIncluded: true, passStonesIncluded: true, handicapBonusRule: "0", handicapKnown, handicapRequired: false },
    }),
    makeRow("aga-area", "AGA · area", "area", handicapKnown ? Math.max(0, handicap - 1) : null, {
      available: true,
      scoreAvailable: handicapKnown,
      scoreReason: "Unknown handicap count at the imported starting position; AGA N−1 area compensation is unavailable.",
      black: aga.black, white: aga.white,
      components: { blackStones: aga.blackStones, whiteStones: aga.whiteStones, blackTerritory: aga.blackTerritory, whiteTerritory: aga.whiteTerritory, dame: aga.dame,
        capturedBlack: null, capturedWhite: null, passStonesBlack: blackPassStones, passStonesWhite: whitePassStones,
        recordedCapturesBlack: path.blackCaptures, recordedCapturesWhite: path.whiteCaptures,
        estimatedDeadBlack: retainAllStonesForAgaDispute ? 0 : dead.deadBlack,
        estimatedDeadWhite: retainAllStonesForAgaDispute ? 0 : dead.deadWhite,
        historicalPrisonersBlack: baseline.blackPrisonersBeforeRoot, historicalPrisonersWhite: baseline.whitePrisonersBeforeRoot,
        historicalPassesBlack: baseline.blackPassesBeforeRoot, historicalPassesWhite: baseline.whitePassesBeforeRoot,
        pathPassesBlack: path.blackPasses, pathPassesWhite: path.whitePasses,
        prisonersIncluded: false, passStonesIncluded: false, passStonesTracked: true, handicapBonusRule: "N-1", handicapKnown, handicapRequired: true },
    }),
  ];
  const displayed = retainAllStonesForAgaDispute ? aga : standard;
  const ownershipConfidence = displayed.ownershipSamples ? displayed.confidentOwnership / displayed.ownershipSamples : null;
  return {
    komi: komiValue, komiKnown, methods,
    area: { blackStones: displayed.blackStones, whiteStones: displayed.whiteStones,
      blackTerritory: displayed.blackTerritory, whiteTerritory: displayed.whiteTerritory,
      black: displayed.black, white: displayed.white, dame: displayed.dame },
    history: { ...baseline, capturesKnown, passesKnown, handicapKnown, ...path,
      blackPrisoners: blackPrisonersAga, whitePrisoners: whitePrisonersAga,
      blackPassStones, whitePassStones, projectedAgaFinalWhitePass,
      agaFourPassesUnresolved: retainAllStonesForAgaDispute,
      agaDisputeFinal: retainAllStonesForAgaDispute },
    provisional: true, ownershipBased: Boolean(values),
    deadGroups: dead.deadGroups, unresolvedGroups: dead.unresolvedGroups,
    deadBlack: dead.deadBlack, deadWhite: dead.deadWhite,
    deadBlackRemoved: dead.deadBlack, deadWhiteRemoved: dead.deadWhite,
    agaDeadBlackRemoved: retainAllStonesForAgaDispute ? 0 : dead.deadBlack,
    agaDeadWhiteRemoved: retainAllStonesForAgaDispute ? 0 : dead.deadWhite,
    agaFourPassesUnresolved: retainAllStonesForAgaDispute,
    agaDisputeFinal: retainAllStonesForAgaDispute, ownershipConfidence,
  };
}

/** Backwards-compatible selected-rules view; the UI uses scoreAllMethods. */
export function scorePosition(tree, rules = "japanese", komi = 6.5, { ownership = null, history = null, finalizeAga = false } = {}) {
  if (!["japanese", "chinese", "aga-territory", "aga-area"].includes(rules))
    throw new Error("Scoring rules must be Japanese, Chinese, AGA Territory or AGA Area.");
  const all = scoreAllMethods(tree, { komi, ownership, history, finalizeAga, selectedRules: rules });
  const row = all.methods.find(method => method.id === rules);
  if (!row?.available) throw new Error(row?.reason || `The ${rules} score cannot be calculated from the available history.`);
  return {
    rules, black: row.black, white: row.white, lead: row.lead,
    blackStones: all.area.blackStones, whiteStones: all.area.whiteStones,
    blackTerritory: all.area.blackTerritory, whiteTerritory: all.area.whiteTerritory, dame: all.area.dame,
    blackPrisoners: row.capturedBlack, whitePrisoners: row.capturedWhite,
    blackPassStones: row.passStonesBlack, whitePassStones: row.passStonesWhite,
    provisional: all.provisional, ownershipBased: all.ownershipBased,
    deadGroups: all.deadGroups, unresolvedGroups: all.unresolvedGroups,
    deadBlack: all.deadBlack, deadWhite: all.deadWhite,
    deadBlackRemoved: all.deadBlackRemoved, deadWhiteRemoved: all.deadWhiteRemoved,
    agaFourPassesUnresolved: all.agaFourPassesUnresolved, ownershipConfidence: all.ownershipConfidence,
  };
}

export function candidateHeatmap(candidates, boardSize) {
  const n = Number(boardSize), best = Math.max(1, ...candidates.map(item => Number(item.visits || 0)));
  return candidates.filter(item => Number.isInteger(Number(item.loc)) && item.loc >= 0 && item.loc < n * n)
    .map(item => ({ row: Math.floor(item.loc / n), col: item.loc % n, visits: Number(item.visits || 0), weight: Number(item.visits || 0) / best, winrate: Number(item.wr) }));
}
