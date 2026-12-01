// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
const COLUMNS = "ABCDEFGHJKLMNOPQRST";

export function otherColor(color) {
  if (color === "B") return "W";
  if (color === "W") return "B";
  throw new Error("Color must be B or W.");
}

export function boardSignature(board) {
  return board.map(row => row.join("")).join("/");
}

function groupAndLiberties(board, startRow, startCol) {
  const n = board.length, color = board[startRow][startCol];
  const stack = [[startRow, startCol]], stones = [], seen = new Set(), liberties = new Set();
  while (stack.length) {
    const [r, c] = stack.pop(), key = `${r},${c}`;
    if (seen.has(key)) continue;
    seen.add(key); stones.push([r, c]);
    for (const [rr, cc] of [[r-1,c],[r+1,c],[r,c-1],[r,c+1]]) {
      if (rr < 0 || rr >= n || cc < 0 || cc >= n) continue;
      const cell = board[rr][cc];
      if (cell === ".") liberties.add(`${rr},${cc}`);
      else if (cell === color && !seen.has(`${rr},${cc}`)) stack.push([rr,cc]);
    }
  }
  return {stones, liberties};
}

/** Apply a move under Japanese simple-ko rules to an X/O/. board. */
export function applyGoMove(board, color, move, koBanSignature = null) {
  if (!Array.isArray(board) || !board.length || board.some(row => row.length !== board.length)) {
    throw new Error("Board must be a non-empty square matrix.");
  }
  if (color !== "B" && color !== "W") throw new Error("Color must be B or W.");
  if (move === null || move === "pass") return {board: board.map(row => [...row]), captures: 0, pass: true, koBanSignature: null};
  const [r,c] = move, n = board.length;
  if (!Number.isInteger(r) || !Number.isInteger(c) || r < 0 || r >= n || c < 0 || c >= n) throw new Error("Move is outside the board.");
  if (board[r][c] !== ".") throw new Error("That intersection is already occupied.");
  const next = board.map(row => [...row]), stone = color === "B" ? "X" : "O", opponent = color === "B" ? "O" : "X";
  next[r][c] = stone;
  let captures = 0;
  const checked = new Set();
  for (const [rr,cc] of [[r-1,c],[r+1,c],[r,c-1],[r,c+1]]) {
    if (rr < 0 || rr >= n || cc < 0 || cc >= n || next[rr][cc] !== opponent) continue;
    const key = `${rr},${cc}`;
    if (checked.has(key)) continue;
    const group = groupAndLiberties(next,rr,cc);
    for (const [gr,gc] of group.stones) checked.add(`${gr},${gc}`);
    if (group.liberties.size === 0) {
      for (const [gr,gc] of group.stones) next[gr][gc] = ".";
      captures += group.stones.length;
    }
  }
  if (groupAndLiberties(next,r,c).liberties.size === 0) throw new Error("That move is suicide and is not legal.");
  const signature = boardSignature(next);
  if (koBanSignature && signature === koBanSignature) throw new Error("That move is an immediate ko recapture.");
  return {board: next, captures, pass: false, signature, koBanSignature: captures === 1 ? boardSignature(board) : null};
}

export function gtpVertexToMove(vertex, boardSize) {
  const value = String(vertex || "").trim().toUpperCase();
  if (value === "PASS") return null;
  if (value === "RESIGN") return "resign";
  const match = /^([A-HJ-T])(\d+)$/.exec(value);
  if (!match) throw new Error(`Unrecognized GTP move: ${value}`);
  const col = COLUMNS.indexOf(match[1]), rowFromBottom = Number(match[2]);
  if (col < 0 || col >= boardSize || rowFromBottom < 1 || rowFromBottom > boardSize) throw new Error(`Engine move ${value} lies outside ${boardSize}×${boardSize}.`);
  return [boardSize - rowFromBottom, col];
}

function sgfPoint(r,c) { return String.fromCharCode(97+c) + String.fromCharCode(97+r); }

export function positionSgf(board, nextColor = "B", moves = []) {
  const n = board.length;
  if (![9,13,19].includes(n) || board.some(row => row.length !== n)) throw new Error("SGF export supports square 9×9, 13×13 or 19×19 positions.");
  if (nextColor !== "B" && nextColor !== "W") throw new Error("Next color must be B or W.");
  const black = [], white = [];
  for (let r=0;r<n;r++) for (let c=0;c<n;c++) {
    if (board[r][c] === "X") black.push(sgfPoint(r,c));
    else if (board[r][c] === "O") white.push(sgfPoint(r,c));
  }
  const setup = [black.length ? `AB${black.map(p=>`[${p}]`).join("")}` : "", white.length ? `AW${white.map(p=>`[${p}]`).join("")}` : ""].join("");
  const mainline = moves.map(({color,move}) => `;${color}[${move ? sgfPoint(move[0],move[1]) : ""}]`).join("");
  return `(;GM[1]FF[4]CA[UTF-8]AP[Go-Board-Fellow-NN:Browser]SZ[${n}]KM[6.5]RU[Japanese]PL[${nextColor}]${setup}${mainline})`;
}

export function replayMoves(initialBoard, initialColor, moves) {
  let board = initialBoard.map(row => [...row]), color = initialColor, passes = 0;
  let koBanSignature = null;
  const history = [board.map(row => [...row])];
  for (const move of moves) {
    if (move.color !== color) throw new Error("Move history has an inconsistent color order.");
    const result = applyGoMove(board,color,move.move,koBanSignature);
    board = result.board;
    koBanSignature = result.koBanSignature;
    if (!result.pass) passes=0; else passes++;
    history.push(board.map(row => [...row]));
    color = otherColor(color);
  }
  return {board,color,passes,koBanSignature,history};
}

/**
 * A persistent SGF variation tree. Undo changes the selected node, never
 * deleting a played move; playing from an earlier node creates a sibling
 * variation. Boards are stored per node so navigation is immediate.
 */
export function createGameTree(initialBoard, initialColor = "B") {
  if (!Array.isArray(initialBoard) || ![9, 13, 19].includes(initialBoard.length) ||
      initialBoard.some(row => !Array.isArray(row) || row.length !== initialBoard.length ||
        row.some(cell => ![".", "X", "O"].includes(cell)))) {
    throw new Error("A game tree needs a valid 9×9, 13×13 or 19×19 board.");
  }
  if (initialColor !== "B" && initialColor !== "W") throw new Error("Next color must be B or W.");
  const board = initialBoard.map(row => [...row]);
  const root = {id: "n0", parentId: null, children: [], move: null, color: null,
    board, nextColor: initialColor, koBanSignature: null, consecutivePasses: 0,
    comment: "", source: "setup"};
  return {boardSize: board.length, rootId: root.id, currentId: root.id,
    nextId: 1, nodes: [root]};
}

function nodeMap(tree) { return new Map(tree.nodes.map(node => [node.id, node])); }
export function getGameTreeNode(tree, id = tree?.currentId) {
  const node = tree?.nodes?.find(item => item.id === id);
  if (!node) throw new Error(`Unknown game-tree node: ${id}`);
  return node;
}

export function appendGameTreeMove(tree, color, move, source = "player", comment = "") {
  const parent = getGameTreeNode(tree);
  if (color !== parent.nextColor) throw new Error("It is not that color's turn at this variation point.");
  const normalized = move === null || move === "pass" ? null : [...move];
  const duplicate = parent.children.map(id => getGameTreeNode(tree, id)).find(node =>
    node.color === color && ((node.move === null && normalized === null) ||
      (Array.isArray(node.move) && Array.isArray(normalized) && node.move[0] === normalized[0] && node.move[1] === normalized[1])));
  if (duplicate) {
    const addedComment = String(comment || "").trim();
    const existingComment = String(duplicate.comment || "").trim();
    const existingEntries = existingComment
      ? existingComment.split(/\s+·\s+/).map(entry => entry.trim())
      : [];
    if (addedComment && !existingEntries.includes(addedComment)) {
      duplicate.comment = existingComment ? `${existingComment} · ${addedComment}` : addedComment;
    }
    tree.currentId = duplicate.id;
    return duplicate;
  }
  const result = applyGoMove(parent.board, color, normalized, parent.koBanSignature);
  const node = {id: `n${tree.nextId++}`, parentId: parent.id, children: [],
    move: normalized, color, board: result.board, nextColor: otherColor(color),
    koBanSignature: result.koBanSignature,
    consecutivePasses: result.pass ? parent.consecutivePasses + 1 : 0,
    comment: String(comment || ""), source: String(source || "player"),
    captures: result.captures, pass: result.pass};
  tree.nodes.push(node);
  parent.children.push(node.id);
  tree.currentId = node.id;
  return node;
}

export function navigateGameTree(tree, id) {
  const node = getGameTreeNode(tree, id);
  tree.currentId = node.id;
  return node;
}

export function gameTreePath(tree, id = tree?.currentId) {
  const map = nodeMap(tree), path = [];
  let node = map.get(id);
  if (!node) throw new Error(`Unknown game-tree node: ${id}`);
  while (node && node.parentId !== null) {
    path.push(node);
    node = map.get(node.parentId);
  }
  return path.reverse();
}

export function gameTreeChoices(tree, id = tree?.currentId) {
  const node = getGameTreeNode(tree, id);
  return node.children.map(childId => getGameTreeNode(tree, childId));
}

export function gameTreeSummary(tree) {
  const map = nodeMap(tree);
  return tree.nodes.map(node => {
    const path = gameTreePath(tree, node.id);
    const last = path.at(-1);
    const siblings = last ? (map.get(last.parentId)?.children || []) : [];
    const branch = siblings.length > 1 ? ` · variation ${siblings.indexOf(last.id) + 1}/${siblings.length}` : "";
    const move = !last ? "" : last.move === null ? "pass" : `${COLUMNS[last.move[1]]}${tree.boardSize - last.move[0]}`;
    const side = last?.color === "B" ? "Black" : "White";
    return {id: node.id, parentId: node.parentId, depth: path.length,
      label: node.id === tree.rootId ? "Starting position" : `Move ${path.length} · ${side} ${move}${branch}`, current: node.id === tree.currentId,
      variationCount: node.children.length};
  });
}

function escapeSgfValue(value) { return String(value).replace(/\\/g, "\\\\").replace(/\]/g, "\\]").replace(/\r?\n/g, "\\n"); }
function setupProperties(board) {
  const black = [], white = [];
  for (let r = 0; r < board.length; r++) for (let c = 0; c < board.length; c++) {
    if (board[r][c] === "X") black.push(sgfPoint(r, c));
    else if (board[r][c] === "O") white.push(sgfPoint(r, c));
  }
  return `${black.length ? `AB${black.map(p => `[${p}]`).join("")}` : ""}${white.length ? `AW${white.map(p => `[${p}]`).join("")}` : ""}`;
}
function sgfMoveNode(node) {
  const point = node.move === null ? "" : sgfPoint(node.move[0], node.move[1]);
  const comment = node.comment ? `C[${escapeSgfValue(node.comment)}]` : "";
  return `;${node.color}[${point}]${comment}`;
}

export function serializeGameTreeSgf(tree, {currentPathOnly = false} = {}) {
  if (!tree?.nodes?.length) throw new Error("There is no game tree to export.");
  const root = getGameTreeNode(tree, tree.rootId), map = nodeMap(tree);
  const rootProps = `GM[1]FF[4]CA[UTF-8]AP[Go-Board-Fellow-NN:Browser]SZ[${tree.boardSize}]KM[6.5]RU[Japanese]PL[${root.nextColor}]${setupProperties(root.board)}`;
  if (currentPathOnly) {
    return `(;${rootProps}${gameTreePath(tree).map(sgfMoveNode).join("")})`;
  }
  function writeChildren(parent) {
    const children = parent.children.map(id => map.get(id)).filter(Boolean);
    if (!children.length) return "";
    if (children.length === 1) return `${sgfMoveNode(children[0])}${writeChildren(children[0])}`;
    return children.map(child => `(${sgfMoveNode(child)}${writeChildren(child)})`).join("");
  }
  return `(;${rootProps}${writeChildren(root)})`;
}

function parseSgfCollection(source) {
  const s = String(source || ""); let i = 0;
  const skip = () => { while (i < s.length && /\s/.test(s[i])) i++; };
  const parseValue = () => {
    if (s[i] !== "[") throw new Error("Malformed SGF property value.");
    i++; let out = "";
    while (i < s.length) {
      const ch = s[i++];
      if (ch === "]") return out;
      if (ch === "\\") {
        if (i < s.length) { const next = s[i++]; if (next !== "\n" && next !== "\r") out += next; if (next === "\r" && s[i] === "\n") i++; }
      } else out += ch;
    }
    throw new Error("Unterminated SGF property value.");
  };
  const parseNode = () => {
    if (s[i++] !== ";") throw new Error("Expected an SGF node.");
    const props = {};
    while (i < s.length) {
      skip();
      const match = /^[A-Z]+/.exec(s.slice(i));
      if (!match) break;
      i += match[0].length;
      const values = [];
      while (s[i] === "[") values.push(parseValue());
      if (!values.length) throw new Error(`SGF property ${match[0]} has no value.`);
      (props[match[0]] ||= []).push(...values);
    }
    return props;
  };
  const parseTree = () => {
    skip(); if (s[i++] !== "(") throw new Error("Expected an SGF game tree.");
    const sequence = [];
    skip(); while (s[i] === ";") { sequence.push(parseNode()); skip(); }
    if (!sequence.length) throw new Error("An SGF game tree cannot be empty.");
    const variations = [];
    while (s[i] === "(") { variations.push(parseTree()); skip(); }
    if (s[i++] !== ")") throw new Error("Unterminated SGF game tree.");
    return {sequence, variations};
  };
  skip();
  if (s[i] !== "(") throw new Error("No SGF game tree was found.");
  const tree = parseTree(); skip();
  if (i !== s.length) throw new Error("Only one SGF game is supported per import.");
  return tree;
}

function sgfCoord(value, n) {
  if (value === "") return null;
  if (!/^[a-s]{2}$/.test(value)) throw new Error(`Unsupported SGF coordinate: ${value}`);
  const c = value.charCodeAt(0) - 97, r = value.charCodeAt(1) - 97;
  if (r >= n || c >= n) throw new Error("SGF move lies outside the declared board size.");
  return [r, c];
}
function expandSgfPoints(values, n) {
  const out = [];
  for (const value of values || []) {
    const [a, b] = value.split(":"); const p0 = sgfCoord(a, n), p1 = sgfCoord(b || a, n);
    if (!p0 || !p1) throw new Error("Pass is not a setup-stone coordinate.");
    for (let r = Math.min(p0[0], p1[0]); r <= Math.max(p0[0], p1[0]); r++)
      for (let c = Math.min(p0[1], p1[1]); c <= Math.max(p0[1], p1[1]); c++) out.push([r, c]);
  }
  return out;
}

/** Import one SGF game tree, including all variations, into the branch model. */
export function parseSgfGame(source) {
  const parsed = parseSgfCollection(source), rootProps = parsed.sequence[0];
  const n = Number(rootProps.SZ?.[0] || 19);
  if (![9, 13, 19].includes(n)) throw new Error(`Unsupported SGF board size: ${n}.`);
  const board = Array.from({length:n}, () => Array(n).fill("."));
  for (const [r,c] of expandSgfPoints(rootProps.AB, n)) board[r][c] = "X";
  for (const [r,c] of expandSgfPoints(rootProps.AW, n)) board[r][c] = "O";
  for (const [r,c] of expandSgfPoints(rootProps.AE, n)) board[r][c] = ".";
  // In a standard handicap game White moves first unless SGF explicitly
  // overrides the root player with PL. Many otherwise valid SGFs omit PL.
  const handicapCount = Number(rootProps.HA?.[0] || 0);
  const initialColor = rootProps.PL?.[0] === "W" ? "W"
    : rootProps.PL?.[0] === "B" ? "B"
      : handicapCount >= 2 ? "W" : "B";
  const gameTree = createGameTree(board, initialColor);
  const consumeProps = (parentId, props) => {
    const b = props.B?.[0], w = props.W?.[0];
    if (b !== undefined && w !== undefined) throw new Error("An SGF node cannot contain both B and W moves.");
    const color = b !== undefined ? "B" : w !== undefined ? "W" : null;
    if (!color) return parentId;
    gameTree.currentId = parentId;
    const move = sgfCoord((b ?? w), n);
    const node = appendGameTreeMove(gameTree, color, move, "SGF import", props.C?.[0] || "");
    if (props.PL?.[0] === "B" || props.PL?.[0] === "W") node.nextColor = props.PL[0];
    if (props.XAD?.includes("1")) node.agaDisputeResumed = true;
    if (props.XAF?.includes("1")) node.agaGameFinalized = true;
    return node.id;
  };
  let current = gameTree.rootId;
  for (const props of parsed.sequence.slice(1)) current = consumeProps(current, props);
  const expandVariations = (baseId, variations) => {
    for (const variation of variations) {
      let cursor = baseId;
      for (const props of variation.sequence) cursor = consumeProps(cursor, props);
      expandVariations(cursor, variation.variations);
    }
  };
  expandVariations(current, parsed.variations);
  gameTree.currentId = current;
  return gameTree;
}
