// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

export const DEFAULT_ANALYSIS_NETWORK = "b6c96";

/** Analysis is a KataGo evaluation task, independent from the active move policy.
 * Optional B10 and TF3 networks are selectable only after their model files
 * have been installed and verified.
 */
export function resolveAnalysisNetwork(requested, installed = {}) {
  const id = String(requested || "");
  if (id !== "humanSL" && installed[id]) return id;
  return DEFAULT_ANALYSIS_NETWORK;
}

/** Show the human-controlled side's probability in human-vs-engine games.
 * For engine-vs-engine and human-vs-human, retain the conventional Black view.
 */
export function winratePerspectiveColor(blackPlayer, whitePlayer) {
  const blackHuman = blackPlayer === "human";
  const whiteHuman = whitePlayer === "human";
  if (blackHuman !== whiteHuman) return blackHuman ? "B" : "W";
  return "B";
}

/** Return every reachable position in a game tree, root first, including all
 * variation branches. KataGo evaluation is stored on the corresponding node;
 * the graph then displays whichever branch is selected in the move tree. */
export function analysisNodesForGame(tree) {
  if (!tree || !Array.isArray(tree.nodes) || !tree.rootId)
    throw new Error("A valid game tree is required for whole-game analysis.");
  const byId = new Map(tree.nodes.map(node => [node.id, node]));
  if (byId.size !== tree.nodes.length || !byId.has(tree.rootId))
    throw new Error("The game tree has duplicate node IDs or no valid root.");
  const ordered = [], visited = new Set(), visiting = new Set();
  const visit = id => {
    if (visited.has(id)) return;
    if (visiting.has(id)) throw new Error("The game tree contains a cycle; whole-game analysis was stopped.");
    const node = byId.get(id);
    if (!node) throw new Error(`The game tree references a missing node: ${id}.`);
    visiting.add(id);
    ordered.push(node);
    for (const childId of node.children || []) visit(childId);
    visiting.delete(id);
    visited.add(id);
  };
  visit(tree.rootId);
  if (visited.size !== byId.size)
    throw new Error("The game tree contains unreachable positions; whole-game analysis was stopped.");
  return ordered;
}
