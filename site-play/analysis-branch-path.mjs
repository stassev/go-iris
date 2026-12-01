// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Return the analysis line identified by a selected move-tree node.
 *
 * The path always begins at the game root, follows the selected node's exact
 * ancestry (including whichever branch contains it), then follows the first
 * child at each later fork. In this tree the first child is the straight/main
 * continuation. Sibling alternatives are deliberately excluded. Because the
 * continuation is derived from the selected node rather than ending at it,
 * clicking an earlier move in a branch does not truncate that branch's graph.
 */
export function analysisBranchPath(tree, selectedId = tree?.currentId) {
  if (!tree || !Array.isArray(tree.nodes) || tree.nodes.length === 0) return [];
  const nodes = new Map(tree.nodes.map(node => [node.id, node]));
  const root = nodes.get(tree.rootId);
  const selected = nodes.get(selectedId);
  if (!root || root.parentId !== null) throw new Error("The analysis branch has no valid game-tree root.");
  if (!selected) throw new Error(`Unknown selected analysis node: ${selectedId}`);

  const ancestry = [];
  const seen = new Set();
  let cursor = selected;
  while (cursor && cursor.id !== root.id) {
    if (seen.has(cursor.id)) throw new Error(`The game tree contains a parent cycle at ${cursor.id}.`);
    seen.add(cursor.id);
    ancestry.push(cursor);
    const parent = nodes.get(cursor.parentId);
    if (!parent || !(parent.children || []).includes(cursor.id))
      throw new Error(`The game-tree ancestry link ${cursor.parentId} → ${cursor.id} is malformed.`);
    cursor = parent;
  }
  if (cursor?.id !== root.id) throw new Error("The selected move is not connected to the game-tree root.");
  ancestry.reverse();

  const path = [root, ...ancestry];
  cursor = selected;
  while ((cursor.children || []).length) {
    const next = nodes.get(cursor.children[0]);
    if (!next || next.parentId !== cursor.id)
      throw new Error(`The main continuation link ${cursor.id} → ${cursor.children[0]} is malformed.`);
    if (seen.has(next.id)) throw new Error(`The game tree contains a continuation cycle at ${next.id}.`);
    seen.add(next.id);
    path.push(next);
    cursor = next;
  }
  return path;
}
