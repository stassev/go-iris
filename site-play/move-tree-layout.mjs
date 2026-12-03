// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Lay out a persistent Go move tree as horizontal ply tracks. The first child
 * is the existing/main continuation and always stays on its parent's track,
 * keeping the original line straight. Alternative children branch downward in
 * separate bands; space is reserved for each branch's own descendants.
 * Coordinates are CSS pixels and the function has no DOM dependency. The
 * default center distances leave half the former edge-to-edge clearance for
 * 19px dots; the vertical margin reserves an 85.5px overall initial viewport
 * after the tree container's 2px total border.
 */
export function layoutMoveTree(tree, {
  xGap = 27.5,
  yGap = 26.5,
  margin = 18,
  yMargin = 41.75,
  minHeight = 83.5,
} = {}) {
  if (!tree || !Array.isArray(tree.nodes) || !tree.nodes.length) throw new Error("A move-tree layout needs a non-empty game tree.");
  if (![xGap, yGap, margin, yMargin, minHeight].every(value => Number.isFinite(value) && value > 0)) throw new Error("Move-tree spacing values must be positive finite numbers.");
  const nodes = new Map(tree.nodes.map(node => [node.id, node]));
  const root = nodes.get(tree.rootId);
  if (!root || root.parentId !== null) throw new Error("Move-tree root is missing or malformed.");
  const positions = new Map();
  const edges = [];
  const seen = new Set();
  const childrenOf = new Map();

  function children(node) {
    if (childrenOf.has(node.id)) return childrenOf.get(node.id);
    const childNodes = (node.children || []).map(id => {
      const child = nodes.get(id);
      if (!child || child.parentId !== node.id) throw new Error(`Move-tree child link ${node.id} → ${id} is malformed.`);
      return child;
    });
    childrenOf.set(node.id, childNodes);
    return childNodes;
  }

  // Number of extra rows needed below the node's primary (first-child) line.
  // The first child continues on the same row; every alternative gets its own
  // row plus all rows needed by alternatives branching from that continuation.
  const extraRows = new Map();
  const counting = new Set();
  function countExtraRows(node) {
    if (extraRows.has(node.id)) return extraRows.get(node.id);
    if (counting.has(node.id)) throw new Error(`Move-tree contains a cycle at ${node.id}.`);
    counting.add(node.id);
    let rows = children(node).length ? countExtraRows(children(node)[0]) : 0;
    for (const child of children(node).slice(1)) rows += 1 + countExtraRows(child);
    counting.delete(node.id);
    extraRows.set(node.id, rows);
    return rows;
  }

  function place(node, depth, row) {
    if (seen.has(node.id)) throw new Error(`Move-tree contains a cycle or duplicate child reference at ${node.id}.`);
    seen.add(node.id);
    const position = { id: node.id, x: margin + depth * xGap, y: yMargin + row * yGap, depth, color: node.color, move: node.move };
    positions.set(node.id, position);

    const childNodes = children(node);
    if (!childNodes.length) return;

    // Preserve the original continuation as one uninterrupted horizontal line.
    const main = childNodes[0];
    place(main, depth + 1, row);
    edges.push({ from: node.id, to: main.id, branch: false });

    // Place every alternative below the preceding branch's complete subtree.
    // A branch of the main continuation already occupies rows below this
    // node. Start this node's own alternatives beneath that entire subtree.
    let offsetRows = countExtraRows(main);
    for (const child of childNodes.slice(1)) {
      const childRow = row + offsetRows + 1;
      place(child, depth + 1, childRow);
      edges.push({ from: node.id, to: child.id, branch: true });
      offsetRows += 1 + countExtraRows(child);
    }
  }

  countExtraRows(root);
  place(root, 0, 0);
  if (seen.size !== nodes.size) throw new Error("Move-tree contains unreachable nodes; refusing to render a misleading tree.");
  const points = [...positions.values()];
  return {
    nodes: points,
    edges: edges.map(edge => ({ ...edge, from: positions.get(edge.from), to: positions.get(edge.to) })),
    width: Math.max(margin * 2 + 1, margin * 2 + Math.max(0, ...points.map(point => point.depth)) * xGap),
    height: Math.max(minHeight, yMargin * 2 + countExtraRows(root) * yGap),
  };
}
