// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

/** KataGo root scoreLead is from the current-player-to-move perspective. */
export function blackPerspectiveLead(scoreLead, nextColor) {
  if (scoreLead === null || scoreLead === undefined || scoreLead === "") return null;
  const lead = Number(scoreLead);
  if (!Number.isFinite(lead) || !["B", "W"].includes(nextColor)) return null;
  return nextColor === "B" ? lead : -lead;
}

/** Build selected-variation score points from node-stored Black-perspective lead. */
export function scoreLeadGraphPoints(path, perspectiveColor = "B") {
  if (!Array.isArray(path) || !["B", "W"].includes(perspectiveColor)) return [];
  return path.map((node, ply) => {
    const rawBlackLead = node?.analysis?.blackLead;
    const blackLead = rawBlackLead === null || rawBlackLead === undefined || rawBlackLead === ""
      ? Number.NaN : Number(rawBlackLead);
    return {
      ply,
      lead: Number.isFinite(blackLead) ? (perspectiveColor === "B" ? blackLead : -blackLead) : null,
    };
  });
}

/** Return actual estimates for drawing a continuous line across unevaluated plies.
 * Missing positions stay missing; their surrounding analyzed points are joined
 * using their original ply coordinates rather than interpolating fake values.
 */
export function scoreLeadGraphLinePoints(points) {
  if (!Array.isArray(points)) return [];
  return points.filter(point => Number.isFinite(point?.lead) && Number.isFinite(point?.ply));
}

export function normalizeAnalysisVisits(value, fallback = 250) {
  const visits = Number(value);
  if (!Number.isInteger(visits)) return fallback;
  return Math.max(1, Math.min(100000, visits));
}

export function symmetricLeadAxis(values) {
  const finite = (Array.isArray(values) ? values : []).map(Number).filter(Number.isFinite);
  const maximum = finite.reduce((result, value) => Math.max(result, Math.abs(value)), 0);
  const limit = Math.max(5, Math.ceil(maximum / 5) * 5);
  return { min: -limit, max: limit, step: limit / 2 };
}
