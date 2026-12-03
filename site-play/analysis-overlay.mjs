// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

export function compactVisits(value) {
  const visits = Math.max(0, Number(value) || 0);
  if (visits >= 1_000_000) return `${(visits / 1_000_000).toFixed(visits >= 10_000_000 ? 0 : 1)}m`;
  if (visits >= 10_000) return `${(visits / 1_000).toFixed(0)}k`;
  if (visits >= 1_000) return `${(visits / 1_000).toFixed(1)}k`;
  return String(Math.round(visits));
}

/**
 * Score-loss styling for candidate moves. KataGo's worker reports each candidate's
 * scoreLead from the side-to-move perspective. We display the gap from the
 * highest scoreLead candidate as an estimate, not as an adjudicated move loss.
 */
export function candidateLossStyle(pointsLost) {
  const loss = pointsLost == null ? Number.NaN : Number(pointsLost);
  if (!Number.isFinite(loss) || loss < 0) return {
    severity: "unknown", fillColor: "rgba(95,105,100,.84)", strokeColor: "#34423a", textColor: "#fff",
  };
  if (loss <= 0.5) return { severity: "best", fillColor: "rgba(36,139,76,.94)", strokeColor: "#14532d", textColor: "#fff" };
  if (loss <= 1.5) return { severity: "small", fillColor: "rgba(132,174,46,.94)", strokeColor: "#4d6419", textColor: "#17220f" };
  if (loss <= 3) return { severity: "moderate", fillColor: "rgba(239,190,43,.96)", strokeColor: "#86620a", textColor: "#211b0a" };
  if (loss <= 6) return { severity: "large", fillColor: "rgba(239,126,35,.96)", strokeColor: "#8b3d0a", textColor: "#fff" };
  if (loss <= 10) return { severity: "very-large", fillColor: "rgba(204,57,48,.96)", strokeColor: "#7f1d1d", textColor: "#fff" };
  return { severity: "huge", fillColor: "rgba(126,58,164,.97)", strokeColor: "#4a1d66", textColor: "#fff" };
}

function formatPointLoss(value) {
  if (value < 0.05) return "0.0pt";
  return `−${value.toFixed(1)}pt`;
}

/** Prepare at most the highest-priority KataGo candidate annotations. */
export function kataGoCandidateOverlay(candidates, boardSize, limit = 8) {
  const n = Number(boardSize);
  if (![9, 13, 19].includes(n) || !Array.isArray(candidates)) return [];
  const valid = candidates.map(item => ({
    loc: Number(item?.loc),
    visits: Math.max(0, Number(item?.visits) || 0),
    winrate: item?.wr == null ? Number.NaN : Number(item.wr),
    // The compiled worker already returns cand.score from KataGo's candidate
    // score estimate. It is from the current player's perspective, like wr.
    scoreLead: item?.score == null ? Number.NaN : Number(item.score),
  })).filter(item => Number.isInteger(item.loc) && item.loc >= 0 && item.loc < n * n);
  const scored = valid.filter(item => Number.isFinite(item.scoreLead));
  const bestScoreLead = scored.length ? Math.max(...scored.map(item => item.scoreLead)) : null;
  const bestWinrate = Math.max(-Infinity, ...valid.filter(item => Number.isFinite(item.winrate)).map(item => item.winrate));
  const maxVisits = Math.max(1, ...valid.map(item => item.visits));
  return valid.sort((a, b) => b.visits - a.visits).slice(0, Math.max(1, limit)).map(item => {
    const hasScore = Number.isFinite(bestScoreLead) && Number.isFinite(item.scoreLead);
    const pointLoss = hasScore ? Math.max(0, bestScoreLead - item.scoreLead) : null;
    const winrateLoss = !hasScore && Number.isFinite(bestWinrate) && Number.isFinite(item.winrate)
      ? Math.max(0, bestWinrate - item.winrate) : null;
    // Never translate a win-rate difference into fabricated point loss. If the
    // worker omitted candidate score data, use a neutral marker and label the
    // observed win-probability difference explicitly in percentage points.
    const style = hasScore ? candidateLossStyle(pointLoss) : candidateLossStyle(null);
    const pointLossLabel = hasScore ? formatPointLoss(pointLoss)
      : winrateLoss != null ? `−${Math.round(winrateLoss * 100)}pp` : "score n/a";
    return {
      row: Math.floor(item.loc / n), col: item.loc % n,
      weight: item.visits / maxVisits,
      visits: item.visits,
      visitLabel: compactVisits(item.visits),
      percent: Number.isFinite(item.winrate) ? Math.max(0, Math.min(100, item.winrate * 100)) : null,
      percentLabel: Number.isFinite(item.winrate) ? `${Math.round(Math.max(0, Math.min(1, item.winrate)) * 100)}%` : "—",
      scoreLead: Number.isFinite(item.scoreLead) ? item.scoreLead : null,
      pointLoss,
      winrateLoss,
      pointLossLabel,
      hasScore,
      ...style,
      kind: "search",
    };
  });
}

/** Prepare the most likely Human SL policy moves. Policy has no visit counts. */
export function policyOverlay(policy, boardSize, limit = 8) {
  const n = Number(boardSize);
  if (![9, 13, 19].includes(n) || !policy || typeof policy.length !== "number") return [];
  const entries = Array.from(policy).slice(0, n * n).map((value, loc) => ({ loc, probability: Number(value) }))
    .filter(item => Number.isFinite(item.probability) && item.probability > 0)
    .sort((a, b) => b.probability - a.probability)
    .slice(0, Math.max(1, limit));
  const max = Math.max(1e-12, ...entries.map(item => item.probability));
  return entries.map(item => ({
    row: Math.floor(item.loc / n), col: item.loc % n,
    weight: item.probability / max,
    visits: null, visitLabel: null,
    percent: item.probability * 100,
    percentLabel: `${(item.probability * 100).toFixed(item.probability >= 0.1 ? 0 : 1)}%`,
    kind: "policy",
  }));
}
