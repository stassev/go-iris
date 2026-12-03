// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

/** Resolve the Players-panel AI control label and availability. */
export function autoPlayControlState({
  hasAiPlayer = false,
  paused = true,
  busy = false,
  searchKind = null,
  moveCount = 0,
} = {}) {
  if (!hasAiPlayer) return { label: "No AI player", disabled: true, action: "none" };
  const opening = Number(moveCount) === 0;
  if (busy && searchKind === "ai")
    return { label: "Pause AI", disabled: false, action: "pause" };
  if (busy) {
    return {
      label: paused ? (opening ? "Start AI" : "Resume AI") : "Pause AI",
      disabled: true,
      action: "wait",
    };
  }
  return paused
    ? { label: opening ? "Start AI" : "Resume AI", disabled: false, action: "resume" }
    : { label: "Pause AI", disabled: false, action: "pause" };
}
