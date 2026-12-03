// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Recognize a deliberate single-finger swipe without consuming ordinary taps,
 * pinch gestures, or the dedicated hold-to-pass gutters.
 */
export function createDistractionExitGesture({
  minimumDistancePx = 42,
} = {}) {
  if (!Number.isFinite(minimumDistancePx) || minimumDistancePx <= 0)
    throw new RangeError("minimumDistancePx must be a positive finite number");

  let active = null;

  return {
    start({ pointerId, pointerType, isPrimary, clientX, clientY }) {
      // A second simultaneous pointer invalidates the candidate (e.g. pinch zoom).
      if (active) { active = null; return false; }
      if (pointerType !== "touch" || isPrimary !== true) return false;
      if (![pointerId, clientX, clientY].every(Number.isFinite)) return false;
      active = { pointerId, startX: clientX, startY: clientY, revealed: false };
      return true;
    },

    move({ pointerId, clientX, clientY }) {
      if (!active || active.pointerId !== pointerId || active.revealed) return false;
      const distance = Math.hypot(clientX - active.startX, clientY - active.startY);
      if (distance < minimumDistancePx) return false;
      active.revealed = true;
      return true;
    },

    end(pointerId) {
      if (!active || active.pointerId !== pointerId) return false;
      const revealed = active.revealed;
      active = null;
      return revealed;
    },

    cancel() { active = null; },

    get active() { return active !== null; },
  };
}
