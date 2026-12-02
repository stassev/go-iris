// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Recognize a deliberate single-finger press-and-drag without consuming
 * ordinary taps, pinch gestures, or the dedicated hold-to-pass gutters.
 */
export function createDistractionExitGesture({
  minimumPressMs = 180,
  minimumDistancePx = 42,
} = {}) {
  if (!Number.isFinite(minimumPressMs) || minimumPressMs < 0)
    throw new RangeError("minimumPressMs must be a non-negative finite number");
  if (!Number.isFinite(minimumDistancePx) || minimumDistancePx <= 0)
    throw new RangeError("minimumDistancePx must be a positive finite number");

  let active = null;

  return {
    start({ pointerId, pointerType, isPrimary, clientX, clientY, timeStamp }) {
      // A second simultaneous pointer invalidates the candidate (e.g. pinch zoom).
      if (active) { active = null; return false; }
      if (pointerType !== "touch" || isPrimary !== true) return false;
      if (![pointerId, clientX, clientY, timeStamp].every(Number.isFinite)) return false;
      active = { pointerId, startX: clientX, startY: clientY, startedAt: timeStamp, revealed: false };
      return true;
    },

    move({ pointerId, clientX, clientY, timeStamp }) {
      if (!active || active.pointerId !== pointerId || active.revealed) return false;
      const elapsed = timeStamp - active.startedAt;
      const distance = Math.hypot(clientX - active.startX, clientY - active.startY);
      if (elapsed < minimumPressMs || distance < minimumDistancePx) return false;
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
