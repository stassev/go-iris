// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
/** Copy and timing for the short board-centred pass notification. */
export function passToastPlan(color, consecutivePasses = 1) {
  const name = color === "B" ? "Black" : color === "W" ? "White" : null;
  if (!name) throw new Error("Pass notifications need a Black (B) or White (W) color.");
  const count = Number(consecutivePasses);
  return {
    // Keep the passing player's identity visible as a distinct first stage.
    // On the second consecutive pass, follow it with a separate game-ending
    // notice instead of replacing it almost immediately.
    message: `${name}: PASS`,
    followup: count >= 2 ? "Two consecutive passes · game over" : null,
    followupAfterMs: count >= 2 ? 1250 : null,
    durationMs: count >= 2 ? 3400 : 1900,
  };
}


/** Keep one completed-or-active hold gesture locked until its pointer/key is released.
 * This prevents a second finger (or the other gutter) from chaining an
 * unintended second pass in human-vs-human play before the first hold is lifted.
 */
export function createHoldPassGate() {
  let owner = null;
  return {
    acquire(candidate) {
      if (owner !== null || candidate == null) return false;
      owner = candidate;
      return true;
    },
    release(candidate) {
      if (owner !== candidate) return false;
      owner = null;
      return true;
    },
  };
}

/** Deterministic hold-to-pass progress state, driven by requestAnimationFrame. */
export function createHoldPassGesture({ durationMs = 1100, onProgress = () => {}, onComplete = () => {} } = {}) {
  const duration = Number(durationMs);
  if (!Number.isFinite(duration) || duration <= 0) throw new Error("Hold duration must be positive.");
  let startedAt = null;
  let completed = false;
  const gesture = {
    get active() { return startedAt !== null && !completed; },
    start(now) {
      const time = Number(now);
      if (!Number.isFinite(time)) throw new Error("Hold start time must be finite.");
      startedAt = time; completed = false; onProgress(0);
    },
    update(now) {
      if (startedAt === null || completed) return false;
      const time = Number(now);
      if (!Number.isFinite(time)) throw new Error("Hold update time must be finite.");
      const fraction = Math.max(0, Math.min(1, (time - startedAt) / duration));
      onProgress(fraction);
      if (fraction < 1) return false;
      startedAt = null; completed = true; onComplete();
      return true;
    },
    cancel() {
      startedAt = null; completed = false; onProgress(0);
    },
  };
  return gesture;
}
