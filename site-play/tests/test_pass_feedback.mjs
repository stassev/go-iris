// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { createHoldPassGate, createHoldPassGesture, passToastPlan } from "../pass-feedback.mjs";

assert.deepEqual(passToastPlan("B", 1), {
  message: "Black: PASS", followup: null, followupAfterMs: null, durationMs: 1900,
});
assert.deepEqual(passToastPlan("W", 2), {
  message: "White: PASS", followup: "Two consecutive passes · game over", followupAfterMs: 1250, durationMs: 3400,
});
assert.throws(() => passToastPlan("X", 1), /Black \(B\) or White \(W\)/);
const gate = createHoldPassGate();
const leftGutter = {}, rightGutter = {};
assert.equal(gate.acquire(leftGutter), true);
assert.equal(gate.acquire(leftGutter), false, "the same still-held gutter cannot start a second gesture");
assert.equal(gate.acquire(rightGutter), false, "the opposite gutter cannot overlap a still-held pass");
assert.equal(gate.release(rightGutter), false, "only the owning pointer/key can release the lock");
assert.equal(gate.release(leftGutter), true, "pointerup/keyup releases the hold lock");
assert.equal(gate.acquire(rightGutter), true, "the next player can use either gutter after release");
assert.equal(gate.release(rightGutter), true);

const progress = [], completed = [];
const gesture = createHoldPassGesture({ durationMs: 1000,
  onProgress: fraction => progress.push(fraction), onComplete: () => completed.push(true) });
assert.equal(gesture.active, false);
gesture.start(100);
assert.equal(gesture.active, true);
assert.equal(gesture.update(599), false);
assert.equal(progress.at(-1), 0.499);
assert.equal(gesture.update(1100), true);
assert.equal(gesture.active, false);
assert.deepEqual(completed, [true]);
assert.equal(gesture.update(1500), false, "a completed hold cannot submit twice");
gesture.start(2000);
gesture.update(2200);
gesture.cancel();
assert.equal(gesture.active, false);
assert.equal(progress.at(-1), 0);
assert.deepEqual(completed, [true], "cancelling a partial hold must not pass");
assert.throws(() => createHoldPassGesture({ durationMs: 0 }), /positive/);
console.log("Pass-toast timing, two-pass wording and hold-to-pass gesture tests passed.");
