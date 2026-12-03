// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { createDistractionExitGesture } from "../distraction-exit-gesture.mjs";

const gesture = createDistractionExitGesture({ minimumDistancePx: 42 });
const pointer = (pointerId, clientX, clientY, extra = {}) => ({
  pointerId, pointerType: "touch", isPrimary: true, clientX, clientY, ...extra,
});

// A normal board tap never reveals the exit control.
assert.equal(gesture.start(pointer(1, 100, 100)), true);
assert.equal(gesture.end(1), false);
assert.equal(gesture.active, false);

// Small finger jitter does not reveal the control.
assert.equal(gesture.start(pointer(2, 100, 100)), true);
assert.equal(gesture.move(pointer(2, 130, 100)), false, "movement below the threshold is ignored");
assert.equal(gesture.end(2), false);

// A quick swipe reveals Exit as soon as it crosses the distance threshold.
assert.equal(gesture.start(pointer(3, 100, 100)), true);
assert.equal(gesture.move(pointer(3, 141, 100)), false, "distance must reach the threshold");
assert.equal(gesture.move(pointer(3, 142, 100)), true, "quick swipe reveals without a press delay");
assert.equal(gesture.move(pointer(3, 180, 100)), false, "one swipe reveals the control only once");
assert.equal(gesture.end(3), true, "the caller can suppress the synthetic click after a revealing swipe");

// A second simultaneous touch cancels the first pointer, preserving pinch behavior.
assert.equal(gesture.start(pointer(4, 100, 100)), true);
assert.equal(gesture.start(pointer(5, 200, 100, { isPrimary: false })), false);
assert.equal(gesture.active, false);
assert.equal(gesture.move(pointer(4, 160, 100)), false);
assert.equal(gesture.end(4), false);

// Pointer cancellation and non-touch input do not reveal the control.
assert.equal(gesture.start(pointer(6, 100, 100, { pointerType: "mouse" })), false);
assert.equal(gesture.start(pointer(7, 100, 100)), true);
gesture.cancel();
assert.equal(gesture.end(7), false);
assert.throws(() => createDistractionExitGesture({ minimumDistancePx: 0 }), /minimumDistancePx/);

console.log("Mobile distraction-exit swipe gesture tests passed.");
