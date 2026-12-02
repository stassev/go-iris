// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { createDistractionExitGesture } from "../distraction-exit-gesture.mjs";

const gesture = createDistractionExitGesture({ minimumPressMs: 180, minimumDistancePx: 42 });
const pointer = (pointerId, clientX, clientY, timeStamp, extra = {}) => ({
  pointerId, pointerType: "touch", isPrimary: true, clientX, clientY, timeStamp, ...extra,
});

// A normal board tap never reveals the exit control.
assert.equal(gesture.start(pointer(1, 100, 100, 0)), true);
assert.equal(gesture.end(1), false);
assert.equal(gesture.active, false);

// Small finger jitter and a drag that begins too soon do not reveal it.
assert.equal(gesture.start(pointer(2, 100, 100, 1000)), true);
assert.equal(gesture.move(pointer(2, 150, 100, 1100)), false, "a fast drag is ignored");
assert.equal(gesture.end(2), false);
assert.equal(gesture.start(pointer(8, 100, 100, 1500)), true);
assert.equal(gesture.move(pointer(8, 130, 100, 1680)), false, "movement below the distance threshold is ignored");
assert.equal(gesture.end(8), false);

// A deliberate press followed by a drag reveals the exit control exactly once.
assert.equal(gesture.start(pointer(3, 100, 100, 2000)), true);
assert.equal(gesture.move(pointer(3, 141, 100, 2181)), false, "distance must reach the threshold");
assert.equal(gesture.move(pointer(3, 142, 100, 2182)), true);
assert.equal(gesture.move(pointer(3, 180, 100, 2300)), false, "one drag reveals the control only once");
assert.equal(gesture.end(3), true, "the caller can suppress the synthetic click after a revealing drag");

// A second simultaneous touch cancels the first pointer, preserving pinch behavior.
assert.equal(gesture.start(pointer(4, 100, 100, 3000)), true);
assert.equal(gesture.start(pointer(5, 200, 100, 3020, { isPrimary: false })), false);
assert.equal(gesture.active, false);
assert.equal(gesture.move(pointer(4, 160, 100, 3300)), false);
assert.equal(gesture.end(4), false);

// Pointer cancellation and non-touch input do not reveal the control.
assert.equal(gesture.start(pointer(6, 100, 100, 4000, { pointerType: "mouse" })), false);
assert.equal(gesture.start(pointer(7, 100, 100, 5000)), true);
gesture.cancel();
assert.equal(gesture.end(7), false);
assert.throws(() => createDistractionExitGesture({ minimumDistancePx: 0 }), /minimumDistancePx/);

console.log("Mobile distraction-exit press-and-drag gesture tests passed.");
