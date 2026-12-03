// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import {
  STONE_SOUND_SLOT_INDEX, findStoneSoundSlots, playStoneSoundSlot,
} from "../stone-sound.mjs";

const sampleRate = 1000, slotSamples = 500, slotCount = 17;
const signal = new Float32Array(slotSamples * slotCount);
for (let slot = 0; slot < slotCount; slot++) {
  const onset = slot * slotSamples + 40 + (slot % 3);
  for (let i = onset; i < onset + 80; i++)
    signal[i] = Math.exp(-(i - onset) / 18);
}
const buffer = {
  sampleRate, duration: signal.length / sampleRate,
  getChannelData(channel) { assert.equal(channel, 0); return signal; },
};
const starts = findStoneSoundSlots(buffer);
assert.equal(starts.length, 17, "each 0.5-second sprite slot has one detected placement");
assert.ok(starts[STONE_SOUND_SLOT_INDEX] > 8, "the fifth selected GoStone take is the last slot");
assert.ok(starts[STONE_SOUND_SLOT_INDEX] < 8.1);

const calls = [];
const context = {
  currentTime: 12, destination: {},
  createBufferSource() {
    return { playbackRate: { value: 1 }, connect(node) { calls.push(["source-connect", node]); },
      start(...args) { calls.push(["start", ...args]); } };
  },
  createGain() {
    return { gain: { value: 0 }, connect(node) { calls.push(["gain-connect", node]); } };
  },
};
assert.equal(playStoneSoundSlot(context, buffer, starts), true);
const startCall = calls.find(call => call[0] === "start");
assert.equal(startCall[1], 12.003);
assert.equal(startCall[2], starts[STONE_SOUND_SLOT_INDEX]);
assert.ok(startCall[3] <= 0.45 && startCall[3] > 0);
assert.equal(playStoneSoundSlot(context, buffer, starts, 99), false);
console.log("Stone-sound tests passed: only the fifth GoStone take is selected and playback is bounded to one 450 ms slot.");
