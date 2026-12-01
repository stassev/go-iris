// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from 'node:assert/strict';
import {
  buildCustomClockConfig, clockMoveAllowed, clockReadout, completeClockMove, createGameClock,
  flagGameClock, pauseGameClock, resumeGameClock,
} from '../game-clock.mjs';

// AGA-style Fischer: the increment is added only after a completed move.
let clock = createGameClock({ mode: 'fischer', mainMs: 60_000, incrementMs: 20_000 }, 'B', 0);
assert.equal(clockReadout(clock, 'B', 10_000).milliseconds, 50_000);
assert.equal(clockMoveAllowed(clock, 'B', 10_000), true);
clock = completeClockMove(clock, 'B', 'W', 10_000);
assert.equal(clock.black.mainMs, 70_000);
assert.equal(clockReadout(clock, 'W', 20_000).milliseconds, 50_000);
assert.equal(clockMoveAllowed(clock, 'W', 70_000), false);
clock = flagGameClock(clock, 'W');
assert.equal(clock.flaggedColor, 'W');

// Pause/resume freezes elapsed time instead of charging time while paused.
clock = createGameClock({ mode: 'fischer', mainMs: 60_000, incrementMs: 0 }, 'B', 100);
clock = pauseGameClock(clock, 5_100);
assert.equal(clockReadout(clock, 'B', 99_000).milliseconds, 55_000);
clock = resumeGameClock(clock, 99_000);
assert.equal(clockReadout(clock, 'B', 104_000).milliseconds, 50_000);

// Japanese byo-yomi: a completed move consumes whole periods only, then resets
// the per-move countdown; no unused seconds carry into the next move.
clock = createGameClock({ mode: 'byoyomi', mainMs: 10_000, periodMs: 20_000, periods: 3 }, 'B', 0);
clock = completeClockMove(clock, 'B', 'W', 35_000);
assert.equal(clock.black.periodsLeft, 2);
assert.equal(clockReadout(clock, 'B', 35_000).milliseconds, 20_000);
assert.equal(clock.black.flagged, false);

// Canadian overtime counts completed stones toward a fresh block.
clock = createGameClock({ mode: 'canadian', mainMs: 10_000, overtimeMs: 300_000, stones: 20 }, 'B', 0);
assert.match(clockReadout(clock, 'B', 70_000).detail, /^20\/20 stones/);
clock = completeClockMove(clock, 'B', 'W', 70_000);
assert.equal(clock.black.canadianMs, 240_000);
assert.equal(clock.black.canadianStonesLeft, 19);

// A move made while paused ignores wall time spent paused and still gets
// Fischer increment. Time spent before pausing is committed, not refunded.
clock = createGameClock({ mode: 'fischer', mainMs: 60_000, incrementMs: 5_000 }, 'B', 0);
clock = pauseGameClock(clock, 5_000);
assert.equal(clockReadout(clock, 'B', 90_000).milliseconds, 55_000);
clock = completeClockMove(clock, 'B', 'W', 90_000);
assert.equal(clock.black.mainMs, 60_000, 'pre-pause elapsed time is charged, pause duration is not, and the move gets its increment');
assert.equal(clock.activeColor, 'W');
assert.equal(clock.paused, true);

clock = createGameClock({ mode: 'fischer', mainMs: 60_000, incrementMs: 5_000 }, 'B', 0, { paused: true });
clock = completeClockMove(clock, 'B', 'W', 50_000);
assert.equal(clock.black.mainMs, 65_000, 'a paused clock ignores wall time while paused and awards the Fischer increment');

// A paused byo-yomi clock retains the elapsed-period count in its readout.
clock = createGameClock({ mode: 'byoyomi', mainMs: 1_000, periodMs: 20_000, periods: 3 }, 'B', 0);
clock = pauseGameClock(clock, 21_000);
assert.equal(clockReadout(clock, 'B', 90_000).milliseconds, 20_000);
assert.equal(clockReadout(clock, 'B', 90_000).detail, '2 periods left');
assert.equal(clockMoveAllowed(clock, 'B', 90_000), true);

// Pausing after all available overtime has elapsed flags the player.
clock = createGameClock({ mode: 'byoyomi', mainMs: 1_000, periodMs: 20_000, periods: 2 }, 'W', 0);
clock = pauseGameClock(clock, 41_000);
assert.equal(clock.flaggedColor, 'W');
assert.equal(clockReadout(clock, 'W', 50_000).flagged, true);

// UI-customizable clock conversion keeps every user-entered parameter.
assert.deepEqual(buildCustomClockConfig({ mode: 'fischer', mainMinutes: 35, incrementSeconds: 12 }),
  { mode: 'fischer', mainMs: 2_100_000, incrementMs: 12_000 });
assert.deepEqual(buildCustomClockConfig({ mode: 'sudden', mainMinutes: 45 }),
  { mode: 'sudden', mainMs: 2_700_000 });
assert.deepEqual(buildCustomClockConfig({ mode: 'byoyomi', mainMinutes: 60, periodSeconds: 30, periods: 5 }),
  { mode: 'byoyomi', mainMs: 3_600_000, periodMs: 30_000, periods: 5 });
assert.deepEqual(buildCustomClockConfig({ mode: 'canadian', mainMinutes: 20, canadianMinutes: 5, canadianStones: 25 }),
  { mode: 'canadian', mainMs: 1_200_000, overtimeMs: 300_000, stones: 25 });
assert.throws(() => buildCustomClockConfig({ mode: 'byoyomi', mainMinutes: 30, periodSeconds: 0, periods: 3 }), /positive period/);
assert.throws(() => buildCustomClockConfig({ mode: 'canadian', mainMinutes: 30, canadianMinutes: 5, canadianStones: 101 }), /1–100 moves/);

console.log('Fischer, byo-yomi, Canadian overtime, custom configuration, pause/resume and flag tests passed');
