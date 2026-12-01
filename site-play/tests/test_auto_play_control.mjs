// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { autoPlayControlState } from "../auto-play-control.mjs";

assert.deepEqual(autoPlayControlState({}), { label: "No AI player", disabled: true, action: "none" });
assert.deepEqual(autoPlayControlState({ hasAiPlayer: true, paused: true, moveCount: 0 }),
  { label: "Start AI", disabled: false, action: "resume" }, "new games begin paused at the opening position");
assert.deepEqual(autoPlayControlState({ hasAiPlayer: true, paused: true, moveCount: 9 }),
  { label: "Resume AI", disabled: false, action: "resume" }, "paused games resume from their current position");
assert.deepEqual(autoPlayControlState({ hasAiPlayer: true, paused: false, moveCount: 4 }),
  { label: "Pause AI", disabled: false, action: "pause" });
assert.deepEqual(autoPlayControlState({ hasAiPlayer: true, paused: true, busy: true, searchKind: "ai", moveCount: 4 }),
  { label: "Pause AI", disabled: false, action: "pause" }, "Pause remains enabled during an in-flight AI search even if it began as a manual move");
assert.deepEqual(autoPlayControlState({ hasAiPlayer: true, paused: true, busy: true, searchKind: "ai-stopping", moveCount: 4 }),
  { label: "Resume AI", disabled: true, action: "wait" }, "the button is temporarily disabled while Stop is being acknowledged");
assert.deepEqual(autoPlayControlState({ hasAiPlayer: true, paused: false, busy: true, searchKind: "analysis-all", moveCount: 4 }),
  { label: "Pause AI", disabled: true, action: "wait" }, "analysis does not expose AI pause while the worker is occupied");
console.log("Players-panel Start/Pause/Resume AI state and in-flight interruption rules passed");
