// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { BROWSER_KATAGO_STRENGTHS, HUMAN_SL_DEFAULT_POLICY_TEMPERATURE, HUMAN_SL_DEFAULT_VISITS, HUMAN_SL_DEFAULT_PASS_SAFETY_SETTINGS, sampleHumanSLMove, resolveBrowserKataGoSettings } from "../lib/browser-katago.mjs";

for (const preset of Object.keys(BROWSER_KATAGO_STRENGTHS)) {
  const settings = resolveBrowserKataGoSettings({ strength: preset, visits: 450, timeMs: 27000, threads: 4 });
  assert.equal(settings.visits, 450, `${preset} must preserve the user's explicit visit budget`);
  assert.equal(settings.ms, 27000, `${preset} must not alter the time budget`);
  assert.equal(settings.threads, 4, `${preset} must not alter the thread budget`);
  assert.equal(settings.strength.visits, 0, `${preset} must not pass a second hidden visit cap to KataGo`);
  assert.equal(settings.strength.temp, BROWSER_KATAGO_STRENGTHS[preset].chosenMoveTemp);
  assert.equal(settings.strength.policyTemp, BROWSER_KATAGO_STRENGTHS[preset].policyTemp);
}
const defaultSettings = resolveBrowserKataGoSettings();
assert.equal(defaultSettings.visits, 500, "standard KataGo defaults to 500 maximum visits");
assert.equal(defaultSettings.ms, 12000, "standard KataGo defaults to a 12-second maximum search time");
assert.equal(defaultSettings.threads, 8, "the default search thread count is eight");
assert.equal(defaultSettings.strengthLabel, "Casual", "the library fallback matches the visible UI preset");
assert.equal(resolveBrowserKataGoSettings({ strength: "casual", visits: 450, timeMs: 27000 }).threads, 8, "omitted thread settings default to eight");
assert.equal(resolveBrowserKataGoSettings({ strength: "casual", visits: 450, timeMs: 27000, threads: 8 }).threads, 8);
assert.throws(() => resolveBrowserKataGoSettings({ strength: "casual", visits: 0 }), /visits must be an integer/);

// KataGo's Human SL guide recommends a one-pass raw policy sampled at full
// temperature; the browser API performs one direct policy evaluation (not MCTS).
assert.equal(HUMAN_SL_DEFAULT_POLICY_TEMPERATURE, 1.0);
assert.equal(HUMAN_SL_DEFAULT_VISITS, 1, "pure imitation defaults to one raw policy evaluation");
assert.deepEqual(HUMAN_SL_DEFAULT_PASS_SAFETY_SETTINGS, { visits: 64, timeMs: 8000, threads: 8 });
const policy = new Float32Array(82); policy[0] = 0.1; policy[1] = 0.3; policy[2] = 0.6; policy[81] = 0.99;
assert.equal(sampleHumanSLMove(policy, 9, { random: () => 0.05 }), 0, "full-temperature sampling preserves the first move's 10% weight");
assert.equal(sampleHumanSLMove(policy, 9, { random: () => 0.2 }), 1, "full-temperature sampling preserves the second move's 30% weight");
assert.equal(sampleHumanSLMove(policy, 9, { random: () => 0.6 }), 2, "full-temperature sampling preserves the third move's 60% weight");
assert.equal(sampleHumanSLMove(policy, 9, { random: () => 0.99, allowPass: false }), 2, "the pass probability is excluded after the safety check says not to pass");
assert.throws(() => sampleHumanSLMove(policy, 9, { temperature: 0 }), /temperature must be greater than 0/);
console.log("KataGo settings, full-temperature Human SL sampling and pass-safety defaults passed");
