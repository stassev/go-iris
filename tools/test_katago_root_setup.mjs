#!/usr/bin/env node
// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
// Real compiled threaded-WASM test of Go-Board-Fellow's arbitrary root-board patch.
// Run after MT=1 build: node tools/test_katago_root_setup.mjs <kataeval-mt.js> <model.gz>
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { createRequire } from 'node:module';

const fail = message => { console.error(`[root-test] FAIL: ${message}`); process.exit(1); };
const [moduleArg, modelArg, humanModelArg] = process.argv.slice(2);
if (!moduleArg || !modelArg || !humanModelArg) fail('usage: test_katago_root_setup.mjs <kataeval-mt.js> <model-b10c128.txt.gz> <b18c384nbt-humanv0.bin.gz>');
const modulePath = resolve(moduleArg), modelPath = resolve(modelArg), humanModelPath = resolve(humanModelArg);
const require = createRequire(import.meta.url);
console.log(`[root-test] Loading threaded WASM module: ${modulePath}`);
const createKata = require(modulePath);
const M = await createKata();
if (typeof M._kgeSetInitialPosition !== 'function') fail('patched C API _kgeSetInitialPosition is not exported');
if (typeof M._kgeSetRules !== 'function') fail('patched C API _kgeSetRules is not exported');
for (const [id, name] of [[0, 'Japanese'], [1, 'Chinese']]) {
  const ok = M.ccall('kgeSetRules', 'number', ['number'], [id]);
  if (!ok) fail(`kgeSetRules(${name}): ${M.ccall('kgeError', 'string', [], [])}`);
}
// Leave the initial root test on Japanese rules, then switch once more below.
M.ccall('kgeSetRules', 'number', ['number'], [0]);
if (typeof M._kgeEvalSeqKata !== 'function') fail('threaded evaluator _kgeEvalSeqKata is not exported');
M.ccall('kgeSetForceCpu', null, ['number'], [1]);
M.FS.writeFile('/gbf-root-test-model.txt.gz', new Uint8Array(readFileSync(modelPath)));
console.log('[root-test] Loading g170e b10c128 network into CPU/Eigen backend…');
const loaded = await M.ccall('kgeLoad', 'number', ['string', 'number'], ['/gbf-root-test-model.txt.gz', 9], { async: true });
if (!loaded) fail(`kgeLoad: ${M.ccall('kgeError', 'string', [], [])}`);
const modelVersion = M.ccall('kgeModelVersion', 'number', [], []);
console.log(`[root-test] Model loaded; KataGo modelVersion=${modelVersion}`);

const N = 9, HW = N * N;
const root = new Int32Array(HW);
root[2 * N + 2] = 1; // Black at C7 in Go coordinates (row-major from top).
root[6 * N + 6] = 2; // White at G3.
const rootPtr = M._malloc(HW * 4);
// The repeated-turn smoke writes three moves; allocate for the longest test branch.
const moveLocPtr = M._malloc(16 * 4), moveColPtr = M._malloc(16 * 4);
const boardPtr = M._malloc(HW * 4), policyPtr = M._malloc((HW + 1) * 4), valuePtr = M._malloc(5 * 4), ownerPtr = M._malloc(HW * 4);
M.HEAP32.set(root, rootPtr >> 2);
const setOk = M.ccall('kgeSetInitialPosition', 'number', ['number', 'number', 'number', 'number'], [rootPtr, N, 1, 0]);
if (!setOk) fail(`kgeSetInitialPosition: ${M.ccall('kgeError', 'string', [], [])}`);
console.log('[root-test] Explicit root setup accepted (2 setup stones; Black to play).');

// One legal branch move by Black at E5; White is now to play.
M.HEAP32[moveLocPtr >> 2] = 4 * N + 4;
M.HEAP32[moveColPtr >> 2] = 1;
const evalOk = await M.ccall('kgeEvalSeqKata', 'number',
  ['number','number','number','number','number','number','number','number','number'],
  [moveLocPtr, moveColPtr, 1, 2, 6.5, boardPtr, policyPtr, valuePtr, ownerPtr], { async: true });
if (!evalOk) fail(`kgeEvalSeqKata legal branch: ${M.ccall('kgeError', 'string', [], [])}`);
const board = M.HEAP32.slice(boardPtr >> 2, (boardPtr >> 2) + HW);
if (board[2 * N + 2] !== 1 || board[6 * N + 6] !== 2 || board[4 * N + 4] !== 1)
  fail(`root setup/branch replay mismatch: expected black C7 + white G3 + black E5; got ${board.filter(x => x === 1).length} black and ${board.filter(x => x === 2).length} white stones`);
const vals = M.HEAPF32.slice(valuePtr >> 2, (valuePtr >> 2) + 5);
if (![vals[0], vals[1], vals[2]].every(Number.isFinite)) fail('engine returned non-finite value probabilities');
const owner = M.HEAPF32.slice(ownerPtr >> 2, (ownerPtr >> 2) + HW);
if (owner.length !== HW || ![...owner].every(v => Number.isFinite(v) && v >= -1.001 && v <= 1.001))
  fail('direct kgeEvalSeqKata ownership head returned an incomplete or out-of-range map');
console.log(`[root-test] PASS: root stones + branch move survive real KataGo history replay; value probs=${vals.slice(0,3).map(v=>v.toFixed(4)).join(',')}`);
console.log(`[root-test] PASS: direct neural ownership head returned ${owner.length} valid white-perspective values`);

// An attempt to play on an occupied root point must be rejected rather than silently
// altering the position or feeding an invalid board into search.
M.HEAP32[moveLocPtr >> 2] = 2 * N + 2; // occupied black setup point
M.HEAP32[moveColPtr >> 2] = 1;
const illegalOk = await M.ccall('kgeEvalSeqKata', 'number',
  ['number','number','number','number','number','number','number','number','number'],
  [moveLocPtr, moveColPtr, 1, 2, 6.5, boardPtr, policyPtr, valuePtr, 0], { async: true });
if (illegalOk) fail('occupied-point branch move was unexpectedly accepted');
const error = M.ccall('kgeError', 'string', [], []);
if (!/illegal/i.test(error)) fail(`illegal move rejected with an unexpected diagnostic: ${error}`);
console.log(`[root-test] PASS: illegal branch rejected with useful error: ${error}`);
const chineseRulesOk = M.ccall('kgeSetRules', 'number', ['number'], [1]);
if (!chineseRulesOk) fail(`kgeSetRules(Chinese) after initialization: ${M.ccall('kgeError', 'string', [], [])}`);
const japaneseRulesOk = M.ccall('kgeSetRules', 'number', ['number'], [0]);
if (!japaneseRulesOk) fail(`kgeSetRules(Japanese) after initialization: ${M.ccall('kgeError', 'string', [], [])}`);
console.log('[root-test] PASS: Japanese/Chinese rules selector accepts both rules and can switch after engine initialization.');

// Load the optional rank-conditioned model through the exact production C API.
// The standard MCTS evaluator remains live for pass/tactical safety; Human SL is
// a second CPU/Eigen NNEvaluator with SGF metadata enabled.
if (typeof M._kgeLoadHumanModel !== 'function' || typeof M._kgeGetHumanPolicy !== 'function')
  fail('patched Human SL model/policy C APIs are not exported');
M.FS.writeFile('/gbf-human-sl-test-model.bin.gz', new Uint8Array(readFileSync(humanModelPath)));
console.log('[human-sl-test] Loading optional b18c384 Human SL network in Eigen CPU mode…');
const humanLoaded = await M.ccall('kgeLoadHumanModel', 'number', ['string', 'number'], ['/gbf-human-sl-test-model.bin.gz', N], { async: true });
if (!humanLoaded) fail(`kgeLoadHumanModel: ${M.ccall('kgeError', 'string', [], [])}`);
const humanPolicyPtr = M._malloc((HW + 1) * 4);
// Replay a legal one-move branch from the explicit root setup (White to play).
M.HEAP32[moveLocPtr >> 2] = 4 * N + 4;
M.HEAP32[moveColPtr >> 2] = 1;
async function queryHumanProfile(profile) {
  const ok = await M.ccall('kgeGetHumanPolicy', 'number',
    ['number','number','number','number','number','string','number'],
    [moveLocPtr, moveColPtr, 1, 2, 6.5, profile, humanPolicyPtr], { async: true });
  if (!ok) fail(`kgeGetHumanPolicy(${profile}): ${M.ccall('kgeError', 'string', [], [])}`);
  const probs = M.HEAPF32.slice(humanPolicyPtr >> 2, (humanPolicyPtr >> 2) + HW + 1);
  if (![...probs].every(Number.isFinite) || [...probs].some(v => v < 0))
    fail(`Human SL ${profile} returned negative or non-finite move probabilities`);
  const sum = probs.reduce((a, b) => a + b, 0);
  if (!(sum > 0)) fail(`Human SL ${profile} returned no positive legal move probability`);
  for (const occupied of [2 * N + 2, 6 * N + 6, 4 * N + 4])
    if (probs[occupied] !== 0) fail(`Human SL ${profile} assigned probability to occupied point ${occupied}`);
  console.log(`[human-sl-test] PASS: ${profile} produced ${probs.filter(v => v > 0).length} positive policy entries; sum=${sum.toFixed(6)}`);
  return probs;
}
const modern5k = await queryHumanProfile('rank_5k');
const modern1d = await queryHumanProfile('rank_1d');
const preaz5k = await queryHumanProfile('preaz_5k');
if (modern5k.every((v, i) => Math.abs(v - modern1d[i]) < 1e-8))
  fail('rank_5k and rank_1d unexpectedly returned identical Human SL policies; rank metadata may not be reaching the model');
if (modern5k.every((v, i) => Math.abs(v - preaz5k[i]) < 1e-8))
  console.warn('[human-sl-test] WARN: modern and pre-AlphaZero profiles match exactly for this sample position');

// Regression for the reported Firefox failure: exercise the real compiled
// dual-evaluator AsyncBot in one WASM instance over two consecutive Human SL
// turns. Each turn consists of a conventional B6/C96 pass-safety search, then
// one raw Human SL policy inference. Between them, simulate the human player's
// reply. The second pass-check is the exact operation which previously stayed
// at `searching: 0 visits` after the first Human SL move.
if (typeof M._kgeSearchBegin !== 'function' || typeof M._kgePollAll !== 'function')
  fail('threaded search polling APIs are not exported for the repeated Human SL turn test');
const ownershipToggle = M.ccall('kgeSetWantOwnership', 'number', ['number'], [0]);
if (!ownershipToggle) fail(`kgeSetWantOwnership(0): ${M.ccall('kgeError', 'string', [], [])}`);
const humanModeOff = M.ccall('kgeSetHumanSLSearch', 'number', ['string', 'number'], ['', 0]);
if (!humanModeOff) fail(`kgeSetHumanSLSearch(disabled): ${M.ccall('kgeError', 'string', [], [])}`);

const scalarsPtr = M._malloc(7 * 4), valuesPtr = M._malloc(8 * 4);
const pvOutPtr = M._malloc(32 * 4), pvVisitsOutPtr = M._malloc(32 * 4);
const candLocPtr = M._malloc(8 * 4), candVisitsPtr = M._malloc(8 * 4);
const candWrPtr = M._malloc(8 * 4), candScorePtr = M._malloc(8 * 4);
const candPriorPtr = M._malloc(8 * 4), candLcbPtr = M._malloc(8 * 4);
const candRadiusPtr = M._malloc(8 * 4), candStdevPtr = M._malloc(8 * 4);
const ownOutPtr = M._malloc(HW * 4);
const pollTypes = Array(16).fill('number');
const pollArgs = [scalarsPtr, valuesPtr, pvOutPtr, pvVisitsOutPtr, 32,
  candLocPtr, candVisitsPtr, candWrPtr, candScorePtr, candPriorPtr,
  candLcbPtr, candRadiusPtr, candStdevPtr, 8, ownOutPtr, HW];
function writeBranch(moves) {
  M.HEAP32.set(moves.map(move => move.loc), moveLocPtr >> 2);
  M.HEAP32.set(moves.map(move => move.col), moveColPtr >> 2);
}
async function runNativeSearchTurn(label, moves, toPlay, visits, timeMs, threads, minActualVisits = 1, requireExpectedStop = false) {
  writeBranch(moves);
  const searchStartedAt = Date.now();
  const begin = M.ccall('kgeSearchBegin', 'number',
    ['number','number','number','number','number','number','number','number'],
    [moveLocPtr, moveColPtr, moves.length, toPlay, 6.5, visits, timeMs, threads]);
  if (!begin) fail(`${label}: kgeSearchBegin: ${M.ccall('kgeError', 'string', [], [])}`);
  const deadline = Date.now() + 30000;
  let lastVisits = 0, done = false, best = -2;
  while (Date.now() < deadline) {
    const pollOk = M.ccall('kgePollAll', 'number', pollTypes, pollArgs);
    if (!pollOk) fail(`${label}: kgePollAll: ${M.ccall('kgeError', 'string', [], [])}`);
    const stats = M.HEAP32.slice(scalarsPtr >> 2, (scalarsPtr >> 2) + 7);
    lastVisits = stats[3]; best = stats[0]; done = stats[1] === 1;
    if (done) break;
    await new Promise(resolve => setTimeout(resolve, 60));
  }
  const searchElapsedMs = Date.now() - searchStartedAt;
  if (!done) fail(`${label}: real threaded Human SL pass-safety search did not finish in 30 seconds (last reported visits=${lastVisits}, elapsed=${searchElapsedMs}ms); this reproduces the zero-visit/pthread stall`);
  // The visit and time values are upper bounds, not minimum-work promises.
  // In particular, a completed KataGo search may legitimately return before
  // both caps (and the UI must report its actual visit count). The C API now
  // reports exact final root visits from the move callback, not a throttled
  // analysis snapshot which can lag by several callbacks.
  const snapshotDeadline = Date.now() + 1200;
  let validSnapshot = false;
  do {
    const finalPollOk = M.ccall('kgePollAll', 'number', pollTypes, pollArgs);
    if (!finalPollOk) fail(`${label}: final kgePollAll: ${M.ccall('kgeError', 'string', [], [])}`);
    const finalStats = M.HEAP32.slice(scalarsPtr >> 2, (scalarsPtr >> 2) + 7);
    lastVisits = Math.max(lastVisits, finalStats[3]);
    if (Number.isInteger(finalStats[0]) && finalStats[0] >= -1 && finalStats[0] < HW) {
      best = finalStats[0]; validSnapshot = true;
    }
    if (lastVisits >= 1 && validSnapshot) break;
    await new Promise(resolve => setTimeout(resolve, 80));
  } while (Date.now() < snapshotDeadline);
  if (!Number.isInteger(lastVisits) || lastVisits < minActualVisits)
    fail(`${label}: search completed with ${lastVisits} actual root visits; expected at least ${minActualVisits}. This may indicate a worker/search callback failure or a guided-search path that did not execute.`);
  if (!validSnapshot || !Number.isInteger(best) || best < -1 || best >= HW)
    fail(`${label}: completed search returned an invalid move result ${best}`);
  // KataGo's normal termination is based on visit/playout/time limits or an
  // explicit stop request, not a confidence threshold for the leading move.
  // Keep this diagnostic for the opt-in guided-search test only: a result well
  // below both configured caps may indicate cancellation or a limit/ABI bug.
  if (requireExpectedStop && lastVisits < visits && searchElapsedMs < Math.ceil(timeMs * 0.85))
    fail(`${label}: search completed at ${lastVisits}/${visits} visits after ${searchElapsedMs}ms/${timeMs}ms, before the visit cap and before 85% of the time budget. Normal KataGo search has no best-move-confidence stop; investigate cancellation, effective limits, or visit accounting.`);
  const stopReason = lastVisits >= visits
    ? 'visit cap reached'
    : `completed below cap (${searchElapsedMs}ms elapsed; ${timeMs}ms time cap)`;
  if (lastVisits < visits)
    console.log(`[human-sl-repeat-test] INFO: ${label} completed early at ${lastVisits}/${visits} actual root visits (${searchElapsedMs}ms elapsed; ${timeMs}ms time cap). Visit count is reported, not treated as a failed minimum-work target.`);
  console.log(`[human-sl-repeat-test] PASS: ${label} completed with a valid result (${lastVisits}/${visits} actual root visits; best=${best}; ${stopReason})`);
  return { best, visits: lastVisits, elapsedMs: searchElapsedMs };
}
async function runPassSafetyTurn(label, moves, toPlay) {
  // Mirror the production worker: every standard pass-check explicitly disables
  // the optional dual-evaluator mode. If the previous move used >1 Human SL visit,
  // this must tear down that bot and restore the ordinary single-evaluator bot.
  const disabled = M.ccall('kgeSetHumanSLSearch', 'number', ['string', 'number'], ['', 0]);
  if (!disabled) fail(`${label}: restore ordinary KataGo bot: ${M.ccall('kgeError', 'string', [], [])}`);
  return await runNativeSearchTurn(label, moves, toPlay, 64, 8000, 8);
}
async function queryHumanForBranch(moves, toPlay, label) {
  writeBranch(moves);
  const ok = await M.ccall('kgeGetHumanPolicy', 'number',
    ['number','number','number','number','number','string','number'],
    [moveLocPtr, moveColPtr, moves.length, toPlay, 6.5, 'rank_5k', humanPolicyPtr], { async: true });
  if (!ok) fail(`${label}: kgeGetHumanPolicy: ${M.ccall('kgeError', 'string', [], [])}`);
  const policy = M.HEAPF32.slice(humanPolicyPtr >> 2, (humanPolicyPtr >> 2) + HW + 1);
  const selected = policy.findIndex((probability, index) => index < HW && Number.isFinite(probability) && probability > 0);
  if (selected < 0) fail(`${label}: Human SL returned no legal non-pass policy move`);
  console.log(`[human-sl-repeat-test] PASS: ${label} returned a fresh ${policy.length}-entry policy; selected intersection ${selected}`);
  return selected;
}
const userBlackFirst = { loc: 4 * N + 4, col: 1 };
// Exercise optional stronger mode, then explicitly return to pure imitation. This
// catches a subtle regression where the dual-evaluator AsyncBot remains installed
// after visits are reduced back to one. The production path must restore a normal
// one-evaluator bot without reinitializing/leaking the standard NNEvaluator.
const strongerModeOn = M.ccall('kgeSetHumanSLSearch', 'number', ['string', 'number'], ['rank_5k', 1]);
if (!strongerModeOn) fail(`enable optional Human SL guided search: ${M.ccall('kgeError', 'string', [], [])}`);
if (process.env.KATAGO_TEST_HUMAN_SL_GUIDED_SEARCH === '1') {
  // This higher-visit path is explicitly optional and is not part of the normal
  // installation gate. The guided search has a configurable visit *and* time
  // ceiling; some positions/backends can complete below both ceilings. Its
  // standalone test therefore verifies a real completed result and actual visits,
  // not an arbitrary minimum fraction of the requested budget.
  await runNativeSearchTurn('optional higher-visit Human SL search', [userBlackFirst], 2, 64, 8000, 8, 2, true);
} else {
  console.log('[human-sl-repeat-test] SKIP optional higher-visit search: run with KATAGO_TEST_HUMAN_SL_GUIDED_SEARCH=1 to exercise it explicitly');
}
const strongerModeOff = M.ccall('kgeSetHumanSLSearch', 'number', ['string', 'number'], ['', 0]);
if (!strongerModeOff) fail(`restore pure one-visit imitation after stronger mode: ${M.ccall('kgeError', 'string', [], [])}`);
console.log('[human-sl-repeat-test] PASS: optional dual-evaluator bot disabled and standard KataGo bot restored');
const firstWhitePassCheck = await runPassSafetyTurn('first White turn', [userBlackFirst], 2);
if (firstWhitePassCheck.best === -1 && firstWhitePassCheck.visits > 50)
  console.log('[human-sl-repeat-test] first position has a pass recommendation confirmed by >50 visits; still testing the next state');
else if (firstWhitePassCheck.best === -1)
  console.log(`[human-sl-repeat-test] first pass suggestion ignored: only ${firstWhitePassCheck.visits} visits; Human SL must sample a non-pass policy move`);
const firstWhiteHumanMove = await queryHumanForBranch([userBlackFirst], 2, 'first White Human SL move');
const firstAiMove = { loc: firstWhiteHumanMove, col: 2 };

// Find a legal Black reply by trying several distant intersections through
// KataGo's actual board-history replay, not by assuming the test point is legal.
let secondBlackReply = null;
for (const loc of [8, 72, 0, 80, 4, 76, 36, 44, 18, 62]) {
  if (loc === firstAiMove.loc) continue;
  writeBranch([userBlackFirst, firstAiMove, { loc, col: 1 }]);
  const legal = await M.ccall('kgeEvalSeqKata', 'number',
    ['number','number','number','number','number','number','number','number','number'],
    [moveLocPtr, moveColPtr, 3, 2, 6.5, boardPtr, policyPtr, valuePtr, 0], { async: true });
  if (legal) { secondBlackReply = { loc, col: 1 }; break; }
}
if (!secondBlackReply) fail('could not construct a legal second Black reply for the repeated Human SL test');
const secondWhitePassCheck = await runPassSafetyTurn('second White turn after sampled Human SL move',
  [userBlackFirst, firstAiMove, secondBlackReply], 2);
if (secondWhitePassCheck.best === -1 && secondWhitePassCheck.visits > 50)
  console.log('[human-sl-repeat-test] second position has a pass recommendation confirmed by >50 visits');
else if (secondWhitePassCheck.best === -1)
  console.log(`[human-sl-repeat-test] second pass suggestion ignored: only ${secondWhitePassCheck.visits} visits; Human SL must sample a non-pass policy move`);
await queryHumanForBranch([userBlackFirst, firstAiMove, secondBlackReply], 2, 'second White Human SL move');

M._free(humanPolicyPtr);
for (const ptr of [rootPtr, moveLocPtr, moveColPtr, boardPtr, policyPtr, valuePtr, ownerPtr,
  scalarsPtr, valuesPtr, pvOutPtr, pvVisitsOutPtr, candLocPtr, candVisitsPtr,
  candWrPtr, candScorePtr, candPriorPtr, candLcbPtr, candRadiusPtr, candStdevPtr, ownOutPtr]) M._free(ptr);
console.log('[root-test] ALL ROOT-SETUP, HUMAN SL PROFILE AND TWO-CONSECUTIVE-TURN TESTS PASSED');
process.exit(0);
