// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
// Regression: Human SL must complete multiple turns in one persistent CPU worker.
// The compiled-WASM equivalent is tools/test_katago_root_setup.mjs, run by the
// clean Browser KataGo build after the actual 14-worker runtime has been linked.
import assert from "node:assert/strict";
import { createHash, webcrypto } from "node:crypto";
import { BrowserKataGo, resolveBrowserKataGoSettings, HUMAN_SL_DEFAULT_VISITS } from "../lib/browser-katago.mjs";

globalThis.crypto ||= webcrypto;
globalThis.document ||= { baseURI: "https://play.example.test/" };
globalThis.crossOriginIsolated = true;

const boardSize = 9;
const empty = Array(boardSize * boardSize).fill(0);
const board = [...empty];
board[2 * boardSize + 2] = 1;
board[6 * boardSize + 6] = 2;
const firstTurn = {
  boardSize, stones: board, initialToPlay: 1, toPlay: 2,
  moves: [{ loc: 4 * boardSize + 4, col: 1 }], komi: 6.5, rules: "japanese", handicap: 0,
};
const firstHumanMove = 11;
const secondTurn = {
  ...firstTurn,
  toPlay: 2,
  moves: [
    ...firstTurn.moves,
    { loc: firstHumanMove, col: 2 },
    { loc: 8, col: 1 },
  ],
};

const wasmBytes = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]).buffer;
const workerText = "load-human human-policy kgeSetHumanSLSearch kgeSetWantOwnership; req.owner ? oPtr : 0; owner: req.owner ? M.HEAPF32.slice; ownership: nOwn > 0 ? M.HEAPF32.slice; policySymmetrySamples: 2; pthreadPoolSize=14; pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl; new URL('kataeval-mt.js', self.location.href).href";
const moduleText = 'Module["pthreadMainScriptUrlOrBlob"]||_scriptName';
const sha = value => createHash("sha256").update(Buffer.from(value)).digest("hex");
const manifest = {
  engine: "KataGo WebGPU", threadedSearch: true,
  rulesApiVersion: "japanese-chinese-aga-v2", ownershipApiVersion: "tree-direct-nn-v2",
  humanSLSearchApiVersion: "dual-evaluator-human-search-v3-restorable", humanSLPolicySymmetrySamples: 2, humanSLDefaultMode: "raw-policy-t1", pthreadWorkerBootstrap: "module-url-v1",
  pthreadPoolSize: 14, searchThreadsMax: 8,
  threadPoolBudget: { minimumRequiredWorkers: 12, poolSize: 14 },
  modelId: "g170e-b10c128-s1141046784-d204142634", modelFormat: "katago-text-gzip",
  worker: "kata-worker.js", module: "kataeval-mt.js", wasm: "kataeval-mt.wasm", model: "model-b10c128.txt.gz",
  humanModel: "b18c384nbt-humanv0.bin.gz", humanModelBytes: 99066230, humanModelId: "b18c384nbt-humanv0",
  sha256: {
    worker: sha(workerText), module: sha(moduleText), wasm: sha(wasmBytes), model: "a".repeat(64),
    humanModel: "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5",
  },
};
const fetchImpl = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  if (name === "engine-assets.json") return { ok: true, json: async () => manifest };
  if (name === "kata-worker.js") return { ok: true, arrayBuffer: async () => new TextEncoder().encode(workerText).buffer };
  if (name === "kataeval-mt.js") return { ok: true, arrayBuffer: async () => new TextEncoder().encode(moduleText).buffer };
  if (name === "kataeval-mt.wasm") return { ok: true, arrayBuffer: async () => wasmBytes.slice(0) };
  throw new Error(`Unexpected asset request: ${name}`);
};

class RepeatedTurnWorker {
  static instances = [];
  static searchResponder = null;
  constructor(url, options) { this.url = String(url); this.options = options; this.messages = []; RepeatedTurnWorker.instances.push(this); }
  postMessage(message) {
    this.messages.push(message);
    let response;
    switch (message.type) {
      case "init": response = { backend: "CPU (Eigen)", version: 8 }; break;
      case "load-human": response = { modelId: "b18c384nbt-humanv0" }; break;
      case "strength": response = {}; break;
      case "search":
        response = RepeatedTurnWorker.searchResponder?.(message) || { best: 40, nv: message.visits, cand: [], positionMoves: message.moves };
        break;
      case "human-policy": {
        const policy = new Float32Array(boardSize * boardSize + 1);
        policy[10] = 0.25;
        policy[11] = 0.75;
        response = { policy, profile: message.profile, evaluatedMoves: message.moves };
        break;
      }
      default: throw new Error(`Unexpected worker message: ${message.type}`);
    }
    queueMicrotask(() => this.onmessage?.({ data: { id: message.id, ok: true, ...response } }));
  }
  terminate() { this.terminated = true; }
}

assert.equal(HUMAN_SL_DEFAULT_VISITS, 1, "pure human imitation remains the default");
const engine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: RepeatedTurnWorker, fetchImpl });
const firstResult = await engine.searchHuman(firstTurn, { rank: "5k", era: "modern", random: () => 0.5 });
assert.equal(firstResult.best, 11, "first move is sampled from the raw policy at full temperature");
assert.equal(firstResult.passSafetyVisits, 64, "separate pass-safety search really runs");
assert.equal(firstResult.humanPolicyQueries, 1, "one logical raw-policy query selects the move");
assert.equal(firstResult.humanPolicySymmetrySamples, 2, "default raw policy averages two symmetries");
assert.equal(firstResult.humanPolicyEvaluations, 2, "two symmetry samples are averaged before probability-proportional sampling");

const secondResult = await engine.searchHuman(secondTurn, { rank: "5k", era: "modern", random: () => 0.5 });
assert.equal(secondResult.best, 11, "second move is sampled successfully on the same engine instance");
const worker = RepeatedTurnWorker.instances[0];
assert.equal(RepeatedTurnWorker.instances.length, 1, "repeated turns must not allocate another Emscripten worker");
assert.equal(worker.messages.filter(message => message.type === "init").length, 1, "engine/pthread pool initializes once");
assert.equal(worker.messages.filter(message => message.type === "load-human").length, 1, "Human SL weights load once");
const searches = worker.messages.filter(message => message.type === "search");
const policies = worker.messages.filter(message => message.type === "human-policy");
assert.equal(searches.length, 2, "each one-visit Human SL turn performs a real 64-visit B6 pass check");
assert.ok(searches.every(message => !message.humanSLStrong), "default kyu imitation never enters the stronger dual-evaluator search path");
assert.equal(policies.length, 2, "each turn performs one fresh raw Human SL evaluation");
assert.deepEqual(searches.map(message => message.visits), [64, 64]);
assert.equal(policies[1].toPlay, 2);
assert.deepEqual(policies[1].moves, secondTurn.moves, "second policy inference receives the complete updated SGF line");
engine.close();

// Higher visit budgets select the native dual-evaluator Human SL search path.
const strongEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: RepeatedTurnWorker, fetchImpl });
const stronger = await strongEngine.searchHuman(firstTurn, {
  rank: "3d", era: "modern",
  settings: resolveBrowserKataGoSettings({ visits: 600, timeMs: 30000, threads: 8 }),
});
assert.equal(stronger.humanGuidedSearch, true);
assert.equal(stronger.requestedHumanVisits, 600);
const strongMessages = RepeatedTurnWorker.instances.at(-1).messages;
assert.equal(strongMessages.filter(message => message.type === "search").length, 1);
assert.equal(strongMessages.at(-1).humanSLStrong, true);
assert.equal(strongMessages.at(-1).visits, 600, "configured higher visit count is used by the actual Human SL search");
assert.equal(strongMessages.some(message => message.type === "human-policy"), false, "higher-visit mode must not silently fall back to one raw-policy visit");
// Switching that same engine back to one visit must send the explicit disable
// flag before the pass check; native C++ restores the ordinary one-evaluator bot.
const restored = await strongEngine.searchHuman(secondTurn, { rank: "5k", era: "modern", random: () => 0.5 });
assert.equal(restored.requestedHumanVisits, 1);
const transitionedMessages = RepeatedTurnWorker.instances.at(-1).messages;
const transitionedSearches = transitionedMessages.filter(message => message.type === "search");
assert.equal(transitionedSearches.length, 2);
assert.equal(transitionedSearches[0].humanSLStrong, true);
assert.equal(transitionedSearches[0].visits, 600);
assert.equal(transitionedSearches[1].humanSLStrong, false, "one-visit mode explicitly leaves the dual-evaluator path");
assert.equal(transitionedSearches[1].visits, 64, "one-visit mode restores the independent pass-safety search");
assert.equal(transitionedMessages.filter(message => message.type === "human-policy").length, 1, "returning to one visit samples the raw policy again");
strongEngine.close();

// A CPU/Eigen search has both a visit ceiling and a time ceiling. When the
// bounded pass-safety search finishes before 51 visits, a non-pass result can
// still be followed by the raw Human SL policy. A premature *pass* suggestion
// must be ignored until >50 visits confirm it; it must never block the move.
RepeatedTurnWorker.searchResponder = message => ({ best: -1, nv: 33, cand: [], positionMoves: message.moves });
const lowVisitPassEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: RepeatedTurnWorker, fetchImpl });
const lowVisitPass = await lowVisitPassEngine.searchHuman(firstTurn, { rank: "5k", era: "modern", random: () => 0.5 });
assert.equal(lowVisitPass.best, 11, "a pass suggested after only 33 visits is ignored; Human SL supplies the ordinary move");
assert.equal(lowVisitPass.passSafetyVisits, 33);
assert.equal(lowVisitPass.humanPassGuardCandidate, true);
assert.equal(lowVisitPass.humanPassGuardInsufficientVisits, true);
assert.equal(lowVisitPass.humanPassGuard, false);
assert.equal(RepeatedTurnWorker.instances.at(-1).messages.filter(message => message.type === "human-policy").length, 1);
lowVisitPassEngine.close();

// Exactly 51 visits is enough to confirm KataGo's pass recommendation. In that
// case the policy is intentionally not queried and the engine passes.
RepeatedTurnWorker.searchResponder = message => ({ best: -1, nv: 51, cand: [], positionMoves: message.moves });
const confirmedPassEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: RepeatedTurnWorker, fetchImpl });
const confirmedPass = await confirmedPassEngine.searchHuman(firstTurn, { rank: "5k", era: "modern", random: () => 0.5 });
assert.equal(confirmedPass.best, -1, "a pass recommendation at 51 visits is accepted");
assert.equal(confirmedPass.humanPassGuard, true);
assert.equal(confirmedPass.humanPassGuardConfirmed, true);
assert.equal(confirmedPass.passSafetyVisits, 51);
assert.equal(RepeatedTurnWorker.instances.at(-1).messages.filter(message => message.type === "human-policy").length, 0,
  "a confirmed pass does not waste an unnecessary raw-policy evaluation");
confirmedPassEngine.close();
RepeatedTurnWorker.searchResponder = null;

console.log("Human SL repeated-turn, bounded pass-safety, pass confirmation, worker reuse and configurable-visit regression tests passed");
