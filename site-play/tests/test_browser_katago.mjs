// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { createHash, webcrypto } from "node:crypto";
import { appendGameTreeMove, createGameTree } from "../lib/go-game.mjs";
import { encodeKataGoPosition } from "../lib/browser-katago.mjs";
import { BrowserKataGo, resolveBrowserKataGoSettings } from "../lib/browser-katago.mjs";

globalThis.crypto ||= webcrypto;
globalThis.document ||= { baseURI: "https://play.example.test/" };
globalThis.crossOriginIsolated = true;

const board = Array.from({ length: 9 }, () => Array(9).fill("."));
board[0][0] = "X"; board[8][8] = "O";
const tree = createGameTree(board, "B");
const position = {
  boardSize: 9, stones: tree.nodes[0].board.flat().map(v => v === "X" ? 1 : v === "O" ? 2 : 0),
  initialToPlay: 1, toPlay: 1, moves: [], komi: 6.5, rules: "japanese", handicap: 0,
};

// AGA pass pairs are procedural endgame offers, not KataGo territory-cleanup
// moves. The actual game tree/SGF retains them, but the engine position strips
// each complete pair so a resumed game can keep playing normally.
{
  const agaTree = createGameTree(Array.from({ length: 9 }, () => Array(9).fill(".")), "B");
  appendGameTreeMove(agaTree, "B", null, "AGA first pass");
  appendGameTreeMove(agaTree, "W", null, "AGA second pass");
  const offered = encodeKataGoPosition(agaTree, agaTree.currentId, 7.5, "aga-territory");
  assert.deepEqual(offered.moves, [], "the current AGA two-pass offer must not trigger KataGo's territory cleanup phase");
  assert.equal(offered.initialToPlay, offered.toPlay, "removing a complete pass pair preserves the side to play");
  assert.equal(agaTree.nodes.filter(node => node.id !== agaTree.rootId).length, 2,
    "the original game tree still retains both procedural passes");

  const resumed = createGameTree(Array.from({ length: 9 }, () => Array(9).fill(".")), "B");
  appendGameTreeMove(resumed, "B", null, "AGA first pass");
  const resumePair = appendGameTreeMove(resumed, "W", null, "AGA second pass");
  resumePair.agaDisputeResumed = true;
  appendGameTreeMove(resumed, "B", [4, 4], "resumed AGA play");
  const resumedPosition = encodeKataGoPosition(resumed, resumed.currentId, 7.5, "aga-area");
  assert.deepEqual(resumedPosition.moves, [{ loc: 4 * 9 + 4, col: 1 }],
    "a completed AGA offer is omitted from engine history while resumed moves remain");
  assert.equal(resumedPosition.toPlay, 2);

  const external = createGameTree(Array.from({ length: 9 }, () => Array(9).fill(".")), "B");
  appendGameTreeMove(external, "B", null, "foreign SGF first pass");
  appendGameTreeMove(external, "W", null, "foreign SGF second pass");
  appendGameTreeMove(external, "B", [2, 2], "foreign SGF resumed line without XAD");
  assert.deepEqual(encodeKataGoPosition(external, external.currentId, 7.5, "aga-territory").moves,
    [{ loc: 2 * 9 + 2, col: 1 }],
    "external SGFs without the application's XAD property still omit a complete AGA pass pair");

  const threePasses = createGameTree(Array.from({ length: 9 }, () => Array(9).fill(".")), "W");
  appendGameTreeMove(threePasses, "W", null, "first AGA pass");
  appendGameTreeMove(threePasses, "B", null, "second AGA pass");
  appendGameTreeMove(threePasses, "W", null, "Rule 11 final White pass");
  const finalPosition = encodeKataGoPosition(threePasses, threePasses.currentId, 0.5, "aga-area");
  assert.deepEqual(finalPosition.moves, [{ loc: -1, col: 2 }],
    "non-overlapping pair removal must retain a separate final White pass after W-B");
  assert.equal(finalPosition.toPlay, 1);

  const japaneseTree = createGameTree(Array.from({ length: 9 }, () => Array(9).fill(".")), "B");
  appendGameTreeMove(japaneseTree, "B", null, "Japanese first pass");
  appendGameTreeMove(japaneseTree, "W", null, "Japanese second pass");
  assert.deepEqual(encodeKataGoPosition(japaneseTree, japaneseTree.currentId, 6.5, "japanese").moves,
    [{ loc: -1, col: 1 }, { loc: -1, col: 2 }],
    "Japanese pass history must remain intact for KataGo's native territory cleanup phase");
}

const casual = resolveBrowserKataGoSettings({ strength: "casual", visits: 450, timeMs: 30000, threads: 4 });
const club = resolveBrowserKataGoSettings({ strength: "club", visits: 450, timeMs: 30000, threads: 4 });
assert.deepEqual({ visits: casual.visits, ms: casual.ms, threads: casual.threads }, { visits: 450, ms: 30000, threads: 4 });
assert.deepEqual({ visits: club.visits, ms: club.ms, threads: club.threads }, { visits: 450, ms: 30000, threads: 4 });
assert.equal(casual.strength.visits, 0, "strength preset must not install a hidden 250-visit cap");
assert.equal(club.strength.visits, 0, "all presets leave the explicit budget in control");
assert.notEqual(casual.strength.temp, club.strength.temp, "presets still change move-selection behavior");

const wasmBytes = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]).buffer;
const jsText = '/* fake emscripten module */ Module["pthreadMainScriptUrlOrBlob"]||_scriptName';
const workerText = "function standardModelPath(netFile, netFormat) { const binary = netFormat === 'katago-binary-gzip'; const text = netFormat === 'katago-text-gzip'; if (binary && new URL(netFile, self.location.href).pathname.endsWith('.bin.gz')) return '/model.bin.gz'; if (text && new URL(netFile, self.location.href).pathname.endsWith('.txt.gz')) return '/model.txt.gz'; throw new Error('KataGo model format and filename do not match'); } M.FS.writeFile(modelPath, new Uint8Array()); M.ccall('kgeLoad', 'number', ['string', 'number'], [modelPath, N]); importScripts('kataeval-mt.js'); const pthreadMainScriptUrl = new URL('kataeval-mt.js', self.location.href).href; pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl; // load-human human-policy kgeSetHumanSLSearch kgeSetWantOwnership; req.owner ? oPtr : 0; owner: req.owner ? M.HEAPF32.slice; ownership: nOwn > 0 ? M.HEAPF32.slice; policySymmetrySamples: 2";
const digest = value => createHash("sha256").update(Buffer.from(value)).digest("hex");
const manifest = {
  engine: "KataGo WebGPU", threadedSearch: true, rulesApiVersion: "japanese-chinese-aga-v2",
  ownershipApiVersion: "tree-direct-nn-v2", areaOfInterestApiVersion: "one-ply-root-allow-moves-v1", standardModelLoader: "suffix-aware-v1", humanSLSearchApiVersion: "dual-evaluator-human-search-v3-restorable", humanSLPolicySymmetrySamples: 2, humanSLDefaultMode: "raw-policy-t1", pthreadWorkerBootstrap: "module-url-v1",
  pthreadPoolSize: 14, searchThreadsMax: 8, threadPoolBudget: { minimumRequiredWorkers: 12, poolSize: 14 },
  modelId: "g170e-b10c128-s1141046784-d204142634", modelFormat: "katago-text-gzip",
  worker: "kata-worker.js", module: "kataeval-mt.js", wasm: "kataeval-mt.wasm", model: "model-b10c128.txt.gz",
  sha256: {
    worker: digest(Buffer.from(workerText)), module: digest(Buffer.from(jsText)),
    wasm: digest(wasmBytes), model: "a".repeat(64),
  },
};
const fetchImpl = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  if (name === "engine-assets.json") return { ok: true, json: async () => manifest };
  if (name === "kata-worker.js") return { ok: true, arrayBuffer: async () => new TextEncoder().encode(workerText).buffer };
  if (name === "kataeval-mt.wasm") return { ok: true, arrayBuffer: async () => wasmBytes.slice(0) };
  if (name === "kataeval-mt.js") return { ok: true, arrayBuffer: async () => new TextEncoder().encode(jsText).buffer };
  throw new Error(`Unexpected engine asset request: ${name}`);
};

class FakeWorker {
  static instances = [];
  constructor(url, options) { this.url = String(url); this.options = options; this.sent = []; this.modelVersion = 8; FakeWorker.instances.push(this); }
  postMessage(message) {
    this.sent.push(message);
    if (message.type === "init")
      queueMicrotask(() => this.onmessage?.({ data: { id: message.id, ok: true, backend: "CPU (Eigen)", version: this.modelVersion } }));
    else if (message.type === "strength")
      queueMicrotask(() => this.onmessage?.({ data: { id: message.id, ok: true } }));
    else if (message.type === "search") {
      const response = { id: message.id, ok: true, best: 40, nv: message.visits, cand: [] };
      if (message.wantOwnership && !this.omitSearchOwnership) response.ownership = new Float32Array(81).fill(0.25);
      queueMicrotask(() => this.onmessage?.({ data: response }));
    }
    else if (message.type === "eval") {
      assert.equal(message.owner, true, "direct fallback must explicitly request the neural ownership head");
      const response = { id: message.id, ok: true, owner: new Float32Array(81).fill(-0.4) };
      queueMicrotask(() => this.onmessage?.({ data: response }));
    }
  }
  terminate() { this.terminated = true; }
}

const engine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker, fetchImpl });
const ownershipResult = await engine.search(position, { settings: casual, noPonder: true, wantOwnership: true, allowedRootMoves: [0, 2, 4] });
assert.equal(ownershipResult.best, 40);
assert.equal(ownershipResult.nv, 450);
assert.ok(ownershipResult.ownership instanceof Float32Array);
assert.equal(ownershipResult.ownership.length, 81);
assert.ok(ownershipResult.ownership.every(value => value === 0.25));
const worker = FakeWorker.instances[0];
assert.equal(worker.sent[0].type, "init");
assert.equal(worker.sent[1].type, "strength");
assert.deepEqual({ visits: worker.sent[1].visits, temp: worker.sent[1].temp, policyTemp: worker.sent[1].policyTemp }, { visits: 0, temp: 0.25, policyTemp: 1.18 });
assert.equal(worker.sent[2].type, "search");
assert.equal(worker.sent[2].visits, 450, "the configured 450 visits reaches the WASM worker unchanged");
assert.equal(worker.sent[2].ms, 30000);
assert.equal(worker.sent[2].threads, 4);
assert.equal(worker.sent[2].wantOwnership, true);
assert.deepEqual(worker.sent[2].allowedRootMoves, [0, 2, 4], "board-area root moves reach the native Worker ABI unchanged");

await engine.search(position, { settings: club, noPonder: true });
assert.equal(worker.sent[3].type, "strength");
assert.deepEqual({ visits: worker.sent[3].visits, temp: worker.sent[3].temp, policyTemp: worker.sent[3].policyTemp }, { visits: 0, temp: 0.1, policyTemp: 1.07 });
assert.equal(worker.sent[4].wantOwnership, false, "ordinary searches disable the expensive ownership output");
assert.deepEqual(worker.sent[4].allowedRootMoves, [], "ordinary searches clear any prior area restriction");
engine.close();

// Old compiled assets remain usable for normal analysis, but an area request
// must fail clearly rather than silently searching the whole board.
const legacyAreaManifest = { ...manifest };
delete legacyAreaManifest.areaOfInterestApiVersion;
const legacyAreaFetch = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  if (name === "engine-assets.json") return { ok: true, json: async () => legacyAreaManifest };
  return fetchImpl(url);
};
const legacyAreaEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker, fetchImpl: legacyAreaFetch });
await assert.rejects(
  () => legacyAreaEngine.search(position, { settings: casual, allowedRootMoves: [0, 1] }),
  /Board-area analysis needs the native KataGo area-of-interest API.*setup_browser_katago\.sh/,
);
legacyAreaEngine.close();

// TF3 uses a different binary-gzip asset name/format and requires the
// model-version-17 transformer-capable WASM runtime. Verify the URL, SHA and
// hard version gate with the exact worker init handshake.
const tf3Manifest = {
  ...manifest,
  activeModelId: "tf3b11c768",
  model: "model-tf3-b11c768.bin.gz",
  modelFormat: "katago-binary-gzip",
  sha256: { ...manifest.sha256, model: "f".repeat(64) },
};
const tf3Fetch = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  if (name === "engine-assets.json") return { ok: true, json: async () => tf3Manifest };
  return fetchImpl(url);
};
class Tf3Worker extends FakeWorker {
  constructor(url, options) { super(url, options); this.modelVersion = 17; }
}
const tf3Engine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: Tf3Worker, fetchImpl: tf3Fetch });
const tf3Ready = await tf3Engine.initialize(19);
assert.equal(tf3Ready.networkId, "tf3b11c768");
assert.equal(tf3Ready.modelVersion, 17);
const tf3Init = Tf3Worker.instances.at(-1).sent.find(message => message.type === "init");
assert.match(tf3Init.netFile, /model-tf3-b11c768\.bin\.gz$/);
assert.equal(tf3Init.netSha256, "f".repeat(64));
assert.equal(tf3Init.netFormat, "katago-binary-gzip");

tf3Engine.close();

// TF3 must not reach kgeLoad through a stale worker that hardcodes the text-float path.
const staleTf3Manifest = { ...tf3Manifest };
delete staleTf3Manifest.standardModelLoader;
const staleTf3Fetch = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  if (name === "engine-assets.json") return { ok: true, json: async () => staleTf3Manifest };
  return fetchImpl(url);
};
const staleTf3Engine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: Tf3Worker, fetchImpl: staleTf3Fetch });
await assert.rejects(() => staleTf3Engine.initialize(19), /patch_existing_browser_katago_assets.py/);
staleTf3Engine.close();

class TooOldTf3Worker extends FakeWorker {
  constructor(url, options) { super(url, options); this.modelVersion = 16; }
}
const tooOldTf3Engine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: TooOldTf3Worker, fetchImpl: tf3Fetch });
await assert.rejects(() => tooOldTf3Engine.initialize(19), /requires KataGo model version 17 or newer/);
assert.equal(TooOldTf3Worker.instances.at(-1).terminated, true, "a runtime that cannot load TF3 is closed cleanly");

class SearchWithoutOwnershipWorker extends FakeWorker {
  constructor(url, options) { super(url, options); this.omitSearchOwnership = true; }
}
const fallbackEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: SearchWithoutOwnershipWorker, fetchImpl });
const fallbackResult = await fallbackEngine.search(position, { settings: casual, noPonder: true, wantOwnership: true });
assert.ok(fallbackResult.ownership instanceof Float32Array);
assert.equal(fallbackResult.ownership.length, 81);
assert.ok(fallbackResult.ownership.every(value => Math.abs(value + 0.4) < 1e-6));
assert.equal(fallbackResult.ownershipSource, "direct-neural", "missing tree ownership must fall back to the direct neural head");
assert.match(fallbackResult.ownershipFallbackReason, /Tree snapshot contained 0 of 81/);
const fallbackWorker = SearchWithoutOwnershipWorker.instances.at(-1);
assert.deepEqual(fallbackWorker.sent.map(message => message.type), ["init", "strength", "search", "eval"]);
assert.equal(fallbackWorker.sent[3].owner, true);
assert.equal(fallbackWorker.sent[3].boardSize, 9);
fallbackEngine.close();

// Standard KataGo remains usable with the v2.0.5-era 10-worker runtime.
// The dual-evaluator Human SL API is a mode-specific requirement, not a
// prerequisite for ordinary searches. Human SL must still reject that runtime.
const legacyStandardWorkerText = workerText
  .replace(" kgeSetHumanSLSearch", "")
  .replace(" policySymmetrySamples: 2", "");
const legacyStandardManifest = { ...manifest,
  pthreadPoolSize: 10,
  threadPoolBudget: {},
  sha256: { ...manifest.sha256, worker: digest(Buffer.from(legacyStandardWorkerText)) },
};
delete legacyStandardManifest.humanSLSearchApiVersion;
delete legacyStandardManifest.humanSLPolicySymmetrySamples;
delete legacyStandardManifest.humanSLDefaultMode;
const legacyStandardFetch = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  if (name === "engine-assets.json") return { ok: true, json: async () => legacyStandardManifest };
  if (name === "kata-worker.js") return { ok: true, arrayBuffer: async () => new TextEncoder().encode(legacyStandardWorkerText).buffer };
  return fetchImpl(url);
};
const legacyStandardEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker, fetchImpl: legacyStandardFetch });
const legacyStandardResult = await legacyStandardEngine.search(position, { settings: casual, noPonder: true });
assert.equal(legacyStandardResult.best, 40, "ordinary KataGo search should work on the v2.0.5 10-worker runtime");
assert.equal(FakeWorker.instances.at(-1).sent.find(message => message.type === "search").visits, 450);
await assert.rejects(
  () => legacyStandardEngine.initialize(9, { mode: "human" }),
  /Human SL requires the lazy dual-evaluator search and two-symmetry raw-policy runtime/,
  "the older runtime must be rejected only when Human SL is selected",
);
legacyStandardEngine.close();

// A manifest can be stale or incorrectly advertise Human SL support. Standard
// mode still starts, but a subsequent mode switch must inspect the actual
// worker source capabilities before reusing the already-running CPU worker.
const mismatchedHumanManifest = { ...manifest,
  sha256: { ...manifest.sha256, worker: digest(Buffer.from(legacyStandardWorkerText)) },
};
const mismatchedHumanFetch = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  if (name === "engine-assets.json") return { ok: true, json: async () => mismatchedHumanManifest };
  if (name === "kata-worker.js") return { ok: true, arrayBuffer: async () => new TextEncoder().encode(legacyStandardWorkerText).buffer };
  return fetchImpl(url);
};
const mismatchedHumanEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker, fetchImpl: mismatchedHumanFetch });
await mismatchedHumanEngine.initialize(9);
await assert.rejects(
  () => mismatchedHumanEngine.initialize(9, { mode: "human" }),
  /initialized standard KataGo worker does not expose the current lazy Human SL worker handlers/,
  "Human SL reuse must validate worker capabilities as well as manifest metadata",
);
mismatchedHumanEngine.close();

// A deployment whose worker has only tree ownership must be rejected clearly;
// otherwise the UI could claim a direct fallback that the worker cannot fulfill.
const legacyWorkerText = workerText.replace("req.owner ? oPtr : 0; owner: req.owner ? M.HEAPF32.slice; ", "");
const legacyManifest = { ...manifest, sha256: { ...manifest.sha256, worker: digest(Buffer.from(legacyWorkerText)) } };
const legacyFetch = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  if (name === "engine-assets.json") return { ok: true, json: async () => legacyManifest };
  if (name === "kata-worker.js") return { ok: true, arrayBuffer: async () => new TextEncoder().encode(legacyWorkerText).buffer };
  return fetchImpl(url);
};
const legacyEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker, fetchImpl: legacyFetch });
await assert.rejects(() => legacyEngine.initialize(9), /lacks the direct neural ownership fallback/);
legacyEngine.close();

// Human SL defaults: one direct raw-policy evaluation at T=1, plus only the
// documented >50-visit B6 pass guard. The user-facing Human SL visit setting is 1.
class HumanSLWorker extends FakeWorker {
  postMessage(message) {
    if (message.type === "load-human") {
      this.sent.push(message);
      queueMicrotask(() => this.onmessage?.({ data: { id: message.id, ok: true, modelId: "b18c384nbt-humanv0" } }));
      return;
    }
    if (message.type === "human-policy") {
      this.sent.push(message);
      const policy = new Float32Array(82);
      policy[10] = 0.25; policy[11] = 0.75;
      queueMicrotask(() => this.onmessage?.({ data: { id: message.id, ok: true, policy, profile: message.profile } }));
      return;
    }
    super.postMessage(message);
  }
}
const humanManifest = {
  ...manifest,
  humanModel: "b18c384nbt-humanv0.bin.gz",
  humanModelBytes: 99066230,
  humanModelId: "b18c384nbt-humanv0",
  sha256: { ...manifest.sha256, humanModel: "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5" },
};
const humanFetch = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  if (name === "engine-assets.json") return { ok: true, json: async () => humanManifest };
  return fetchImpl(url);
};
const humanEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: HumanSLWorker, fetchImpl: humanFetch });
const humanResult = await humanEngine.searchHuman(position, { rank: "5k", era: "modern", random: () => 0.5 });
assert.equal(humanResult.best, 11, "a full-temperature draw at 0.5 follows the raw 25%/75% policy weights");
assert.equal(humanResult.humanPolicyQueries, 1, "the human-style move uses one logical raw-policy query");
assert.equal(humanResult.humanPolicySymmetrySamples, 2, "the raw policy averages the documented two symmetries");
assert.equal(humanResult.humanPolicyEvaluations, 2, "two symmetry evaluations are averaged before sampling");
assert.equal(humanResult.humanPolicyTemperature, 1.0, "human policy uses full temperature");
const humanWorker = HumanSLWorker.instances.at(-1);
assert.deepEqual(humanWorker.sent.map(message => message.type), ["init", "load-human", "strength", "search", "human-policy"]);
assert.deepEqual({ visits: humanWorker.sent[3].visits, ms: humanWorker.sent[3].ms, threads: humanWorker.sent[3].threads }, { visits: 64, ms: 8000, threads: 8 }, "the separate pass-safety budget remains independent of the 1-visit Human SL setting");
assert.equal(humanWorker.sent[4].profile, "rank_5k");

// Regression for the reported second-turn stall: after a sampled Human SL move,
// a fresh move request must run a new pass-safety search and policy evaluation
// on the same live worker. No tree state from the externally sampled move may
// be assumed reusable by the browser adapter.
const secondPosition = {
  ...position, toPlay: 2, moves: [{ loc: 40, col: 1 }],
};
const secondHumanResult = await humanEngine.searchHuman(secondPosition, { rank: "5k", era: "modern", random: () => 0.5 });
assert.equal(secondHumanResult.best, 11);
assert.equal(humanWorker.sent.filter(message => message.type === "search").length, 2, "each Human SL turn performs its own pass-safety search");
assert.equal(humanWorker.sent.filter(message => message.type === "human-policy").length, 2, "each Human SL turn performs one fresh raw-policy evaluation");
assert.equal(humanWorker.sent.at(-1).toPlay, 2, "second policy evaluation uses the new side to play");
humanEngine.close();

// More than one Human SL visit switches to native dual-evaluator guided search;
// the requested budget is used for the actual Human SL search, not the pass guard.
const strongEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: HumanSLWorker, fetchImpl: humanFetch });
const strongResult = await strongEngine.searchHuman(position, {
  rank: "3d", era: "modern", settings: resolveBrowserKataGoSettings({ visits: 800, timeMs: 45000, threads: 8 }),
});
assert.equal(strongResult.humanGuidedSearch, true);
assert.equal(strongResult.requestedHumanVisits, 800);
const strongWorker = HumanSLWorker.instances.at(-1);
assert.deepEqual(strongWorker.sent.map(message => message.type), ["init", "load-human", "strength", "search"]);
assert.equal(strongWorker.sent.at(-1).visits, 800);
assert.equal(strongWorker.sent.at(-1).humanSLStrong, true);
assert.equal(strongWorker.sent.at(-1).humanSLProfile, "rank_3d");
strongEngine.close();

// Switching from ordinary KataGo to Human SL on an already-running CPU
// worker must not reboot the Emscripten pthread pool. This is the real user
// path when they change White/Black to Human SL during an ongoing game.
const cpuReuseEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: HumanSLWorker, fetchImpl: humanFetch });
const ordinaryBeforeHuman = await cpuReuseEngine.search(position, { settings: casual, noPonder: true });
assert.equal(ordinaryBeforeHuman.best, 40);
const workerCountBeforeHuman = HumanSLWorker.instances.length;
const reuseResult = await cpuReuseEngine.searchHuman(position, { rank: "5k", era: "modern", random: () => 0.5 });
assert.equal(reuseResult.best, 11);
assert.equal(HumanSLWorker.instances.length, workerCountBeforeHuman, "CPU standard→Human SL transition reuses the existing worker and pthread pool");
const reusedWorker = HumanSLWorker.instances.at(-1);
assert.equal(reusedWorker.sent.filter(message => message.type === "init").length, 1, "no second Emscripten init is sent when switching to Human SL");
assert.deepEqual(reusedWorker.sent.map(message => message.type), ["init", "strength", "search", "load-human", "strength", "search", "human-policy"]);
cpuReuseEngine.close();

class HumanPassWorker extends HumanSLWorker {
  postMessage(message) {
    if (message.type === "search") {
      this.sent.push(message);
      queueMicrotask(() => this.onmessage?.({ data: { id: message.id, ok: true, best: -1, nv: message.visits, cand: [] } }));
      return;
    }
    super.postMessage(message);
  }
}
const passEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: HumanPassWorker, fetchImpl: humanFetch });
const passResult = await passEngine.searchHuman(position, { rank: "5k", era: "modern", random: () => 0.5 });
assert.equal(passResult.best, -1, "the conventional B6 safety search's pass result is respected");
assert.equal(passResult.passSafetyVisits, 64);
assert.equal(passResult.humanPassGuardConfirmed, true);
assert.equal(HumanPassWorker.instances.at(-1).sent.some(message => message.type === "human-policy"), false, "do not sample the raw policy when the safety guard identifies a pass after more than 50 visits");
passEngine.close();

// A time-limited B6 pass check may finish below 51 visits. In that case the
// candidate pass must be ignored and a non-pass move must still come from the
// raw Human SL policy. The same rule applies when a partial search recommends
// an ordinary move: it never gets to choose the Human SL move.
class PartialPassWorker extends HumanSLWorker {
  constructor(url, options) { super(url, options); this.partialBest = -1; this.partialVisits = 33; }
  postMessage(message) {
    if (message.type === "search") {
      this.sent.push(message);
      queueMicrotask(() => this.onmessage?.({ data: { id: message.id, ok: true, best: this.partialBest, nv: this.partialVisits, cand: [] } }));
      return;
    }
    super.postMessage(message);
  }
}
const lowVisitPassEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: PartialPassWorker, fetchImpl: humanFetch });
const lowVisitPassResult = await lowVisitPassEngine.searchHuman(position, { rank: "5k", era: "modern", random: () => 0.5 });
assert.equal(lowVisitPassResult.best, 11, "a 33-visit pass candidate must not override the sampled non-pass Human SL move");
assert.equal(lowVisitPassResult.passSafetyVisits, 33);
assert.equal(lowVisitPassResult.humanPassGuardCandidate, true);
assert.equal(lowVisitPassResult.humanPassGuardInsufficientVisits, true);
assert.equal(PartialPassWorker.instances.at(-1).sent.some(message => message.type === "human-policy"), true);
lowVisitPassEngine.close();

const partialOrdinaryEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: PartialPassWorker, fetchImpl: humanFetch });
await partialOrdinaryEngine.initialize(9, { mode: "human" });
const partialWorker = PartialPassWorker.instances.at(-1);
partialWorker.partialBest = 40;
const partialOrdinaryResult = await partialOrdinaryEngine.searchHuman(position, { rank: "5k", era: "modern", random: () => 0.5 });
assert.equal(partialOrdinaryResult.best, 11, "an under-budget KataGo ordinary move must never be substituted for a Human SL policy move");
assert.equal(partialOrdinaryResult.passSafetyVisits, 33);
assert.equal(partialOrdinaryResult.humanPassGuardCandidate, false);
assert.equal(partialWorker.sent.some(message => message.type === "human-policy"), true);
partialOrdinaryEngine.close();

class ZeroVisitPassWorker extends HumanSLWorker {
  postMessage(message) {
    if (message.type === "search") {
      this.sent.push(message);
      queueMicrotask(() => this.onmessage?.({ data: { id: message.id, ok: true, best: -1, nv: 0, cand: [] } }));
      return;
    }
    super.postMessage(message);
  }
}
const zeroVisitEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: ZeroVisitPassWorker, fetchImpl: humanFetch });
await assert.rejects(
  () => zeroVisitEngine.searchHuman(position, { rank: "5k", era: "modern", random: () => 0.5 }),
  /pass-safety search returned 0 visits.*did not complete a usable result/,
  "a zero-visit safety search is a real failure and must not be papered over with raw-policy sampling",
);
assert.equal(ZeroVisitPassWorker.instances.at(-1).sent.some(message => message.type === "human-policy"), false);
zeroVisitEngine.close();

console.log("Play Browser KataGo settings, ownership, Human SL full-temperature policy sampling, pass-safety thresholds and low-visit fallbacks passed");

// A v2.1.5 10-worker binary cannot safely host the dual Human SL evaluators,
// AsyncBot, analysis callback and eight-way search simultaneously. Reject it
// only when Human SL is selected; standard KataGo can use the same runtime.
const undersizedManifest = { ...manifest, pthreadPoolSize: 10, threadPoolBudget: { minimumRequiredWorkers: 12, poolSize: 10 } };
const undersizedFetch = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  if (name === "engine-assets.json") return { ok: true, json: async () => undersizedManifest };
  return fetchImpl(url);
};
const undersizedEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker, fetchImpl: undersizedFetch });
await assert.rejects(() => undersizedEngine.initialize(9, { mode: "human" }), /Human SL requires the 14-worker pthread pool/);
undersizedEngine.close();

// B18, B20, B28 and B40 are real supported engine selections, not UI-only network
// names. Each one must reach the worker with its matching filename/format and
// be rejected when the runtime cannot load the declared architecture version.
for (const model of [
  { id: "b18c384nbt", file: "model-b18c384nbt.bin.gz", min: 14, version: 14 },
  { id: "b20c256", file: "model-b20c256x2.bin.gz", min: 8, version: 8 },
  { id: "b28c512nbt", file: "model-b28c512nbt.bin.gz", min: 15, version: 15 },
  { id: "b40c768nbt", file: "model-b40c768nbt.bin.gz", min: 15, version: 15 },
]) {
  class VersionedWorker extends FakeWorker {
    constructor(url, options) { super(url, options); this.modelVersion = model.version; }
  }
  const selectedManifest = {
    ...manifest,
    activeModelId: model.id,
    model: model.file,
    modelFormat: "katago-binary-gzip",
    modelMinVersion: model.min,
    sha256: { ...manifest.sha256, model: "b".repeat(64) },
  };
  const selectedFetch = async url => {
    const name = new URL(url).pathname.split("/").at(-1);
    if (name === "engine-assets.json") return { ok: true, json: async () => selectedManifest };
    return fetchImpl(url);
  };
  const selectedEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: VersionedWorker, fetchImpl: selectedFetch });
  const ready = await selectedEngine.initialize(9);
  assert.equal(ready.modelVersion, model.version);
  assert.equal(selectedEngine.activeNetworkId, model.id);
  const init = VersionedWorker.instances.at(-1).sent[0];
  assert.equal(init.netFormat, "katago-binary-gzip");
  assert.equal(init.netFile, new URL(model.file, "https://play.example.test/engine/").href);
  selectedEngine.close();

  if (model.min > 8) {
    class TooOldWorker extends FakeWorker {
      constructor(url, options) { super(url, options); this.modelVersion = model.min - 1; }
    }
    const tooOldEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: TooOldWorker, fetchImpl: selectedFetch });
    await assert.rejects(() => tooOldEngine.initialize(9), new RegExp(`requires KataGo model version ${model.min} or newer`));
    assert.equal(TooOldWorker.instances.at(-1).terminated, true, "incompatible model-version workers are terminated cleanly");
    tooOldEngine.close();
  }
}
console.log("B18/B20/B28/B40 binary model selection, loader wiring and minimum runtime-version guards passed");
