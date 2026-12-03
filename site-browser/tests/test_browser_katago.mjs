// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { createHash, webcrypto } from "node:crypto";
import { appendGameTreeMove, createGameTree, getGameTreeNode, navigateGameTree } from "../go-game.mjs";
import {
  BROWSER_KATAGO_STRENGTHS, BrowserKataGo, encodeKataGoPosition,
  kataGoIndexToMove, resolveBrowserKataGoSettings, resolveHumanSLProfile, sampleHumanSLMove,
} from "../browser-katago.mjs";

globalThis.crypto ||= webcrypto;
globalThis.document ||= { baseURI: "https://example.test/" };
globalThis.crossOriginIsolated = true;

const setup = Array.from({ length: 9 }, () => Array(9).fill("."));
setup[0][0] = "X";
setup[8][8] = "O";
const tree = createGameTree(setup, "B");
const first = appendGameTreeMove(tree, "B", [4, 4], "player");
const second = appendGameTreeMove(tree, "W", [4, 5], "player");
const encoded = encodeKataGoPosition(tree);
assert.equal(encoded.boardSize, 9);
assert.deepEqual(encoded.stones.slice(0, 3), [1, 0, 0]);
assert.equal(encoded.stones[80], 2);
assert.equal(encoded.initialToPlay, 1);
assert.equal(encoded.toPlay, 1);
assert.equal(encoded.rules, "japanese");
assert.equal(encoded.handicap, 0);
assert.deepEqual(encoded.moves, [{ loc: 40, col: 1 }, { loc: 41, col: 2 }]);
const chineseTree = createGameTree(setup, "W"); chineseTree.handicap = 2;
const chineseEncoded = encodeKataGoPosition(chineseTree, chineseTree.rootId, 7.5, "chinese");
assert.equal(chineseEncoded.rules, "chinese");
assert.equal(chineseEncoded.handicap, 2);
assert.equal(chineseEncoded.komi, 7.5);
assert.throws(() => encodeKataGoPosition(chineseTree, chineseTree.rootId, 7.5, "tromp-taylor"), /Japanese or Chinese/);

// A different SGF node sends only its own branch, not later moves from another branch.
navigateGameTree(tree, first.id);
appendGameTreeMove(tree, "W", null, "player");
const branch = encodeKataGoPosition(tree);
assert.deepEqual(branch.moves, [{ loc: 40, col: 1 }, { loc: -1, col: 2 }]);
assert.equal(branch.toPlay, 1);

// Root setup stones with no liberties are rejected instead of silently passed to KataGo.
const dead = Array.from({ length: 9 }, () => Array(9).fill("."));
dead[4][4] = "X";
for (const [r, c] of [[3, 4], [5, 4], [4, 3], [4, 5]]) dead[r][c] = "O";
assert.throws(() => encodeKataGoPosition(createGameTree(dead, "B")), /no liberties/);

assert.deepEqual(kataGoIndexToMove(-1, 9), null);
assert.deepEqual(kataGoIndexToMove(17, 9), [1, 8]);
assert.throws(() => kataGoIndexToMove(81, 9), /invalid move index/);
assert.equal(Object.keys(BROWSER_KATAGO_STRENGTHS).join(","), "beginner,casual,club,strong,maximum");
assert.deepEqual(resolveBrowserKataGoSettings({ strength: "beginner", visits: 500, timeMs: 5000, threads: 2 }), {
  visits: 500, ms: 5000, threads: 2,
  strength: { visits: 60, temp: 0.45, policyTemp: 1.35 }, strengthLabel: "Beginner",
});
assert.throws(() => resolveBrowserKataGoSettings({ strength: "kyu-5" }), /Unknown browser KataGo strength/);
assert.throws(() => resolveBrowserKataGoSettings({ threads: 9 }), /1 to 8/);
assert.equal(resolveHumanSLProfile("5K", "modern"), "rank_5k");
assert.equal(resolveHumanSLProfile("1d", "preaz"), "preaz_1d");
assert.throws(() => resolveHumanSLProfile("10d", "modern"), /Unsupported Human SL rank/);
assert.throws(() => resolveHumanSLProfile("5k", "future"), /Unsupported Human SL opening era/);
const testPolicy = new Float32Array(82); testPolicy[12] = 0.7; testPolicy[20] = 0.3; testPolicy[81] = 0.99;
assert.equal(sampleHumanSLMove(testPolicy, 9, { random: () => 0.1 }), 12);
assert.equal(sampleHumanSLMove(testPolicy, 9, { random: () => 0.99 }), 20, "pass probability is excluded from normal Human SL move sampling");
assert.throws(() => sampleHumanSLMove(new Float32Array(82), 9), /no probability/);
assert.throws(() => sampleHumanSLMove(new Float32Array(82), 9, { allowPass: true }), /no probability/);

const wasmBytes = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0]).buffer;
const jsText = '/* fake emscripten module */ Module["pthreadMainScriptUrlOrBlob"]||_scriptName';
const modelBytes = new Uint8Array([1, 2, 3, 4]).buffer;
const digest = value => createHash("sha256").update(Buffer.from(value)).digest("hex");
const manifest = {
  engine: "KataGo WebGPU", threadedSearch: true, rulesApiVersion: "japanese-chinese-v1", pthreadWorkerBootstrap: "module-url-v1", modelId: "g170e-b10c128-s1141046784-d204142634",
  modelFormat: "katago-text-gzip", pthreadPoolSize: 10, searchThreadsMax: 8,
  worker: "kata-worker.js", module: "kataeval-mt.js", wasm: "kataeval-mt.wasm", model: "model-b10c128.txt.gz",
  humanModelId: "b18c384nbt-humanv0", humanModel: "b18c384nbt-humanv0.bin.gz", humanModelBytes: 99066230,
  sha256: { worker: digest(Buffer.from("importScripts('kataeval-mt.js'); const pthreadMainScriptUrl = new URL('kataeval-mt.js', self.location.href).href; pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl; // load-human human-policy")), module: digest(Buffer.from(jsText)), wasm: digest(wasmBytes), model: digest(modelBytes), humanModel: "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5" },
};
const fetchCalls = [];
const fetchImpl = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  fetchCalls.push(name);
  if (name === "engine-assets.json") return { ok: true, json: async () => manifest };
  if (name === "kata-worker.js") return { ok: true, arrayBuffer: async () => new TextEncoder().encode("importScripts('kataeval-mt.js'); const pthreadMainScriptUrl = new URL('kataeval-mt.js', self.location.href).href; pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl; // load-human human-policy").buffer };
  if (name === "kataeval-mt.wasm") return { ok: true, arrayBuffer: async () => wasmBytes.slice(0) };
  if (name === "kataeval-mt.js") return { ok: true, arrayBuffer: async () => new TextEncoder().encode(jsText).buffer };
  throw new Error(`Unexpected asset fetch: ${name}`);
};

class FakeWorker {
  static instances = [];
  constructor(url, options) { this.url = String(url); this.options = options; this.sent = []; FakeWorker.instances.push(this); }
  static nextSearch = { best: 40, nv: 120 };
  postMessage(message) {
    this.sent.push(message);
    if (message.type === "init") queueMicrotask(() => this.onmessage?.({ data: { id: message.id, ok: true, backend: "CPU (Eigen)", version: 8 } }));
    else if (message.type === "strength" || message.type === "load-human") queueMicrotask(() => this.onmessage?.({ data: { id: message.id, ok: true, modelId: "b18c384nbt-humanv0" } }));
    else if (message.type === "human-policy") {
      const policy = new Float32Array(82); policy[12] = 0.7; policy[20] = 0.3;
      queueMicrotask(() => this.onmessage?.({ data: { id: message.id, ok: true, policy, profile: message.profile } }));
    }
    else if (message.type === "search") {
      const search = FakeWorker.nextSearch;
      queueMicrotask(() => this.onmessage?.({ data: { progress: true, state: "searching", nv: 16, nps: 20, ms: 800 } }));
      queueMicrotask(() => this.onmessage?.({ data: { id: message.id, ok: true, best: search.best, wr: 0.57, score: 1.2, nv: search.nv, cand: [{ loc: search.best, visits: search.nv, wr: 0.57, score: 1.2 }] } }));
    }
  }
  terminate() { this.terminated = true; }
}
const statuses = [];
const engine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker, fetchImpl, onStatus: status => statuses.push(status) });
const result = await engine.search(encoded, { settings: resolveBrowserKataGoSettings({ strength: "casual", visits: 200, timeMs: 12000, threads: 3 }), noPonder: true });
assert.equal(result.best, 40);
assert.equal(result.nv, 120);
assert.equal(engine.backend, "CPU (Eigen)");
assert.deepEqual(fetchCalls.sort(), ["engine-assets.json", "kata-worker.js", "kataeval-mt.js", "kataeval-mt.wasm"].sort());
const sent = FakeWorker.instances[0].sent;
assert.equal(sent[0].type, "init");
assert.equal(sent[0].netFile, "https://example.test/engine/model-b10c128.txt.gz");
assert.equal(sent[0].netSha256, manifest.sha256.model);
assert.equal(Object.hasOwn(sent[0], "jsText"), false, "page validates module JS but worker uses the real module URL");
assert.equal(sent[1].type, "strength");
assert.deepEqual({ visits: sent[1].visits, temp: sent[1].temp, policyTemp: sent[1].policyTemp }, { visits: 250, temp: 0.25, policyTemp: 1.18 });
assert.equal(sent[2].type, "search");
assert.deepEqual(sent[2].stones.slice(0, 3), [1, 0, 0]);
assert.equal(sent[2].initialToPlay, 1);
assert.equal(sent[2].toPlay, 1);
assert.equal(sent[2].moves.length, 2);
assert.equal(sent[2].rules, "japanese");
assert.equal(sent[2].handicap, 0);
assert.ok(statuses.some(item => typeof item === "object" && item.progress));
engine.close();
assert.equal(FakeWorker.instances[0].terminated, true);

// A single corrupted engine artifact must abort before a Worker starts.
const badManifest = { ...manifest, sha256: { ...manifest.sha256, wasm: "0".repeat(64) } };
const badFetch = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  if (name === "engine-assets.json") return { ok: true, json: async () => badManifest };
  if (name === "kata-worker.js") return { ok: true, arrayBuffer: async () => new TextEncoder().encode("importScripts('kataeval-mt.js'); const pthreadMainScriptUrl = new URL('kataeval-mt.js', self.location.href).href; pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl; // load-human human-policy").buffer };
  if (name === "kataeval-mt.wasm") return { ok: true, arrayBuffer: async () => wasmBytes.slice(0) };
  if (name === "kataeval-mt.js") return { ok: true, arrayBuffer: async () => new TextEncoder().encode(jsText).buffer };
  throw new Error(`Unexpected asset fetch: ${name}`);
};
const badEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker, fetchImpl: badFetch });
await assert.rejects(() => badEngine.initialize(9), /SHA-256 mismatch/);
assert.equal(FakeWorker.instances.length, 1, "integrity failure must happen before worker startup");

// A text-float network must never be relabeled as .bin.gz: reject an old or
// malformed manifest before creating a worker or fetching runtime assets.
const staleRulesManifest = { ...manifest, rulesApiVersion: undefined };
const staleRulesFetch = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  if (name === "engine-assets.json") return { ok: true, json: async () => staleRulesManifest };
  throw new Error(`Unexpected fetch for stale rules API manifest: ${name}`);
};
const staleRulesEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker, fetchImpl: staleRulesFetch });
await assert.rejects(() => staleRulesEngine.initialize(9), /predates the Japanese\/Chinese rules API/);
assert.equal(FakeWorker.instances.length, 1, "stale rules ABI must fail before worker startup");

// Reject a formerly oversized engine manifest before creating a worker. The
// bounded 10-worker build has two possible NN server workers plus eight search.
const oldPoolManifest = { ...manifest, pthreadPoolSize: 18, searchThreadsMax: 16 };
const oldPoolFetch = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  if (name === "engine-assets.json") return { ok: true, json: async () => oldPoolManifest };
  throw new Error(`Unexpected fetch for old thread-pool manifest: ${name}`);
};
const oldPoolEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker, fetchImpl: oldPoolFetch });
await assert.rejects(() => oldPoolEngine.initialize(9), /old oversized pthread pool/);
assert.equal(FakeWorker.instances.length, 1, "old oversized pool must be rejected before worker startup");

const stalePthreadManifest = { ...manifest, pthreadWorkerBootstrap: undefined };
const stalePthreadFetch = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  if (name === "engine-assets.json") return { ok: true, json: async () => stalePthreadManifest };
  throw new Error(`Unexpected fetch for stale pthread manifest: ${name}`);
};
const stalePthreadEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker, fetchImpl: stalePthreadFetch });
await assert.rejects(() => stalePthreadEngine.initialize(9), /old pthread bootstrap that recursively launches kata-worker\.js/);
assert.equal(FakeWorker.instances.length, 1, "old recursive pthread bootstrap must be rejected before worker startup");

const badPthreadModuleText = "/* stale Emscripten runtime: does not honor explicit pthread module URL */";
const badPthreadManifest = { ...manifest, sha256: { ...manifest.sha256, module: digest(Buffer.from(badPthreadModuleText)) } };
const badPthreadFetch = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  if (name === "engine-assets.json") return { ok: true, json: async () => badPthreadManifest };
  if (name === "kata-worker.js") return { ok: true, arrayBuffer: async () => new TextEncoder().encode("importScripts('kataeval-mt.js'); const pthreadMainScriptUrl = new URL('kataeval-mt.js', self.location.href).href; pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl; // load-human human-policy").buffer };
  if (name === "kataeval-mt.wasm") return { ok: true, arrayBuffer: async () => wasmBytes.slice(0) };
  if (name === "kataeval-mt.js") return { ok: true, arrayBuffer: async () => new TextEncoder().encode(badPthreadModuleText).buffer };
  throw new Error(`Unexpected asset fetch for mismatched pthread module: ${name}`);
};
const badPthreadEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker, fetchImpl: badPthreadFetch });
await assert.rejects(() => badPthreadEngine.initialize(9), /pthread bootstrap is inconsistent/);
assert.equal(FakeWorker.instances.length, 1, "mismatched Emscripten worker entrypoint must be rejected before worker startup");

const wrongFormatManifest = { ...manifest, model: "model-b10c128.bin.gz", modelFormat: "katago-binary-gzip" };
const wrongFormatFetch = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  if (name === "engine-assets.json") return { ok: true, json: async () => wrongFormatManifest };
  throw new Error(`Unexpected asset fetch after invalid model manifest: ${name}`);
};
const wrongFormatEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker, fetchImpl: wrongFormatFetch });
await assert.rejects(() => wrongFormatEngine.initialize(9), /must retain its \.txt\.gz text-float format/);
assert.equal(FakeWorker.instances.length, 1, "invalid model format must be rejected before worker startup");

// Rank/style are validated before any worker is created or the large model is fetched.
const invalidHuman = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker, fetchImpl });
await assert.rejects(() => invalidHuman.analyzeHumanPolicy(encoded, { rank: "10d", era: "modern" }), /Unsupported Human SL rank/);
await assert.rejects(() => invalidHuman.searchHuman(encoded, { rank: "5k", era: "unsupported" }), /Unsupported Human SL opening era/);
assert.equal(FakeWorker.instances.length, 1, "invalid Human SL profile must not initialize or download the network");

// Real Human SL protocol shape: CPU worker, lazy second model load, rank-conditioned policy.
const humanStatuses = [];
const humanEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker, fetchImpl, onStatus: status => humanStatuses.push(status) });
const humanResult = await humanEngine.searchHuman(encoded, { rank: "5k", era: "modern", random: () => 0.1, settings: { visits: 40, ms: 1000, threads: 3 } });
assert.equal(humanResult.mode, "human");
assert.equal(humanResult.best, 12);
assert.equal(humanResult.humanProfile, "rank_5k");
assert.equal(humanResult.humanModelLoaded, true);
const humanWorker = FakeWorker.instances.at(-1);
assert.equal(humanWorker.options.name, "Go-Board-Fellow-KataGo-HumanSL");
assert.equal(humanWorker.sent[0].forceCpu, true);
assert.deepEqual(humanWorker.sent.map(x => x.type), ["init", "strength", "search", "load-human", "human-policy"]);
assert.equal(humanWorker.sent.at(-1).profile, "rank_5k");
assert.equal(humanWorker.sent.at(-1).rules, "japanese");
assert.equal(humanWorker.sent.at(-1).handicap, 0);
assert.ok(humanStatuses.some(item => typeof item === "object" && item.progress && /Human SL/.test(item.message)));
humanEngine.close();

// KataGo's pass guard must be met, and a pass result should avoid the large Human SL download.
FakeWorker.nextSearch = { best: -1, nv: 64 };
const passEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker, fetchImpl });
const passResult = await passEngine.searchHuman(encoded, { rank: "1d", era: "preaz", settings: { visits: 1, ms: 1000, threads: 1 } });
assert.equal(passResult.best, -1);
assert.equal(passResult.humanProfile, "preaz_1d");
assert.equal(passResult.humanModelLoaded, false);
assert.deepEqual(FakeWorker.instances.at(-1).sent.map(x => x.type), ["init", "strength", "search"]);
passEngine.close();
FakeWorker.nextSearch = { best: 40, nv: 120 };

// The browser's native Window.fetch requires the Window receiver. Verify the
// default fetch path preserves that receiver instead of calling it as a method
// on the BrowserKataGo instance (which Firefox rejects with an illegal receiver).
const originalGlobalFetch = globalThis.fetch;
let defaultFetchEngine;
try {
  globalThis.fetch = async function (...args) {
    assert.equal(this, globalThis, "native fetch must be invoked with the Window/global receiver");
    return fetchImpl(...args);
  };
  defaultFetchEngine = new BrowserKataGo({ baseUrl: "engine/", WorkerImpl: FakeWorker });
  const defaultFetchReady = await defaultFetchEngine.initialize(9);
  assert.equal(defaultFetchReady.backend, "CPU (Eigen)");
} finally {
  defaultFetchEngine?.close();
  if (originalGlobalFetch === undefined) delete globalThis.fetch;
  else globalThis.fetch = originalGlobalFetch;
}

console.log("browser KataGo: setup roots, SGF branch encoding, strength presets, Human SL profile validation, lazy model load, CPU worker, policy sampling, pass guard, integrity checks and native fetch receiver passed");
