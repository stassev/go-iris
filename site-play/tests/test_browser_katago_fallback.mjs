// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { BrowserKataGo } from "../lib/browser-katago.mjs";

const original = {
  document: globalThis.document,
  crossOriginIsolated: globalThis.crossOriginIsolated,
  location: globalThis.location,
};
globalThis.document = { baseURI: "https://example.test/play/" };
globalThis.crossOriginIsolated = true;
globalThis.location = { search: "" };
const bytes = value => new TextEncoder().encode(value).buffer;
const workerText = [
  "load-human", "human-policy", "kgeSetHumanSLSearch", "kgeSetWantOwnership",
  "req.owner ? oPtr : 0; owner: req.owner ? M.HEAPF32.slice; ownership: nOwn > 0 ? M.HEAPF32.slice", "pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl",
  "new URL('kataeval-mt.js', self.location.href).href", "policySymmetrySamples: 2",
].join("\n");
const moduleText = 'Module["pthreadMainScriptUrlOrBlob"]||_scriptName';
const wasm = bytes("wasm-fixture");
const sha = value => createHash("sha256").update(Buffer.from(value)).digest("hex");
const worker = bytes(workerText), moduleBytes = bytes(moduleText);
const manifest = {
  engine: "KataGo WebGPU", threadedSearch: true,
  modelId: "g170e-b10c128-s1141046784-d204142634",
  rulesApiVersion: "japanese-chinese-aga-v2", ownershipApiVersion: "tree-direct-nn-v2", humanSLSearchApiVersion: "dual-evaluator-human-search-v3-restorable", humanSLPolicySymmetrySamples: 2, humanSLDefaultMode: "raw-policy-t1",
  pthreadPoolSize: 14, searchThreadsMax: 8, threadPoolBudget: { minimumRequiredWorkers: 12, poolSize: 14 }, pthreadWorkerBootstrap: "module-url-v1",
  modelFormat: "katago-text-gzip", model: "model-b10c128.txt.gz",
  worker: "kata-worker.js", module: "kataeval-mt.js", wasm: "kataeval-mt.wasm",
  sha256: { worker: sha(worker), module: sha(moduleBytes), wasm: sha(wasm), model: "a".repeat(64) },
};
const files = new Map([
  ["engine-assets.json", new Response(JSON.stringify(manifest))],
  ["kata-worker.js", new Response(worker)],
  ["kataeval-mt.js", new Response(moduleBytes)],
  ["kataeval-mt.wasm", new Response(wasm)],
]);
const fetchImpl = async url => {
  const name = new URL(url).pathname.split("/").at(-1);
  const response = files.get(name);
  if (!response) throw new Error(`missing test asset ${name}`);
  return response.clone();
};
const initForceCpu = [];
class MockWorker {
  constructor() { this.terminated = false; }
  postMessage(message) {
    if (message.type !== "init") return;
    initForceCpu.push(Boolean(message.forceCpu));
    queueMicrotask(() => this.onmessage({ data: message.forceCpu
      ? { id: message.id, ok: true, backend: "Eigen CPU", version: "test" }
      : { id: message.id, ok: false, error: "WebGPU adapter validation failed during device creation" } }));
  }
  terminate() { this.terminated = true; }
}
try {
  const statuses = [];
  const engine = new BrowserKataGo({
    baseUrl: "engine/", WorkerImpl: MockWorker, fetchImpl,
    forceCpu: false, onStatus: status => statuses.push(status),
  });
  const result = await engine.initialize(9);
  assert.deepEqual(initForceCpu, [false, true]);
  assert.equal(result.backend, "Eigen CPU");
  assert.equal(engine.forceCpu, true);
  assert.ok(statuses.some(value => typeof value === "string" && /retrying once with the safe Eigen CPU backend/i.test(value)));
  engine.close();
} finally {
  if (original.document === undefined) delete globalThis.document; else globalThis.document = original.document;
  if (original.crossOriginIsolated === undefined) delete globalThis.crossOriginIsolated; else globalThis.crossOriginIsolated = original.crossOriginIsolated;
  if (original.location === undefined) delete globalThis.location; else globalThis.location = original.location;
}
console.log("WebGPU initialization failure falls back exactly once to Eigen CPU");
