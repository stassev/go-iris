// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import vm from "node:vm";

const listeners = new Map();
const cacheData = new Map();
const cache = {
  async match(key) { return cacheData.get(String(key))?.clone() || undefined; },
  async put(key, response) { cacheData.set(String(key), response.clone()); },
};
const scope = "https://example.test/play/";
const context = {
  URL, Response, Headers,
  caches: { async open(name) { assert.equal(name, "gobf-play-models-v1"); return cache; } },
  self: {
    registration: { scope },
    clients: { claim: async () => {} },
    skipWaiting: async () => {},
    addEventListener(type, callback) { listeners.set(type, callback); },
  },
  fetch: async () => new Response(JSON.stringify({
    engine: "KataGo WebGPU", threadedSearch: true,
    modelId: "g170e-b10c128-s1141046784-d204142634",
    model: "model-b10c128.txt.gz", modelFormat: "katago-text-gzip",
    sha256: { worker: "a", module: "b", wasm: "c", model: "original-b10-hash", humanModel: "human-hash" },
  }), { headers: { "Content-Type": "application/json" } }),
};
vm.runInNewContext(await readFile(new URL("../model-cache-sw.js", import.meta.url), "utf8"), context, { filename: "model-cache-sw.js" });

const base = new URL(scope);
const key = relative => new URL(`__model-cache__/${relative}`, base).href;
await cache.put(key("active.json"), new Response(JSON.stringify({ standardModelId: "b6c96" })));
await cache.put(key("weights/b6c96.gz"), new Response(new Uint8Array([1,2,3,4]), { headers: { "Content-Type": "application/gzip" } }));

async function dispatch(url) {
  let responsePromise;
  listeners.get("fetch")({
    request: { method: "GET", url },
    respondWith(promise) { responsePromise = Promise.resolve(promise); },
  });
  assert.ok(responsePromise, `fetch handler didn't intercept ${url}`);
  return responsePromise;
}

const manifestResponse = await dispatch(new URL("engine/engine-assets.json", base).href);
assert.equal(manifestResponse.status, 200);
const manifest = await manifestResponse.json();
assert.equal(manifest.modelId, "g170e-b10c128-s1141046784-d204142634", "the strict engine model identifier must remain unchanged");
assert.equal(manifest.model, "model-b10c128.txt.gz", "the expected local engine filename must remain unchanged");
assert.equal(manifest.sha256.model, "48d6754de3c4754f95bf6a5ca40957a49e5e915aaaeede133a17b9ccf8fa5fcb");

const modelResponse = await dispatch(new URL("engine/model-b10c128.txt.gz", base).href);
assert.equal(modelResponse.status, 200);
assert.deepEqual([...new Uint8Array(await modelResponse.arrayBuffer())], [1,2,3,4]);
assert.equal(modelResponse.headers.get("cache-control"), "no-store");

// The same immutable engine filename is switched to a different verified cache entry.
await cache.put(key("weights/b10c128.gz"), new Response(new Uint8Array([5,6,7]), { headers: { "Content-Type": "application/gzip" } }));
await cache.put(key("active.json"), new Response(JSON.stringify({ standardModelId: "b10c128" })));
const b10Manifest = await (await dispatch(new URL("engine/engine-assets.json", base).href)).json();
assert.equal(b10Manifest.sha256.model, "3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4");
const b10Response = await dispatch(new URL("engine/model-b10c128.txt.gz", base).href);
assert.equal(b10Response.status, 200);
assert.deepEqual([...new Uint8Array(await b10Response.arrayBuffer())], [5,6,7]);

// A selected-but-missing standard network blocks the engine request; it never falls through to site-hosted weights.
await cache.put(key("active.json"), new Response(JSON.stringify({ standardModelId: "b10c128" })));
cacheData.delete(key("weights/b10c128.gz"));
const missingB10Manifest = await dispatch(new URL("engine/engine-assets.json", base).href);
assert.equal(missingB10Manifest.status, 503);

const missingHuman = await dispatch(new URL("engine/b18c384nbt-humanv0.bin.gz", base).href);
assert.equal(missingHuman.status, 503, "the optional Human SL network must not fall back to the site-hosted large file");
await cache.put(key("weights/humanSL.gz"), new Response(new Uint8Array([9,8,7])));
const humanResponse = await dispatch(new URL("engine/b18c384nbt-humanv0.bin.gz", base).href);
assert.equal(humanResponse.status, 200);
assert.deepEqual([...new Uint8Array(await humanResponse.arrayBuffer())], [9,8,7]);

// TF3 selects a distinct binary-gzip filename and takes its SHA from the
// browser-verified cached payload rather than a guessed/pinned byte count.
const tf3Sha = "c".repeat(64);
await cache.put(key("weights/tf3b11c768.gz"), new Response(new Uint8Array([7,7,7,7,7]), {
  headers: { "Content-Type": "application/gzip", "Content-Length": "5", "X-Content-SHA256": tf3Sha, "X-Model-Format": "katago-binary-gzip" },
}));
await cache.put(key("active.json"), new Response(JSON.stringify({ standardModelId: "tf3b11c768" })));
const tf3Manifest = await (await dispatch(new URL("engine/engine-assets.json", base).href)).json();
assert.equal(tf3Manifest.activeModelId, "tf3b11c768");
assert.equal(tf3Manifest.model, "model-tf3-b11c768.bin.gz");
assert.equal(tf3Manifest.modelFormat, "katago-binary-gzip");
assert.equal(tf3Manifest.sha256.model, tf3Sha);
assert.equal(tf3Manifest.modelBytes, 5);
const tf3Response = await dispatch(new URL("engine/model-tf3-b11c768.bin.gz", base).href);
assert.equal(tf3Response.status, 200);
assert.deepEqual([...new Uint8Array(await tf3Response.arrayBuffer())], [7,7,7,7,7]);
const wrongTf3Alias = await dispatch(new URL("engine/model-b10c128.txt.gz", base).href);
assert.equal(wrongTf3Alias.status, 503, "a selected TF3 model must not be served under the text-float alias");

// B18/B20/B28/B40 standard networks are served through the same verified model
// cache indirection, with their distinct native binary filenames and minimum model versions.
for (const [id, file, sha] of [
  ["b18c384nbt", "model-b18c384nbt.bin.gz", "9".repeat(64)],
  ["b20c256", "model-b20c256x2.bin.gz", "d".repeat(64)],
  ["b28c512nbt", "model-b28c512nbt.bin.gz", "e".repeat(64)],
  ["b40c768nbt", "model-b40c768nbt.bin.gz", "f".repeat(64)],
]) {
  await cache.put(key(`weights/${id}.gz`), new Response(new Uint8Array([4,5,6]), {
    headers: { "Content-Length": "3", "X-Content-SHA256": sha, "X-Model-Format": "katago-binary-gzip" },
  }));
  await cache.put(key("active.json"), new Response(JSON.stringify({
    standardModelId: id, modelFile: file, modelFormat: "katago-binary-gzip",
    modelMinVersion: id === "b18c384nbt" ? 14 : id === "b20c256" ? 8 : 15, modelFamily: id,
  })));
  const selectedManifest = await (await dispatch(new URL("engine/engine-assets.json", base).href)).json();
  assert.equal(selectedManifest.activeModelId, id);
  assert.equal(selectedManifest.model, file);
  assert.equal(selectedManifest.modelFormat, "katago-binary-gzip");
  assert.equal(selectedManifest.sha256.model, sha);
  const selectedResponse = await dispatch(new URL(`engine/${file}`, base).href);
  assert.equal(selectedResponse.status, 200);
  assert.deepEqual([...new Uint8Array(await selectedResponse.arrayBuffer())], [4,5,6]);
}

// Unknown/mismatched model filenames must be blocked, never network-fetched.
let fallbackFetches = 0;
context.fetch = async () => { fallbackFetches++; return new Response("wrong network"); };
const unsupportedAlias = await dispatch(new URL("engine/unknown-model.bin.gz", base).href);
assert.equal(unsupportedAlias.status, 503);
assert.equal(fallbackFetches, 0, "unsupported model-looking paths must not fall through to site-hosted weights");

console.log("Model-cache service worker mapping, text/binary model formats, SHA substitution and no-large-file-fallback tests passed");
