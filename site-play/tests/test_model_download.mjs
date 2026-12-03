// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { createHash, webcrypto } from "node:crypto";
import { gzipSync, gunzipSync } from "node:zlib";
import { createSerializedDownloadQueue, downloadVerifiedModel } from "../model-download.mjs";

globalThis.crypto ||= webcrypto;
globalThis.location = new URL("http://127.0.0.1:8766/site-play/");
globalThis.document = { baseURI: "http://127.0.0.1:8766/site-play/" };

const plainPayload = Buffer.from("Tiny KataGo model fixture used by the download tests.\n");
const payload = new Uint8Array(gzipSync(plainPayload));
assert.deepEqual(gunzipSync(payload), plainPayload, "binary-gzip relay fixtures must contain a complete gzip member");
const sha256 = createHash("sha256").update(payload).digest("hex");
const meta = { label: "Tiny test model", bytes: payload.byteLength, sha256 };
function memoryCache() {
  const entries = new Map();
  return {
    entries,
    async match(key) { return entries.get(key)?.clone() || undefined; },
    async put(key, response) { entries.set(key, response.clone()); },
    async delete(key) { return entries.delete(key); },
  };
}
function chunkedResponse(bytes, headers = {}) {
  let offset = 0;
  return new Response(new ReadableStream({
    pull(controller) {
      if (offset >= bytes.length) { controller.close(); return; }
      const end = Math.min(offset + 3, bytes.length);
      controller.enqueue(bytes.slice(offset, end));
      offset = end;
    },
  }), { status: 200, headers: { "Content-Length": String(bytes.length), ...headers } });
}

// Downloads are same-origin, stream progress, verify the pinned hash, and cache
// only the verified bytes.
{
  const cache = memoryCache();
  const progress = [];
  let progressVisible = false;
  let fetchCalls = 0;
  const result = await downloadVerifiedModel({
    id: "humanSL", meta, cache, cacheKey: "/weights/tiny.gz",
    endpoint: "../__model-download__/humanSL",
    fetchImpl: async (url, options) => {
      fetchCalls++;
      assert.equal(new URL(url).origin, globalThis.location.origin);
      assert.equal(options.mode, "same-origin");
      assert.equal(options.credentials, "same-origin");
      return chunkedResponse(payload, { "X-Model-Source": "official" });
    },
    onProgress: event => {
      progress.push(event);
      // Mirror the application rule: the progress bar is visible only while
      // the streamed body is arriving, and is hidden before verification.
      progressVisible = event.stage === "downloading";
    },
  });
  assert.equal(progressVisible, false, "progress indicator hides automatically after transfer/verification");
  assert.equal(result.alreadyInstalled, false);
  assert.equal(result.source, "official");
  assert.equal(fetchCalls, 1);
  assert.deepEqual([...new Uint8Array(await (await cache.match("/weights/tiny.gz")).arrayBuffer())], [...payload]);
  assert.ok(progress.some(event => event.stage === "connecting"));
  assert.ok(progress.some(event => event.stage === "downloading" && event.loaded > 0));
  assert.ok(progress.some(event => event.stage === "verifying"));
  assert.equal(progress.at(-1).stage, "complete");
}

// A verified cache hit must not show progress or contact the server again.
{
  const cache = memoryCache();
  await cache.put("/weights/tiny.gz", new Response(payload));
  let fetchCalls = 0;
  const progress = [];
  const result = await downloadVerifiedModel({
    id: "b6c96", meta, cache, cacheKey: "/weights/tiny.gz",
    endpoint: "../__model-download__/b6c96",
    fetchImpl: async () => { fetchCalls++; throw new Error("network must not be used on cache hit"); },
    onProgress: event => progress.push(event),
  });
  assert.equal(result.alreadyInstalled, true);
  assert.equal(fetchCalls, 0);
  assert.deepEqual(progress, []);
}

// A hash mismatch is rejected and never enters the persistent model cache.
{
  const cache = memoryCache();
  await assert.rejects(() => downloadVerifiedModel({
    id: "humanSL", meta: { ...meta, sha256: "0".repeat(64) }, cache,
    cacheKey: "/weights/bad.gz", endpoint: "../__model-download__/humanSL",
    fetchImpl: async () => chunkedResponse(payload),
  }), /SHA-256 mismatch/);
  assert.equal(cache.entries.has("/weights/bad.gz"), false);
}

// No caller-provided remote URL is accepted; this must never become an open proxy.
{
  let fetchCalls = 0;
  await assert.rejects(() => downloadVerifiedModel({
    id: "b6c96", meta, cache: memoryCache(), cacheKey: "/weights/x.gz",
    endpoint: "https://attacker.example/payload",
    fetchImpl: async () => { fetchCalls++; throw new Error("must not fetch"); },
  }), /same-origin/);
  assert.equal(fetchCalls, 0);
}

console.log("Verified same-origin model download, transient progress, cache hit and rejection tests passed");

// A shared progress widget must remain owned by the serial queue: the first
// completion cannot hide it while another model is already waiting.
{
  const events = [];
  const queue = createSerializedDownloadQueue({
    onPendingChange: pending => events.push(`pending:${pending}`),
    onIdle: id => events.push(`idle:${id}`),
  });
  let releaseFirst;
  const firstGate = new Promise(resolve => { releaseFirst = resolve; });
  const first = queue.run("humanSL", async () => {
    events.push("start:humanSL");
    await firstGate;
    events.push("finish:humanSL");
  });
  const second = queue.run("b6c96", async () => {
    events.push("start:b6c96");
    events.push("finish:b6c96");
  });
  assert.equal(queue.pending, 2);
  await Promise.resolve();
  assert.ok(events.includes("start:humanSL"));
  assert.ok(!events.includes("start:b6c96"), "second network must wait for first transfer");
  releaseFirst();
  await Promise.all([first, second]);
  assert.equal(queue.pending, 0);
  assert.deepEqual(events.filter(item => item.startsWith("idle:")), ["idle:b6c96"], "progress can hide only after the final queued transfer");
  assert.ok(events.indexOf("finish:humanSL") < events.indexOf("start:b6c96"));
}

console.log("Serialized model-download queue keeps shared progress visible until all queued transfers settle");

// TF3 stages upstream bytes on the relay asynchronously. The browser polls
// real server-side transfer progress before fetching the validated local file.
{
  const cache = memoryCache();
  const progress = [];
  const dynamicMeta = { label: "TF3 B11/C768", dynamicIntegrity: true, sizeEstimate: 250_000_000, maxBytes: 800_000_000 };
  let polls = 0;
  const result = await downloadVerifiedModel({
    id: "tf3b11c768", meta: dynamicMeta, cache, cacheKey: "/weights/tf3.gz",
    endpoint: "../__model-download__/tf3b11c768",
    fetchImpl: async url => {
      const path = new URL(url).pathname;
      if (path === "/__model-download__/tf3b11c768")
        return new Response(JSON.stringify({ jobId: "0123456789abcdefghijklmnopqrstuv", status: "connecting" }), { status: 202 });
      if (path.startsWith("/__model-download-progress__/")) {
        polls++;
        if (polls === 1) return Response.json({ status: "downloading", loaded: 3, total: payload.byteLength });
        return Response.json({ status: "complete", loaded: payload.byteLength, total: payload.byteLength, bytes: payload.byteLength, sha256,
          source: "official", format: "katago-binary-gzip", decompressedBytes: 1000 });
      }
      if (path.startsWith("/__model-download-file__/"))
        return chunkedResponse(payload, { "X-Model-Source": "official", "X-Model-SHA256": sha256,
          "X-Model-Format": "katago-binary-gzip", "X-Model-Bytes": String(payload.byteLength) });
      throw new Error(`Unexpected TF3 endpoint ${path}`);
    },
    onProgress: event => progress.push(event),
  });
  assert.equal(result.bytes, payload.byteLength);
  assert.equal(result.sha256, sha256);
  assert.equal(result.source, "official");
  assert.ok(progress.some(event => event.stage === "downloading" && event.loaded === 3),
    "the UI receives upstream-transfer progress before the staged relay is complete");
  assert.ok(progress.some(event => event.stage === "transferring"),
    "the UI distinguishes the fast local transfer after validation");
  const stored = await cache.match("/weights/tf3.gz");
  assert.equal(stored.headers.get("x-content-sha256"), sha256);
  assert.equal(stored.headers.get("x-model-format"), "katago-binary-gzip");
}

{
  const cache = memoryCache();
  await assert.rejects(() => downloadVerifiedModel({
    id: "tf3b11c768", meta: { label: "TF3", dynamicIntegrity: true, maxBytes: 800_000_000 }, cache,
    cacheKey: "/weights/tf3-bad.gz", endpoint: "../__model-download__/tf3b11c768",
    fetchImpl: async url => {
      const path = new URL(url).pathname;
      if (path === "/__model-download__/tf3b11c768")
        return new Response(JSON.stringify({ jobId: "0123456789abcdefghijklmnopqrstuv" }), { status: 202 });
      if (path.startsWith("/__model-download-progress__/"))
        return Response.json({ status: "complete", loaded: payload.byteLength, total: payload.byteLength, bytes: payload.byteLength, sha256: "0".repeat(64),
          source: "official", format: "katago-binary-gzip", decompressedBytes: 1000 });
      if (path.startsWith("/__model-download-file__/"))
        return chunkedResponse(payload, { "X-Model-SHA256": "0".repeat(64),
          "X-Model-Format": "katago-binary-gzip", "X-Model-Bytes": String(payload.byteLength) });
      return new Response("cleaned");
    },
  }), /SHA-256 mismatch/);
  assert.equal(cache.entries.has("/weights/tf3-bad.gz"), false, "wrong TF3 fingerprint must never reach Cache Storage");
}

// Standard B18 model v14 uses the dynamic-integrity relay path just like the
// larger binary networks; it is not conflated with the separate Human SL model.
{
  const cache = memoryCache();
  const result = await downloadVerifiedModel({
    id: "b18c384nbt",
    meta: { label: "B18/C384 NBT", dynamicIntegrity: true, maxBytes: 400_000_000, modelFile: "model-b18c384nbt.bin.gz" },
    cache, cacheKey: "/weights/b18.gz", endpoint: "../__model-download__/b18c384nbt",
    fetchImpl: async url => {
      const path = new URL(url).pathname;
      if (path === "/__model-download__/b18c384nbt") return Response.json({ jobId: "0123456789abcdefghijklmnopqrstuv" }, { status: 202 });
      if (path.startsWith("/__model-download-progress__/")) return Response.json({ status: "complete", loaded: payload.byteLength, total: payload.byteLength, bytes: payload.byteLength, sha256, source: "official", format: "katago-binary-gzip" });
      if (path.startsWith("/__model-download-file__/")) return chunkedResponse(payload, { "X-Model-Source": "official", "X-Model-SHA256": sha256, "X-Model-Format": "katago-binary-gzip", "X-Model-Bytes": String(payload.byteLength) });
      return Response.json({ cleaned: true });
    },
  });
  assert.equal(result.source, "official");
  assert.equal(result.bytes, payload.byteLength);
  assert.equal(cache.entries.has("/weights/b18.gz"), true);
}

// Cancel a normal browser-streamed model while bytes are arriving. The reader
// is cancelled, the AbortError is preserved, and no partial response enters
// Cache Storage.
{
  const cache = memoryCache();
  const controller = new AbortController();
  let readerCancelled = false;
  const response = new Response(new ReadableStream({
    start(stream) { stream.enqueue(payload.slice(0, 3)); },
    cancel() { readerCancelled = true; },
  }), { headers: { "Content-Length": String(payload.byteLength) } });
  await assert.rejects(() => downloadVerifiedModel({
    id: "b6c96", meta, cache, cacheKey: "/weights/cancel-static.gz",
    endpoint: "../__model-download__/b6c96", signal: controller.signal,
    fetchImpl: async () => response,
    onProgress: event => { if (event.stage === "downloading" && event.loaded > 0) controller.abort(); },
  }), error => error?.name === "AbortError");
  assert.equal(readerCancelled, true, "cancelling a static download must cancel the active stream reader");
  assert.equal(cache.entries.has("/weights/cancel-static.gz"), false, "partial static bytes must never be cached");
}

// Cancel a dynamic (TF3/B20/B28/B40) upstream staging transfer. The browser
// calls the relay cleanup endpoint without the aborted signal so its upstream
// worker closes even after the browser request itself has been cancelled.
{
  const cache = memoryCache();
  const controller = new AbortController();
  let cleanupCalled = false;
  let fileFetched = false;
  await assert.rejects(() => downloadVerifiedModel({
    id: "b40c768nbt",
    meta: { label: "B40/C768", dynamicIntegrity: true, maxBytes: 1_500_000_000 },
    cache, cacheKey: "/weights/cancel-dynamic.gz", endpoint: "../__model-download__/b40c768nbt",
    signal: controller.signal,
    fetchImpl: async (url, options = {}) => {
      const path = new URL(url).pathname;
      if (path === "/__model-download__/b40c768nbt") return Response.json({ jobId: "0123456789abcdefghijklmnopqrstuv" }, { status: 202 });
      if (path.startsWith("/__model-download-progress__/"))
        return Response.json({ status: "downloading", loaded: 8_000_000, total: 1_000_000_000 });
      if (path.startsWith("/__model-download-cleanup__/")) {
        cleanupCalled = true;
        assert.equal(options.signal, undefined, "cleanup must not inherit the already-aborted transfer signal");
        return Response.json({ cleaned: true });
      }
      if (path.startsWith("/__model-download-file__/")) fileFetched = true;
      throw new Error(`Unexpected dynamic download request ${path}`);
    },
    onProgress: event => { if (event.stage === "downloading") controller.abort(); },
  }), error => error?.name === "AbortError");
  assert.equal(cleanupCalled, true, "cancel must signal the server-side staged-download cleanup endpoint");
  assert.equal(fileFetched, false, "cancelled staging must not fetch the staged file");
  assert.equal(cache.entries.has("/weights/cancel-dynamic.gz"), false);
}

console.log("Static stream cancellation and dynamic upstream-job cancellation both abort cleanly without partial cache entries");
