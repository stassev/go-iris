// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { gzipSync } from "node:zlib";
import { downloadVerifiedModel } from "../model-download.mjs";

globalThis.location = new URL("https://go.example/go-iris/site-play/");
globalThis.document = { baseURI: "https://go.example/go-iris/site-play/" };

function memoryCache() {
  const entries = new Map();
  return {
    entries,
    async match(key) { return entries.get(key)?.clone() || undefined; },
    async put(key, response) { entries.set(key, response.clone()); },
    async delete(key) { return entries.delete(key); },
  };
}
const plain = Buffer.from("KataGo browser model fixture\n".repeat(5000));
const gzip = gzipSync(plain);
const sha256 = createHash("sha256").update(gzip).digest("hex");

{
  const cache = memoryCache();
  const result = await downloadVerifiedModel({
    id: "b6c96",
    meta: { label: "B6/C96 fixture", bytes: gzip.length, sha256, format: "katago-text-gzip" },
    cache, cacheKey: "https://go.example/go-iris/site-play/__model-cache__/weights/b6c96.gz",
    endpoint: "./model-download.php?model=b6c96",
    fetchImpl: async url => {
      const target = new URL(url);
      assert.equal(target.pathname, "/go-iris/site-play/model-download.php");
      assert.equal(target.searchParams.get("model"), "b6c96");
      return new Response(gzip, { headers: {
        "Content-Length": String(gzip.length),
        "X-Model-SHA256": sha256,
        "X-Model-Format": "katago-text-gzip",
        "X-Model-Source": "pinned-mirror",
      } });
    },
  });
  assert.equal(result.bytes, gzip.length);
  assert.equal(result.sha256, sha256);
  assert.equal(result.source, "pinned-mirror");
  assert.ok(await cache.match("https://go.example/go-iris/site-play/__model-cache__/weights/b6c96.gz"));
  assert.equal([...cache.entries.keys()].some(key => key.includes("__gobf_staging")), false);
}

{
  const cache = memoryCache();
  const result = await downloadVerifiedModel({
    id: "tf3b11c768",
    meta: {
      label: "TF3 fixture", dynamicIntegrity: true, maxBytes: 1_000_000, sizeEstimate: 500_000,
      format: "katago-binary-gzip", minDecompressedBytes: 100, maxDecompressedBytes: 1_000_000,
    },
    cache, cacheKey: "https://go.example/cache/tf3.gz",
    endpoint: "./model-download.php?model=tf3b11c768",
    fetchImpl: async () => new Response(gzip, { headers: {
      "Content-Length": String(gzip.length),
      "X-Model-Format": "katago-binary-gzip",
      "X-Model-Source": "official",
    } }),
  });
  assert.equal(result.bytes, gzip.length);
  assert.equal(result.sha256, sha256);
  const installed = await cache.match("https://go.example/cache/tf3.gz");
  assert.equal(installed.headers.get("x-content-sha256"), sha256);
}

{
  // Local development must keep using the Python server's staged dynamic relay.
  // Give the test the same origin/base path as tools/serve_play_site.py:
  // site-play/ is served below the root-level __model-download__ routes.
  const cache = memoryCache();
  const dynamic = {
    label: "Local TF3 fixture", dynamicIntegrity: true, maxBytes: 1_000_000,
    format: "katago-binary-gzip", minDecompressedBytes: 100, maxDecompressedBytes: 1_000_000,
  };
  const hostedLocation = globalThis.location;
  const hostedBaseURI = globalThis.document.baseURI;
  globalThis.location = new URL("http://127.0.0.1:8766/site-play/");
  globalThis.document.baseURI = globalThis.location.href;
  let result;
  try {
    result = await downloadVerifiedModel({
      id: "tf3b11c768", meta: dynamic,
      cache, cacheKey: "http://127.0.0.1:8766/site-play/__model-cache__/weights/tf3-local.gz",
      endpoint: "../__model-download__/tf3b11c768",
      fetchImpl: async url => {
        const target = new URL(url);
        assert.equal(target.origin, "http://127.0.0.1:8766");
        const pathname = target.pathname;
        if (pathname === "/__model-download__/tf3b11c768")
          return Response.json({ jobId: "0123456789abcdefghijklmnopqrstuv" }, { status: 202 });
        if (pathname.startsWith("/__model-download-progress__/"))
          return Response.json({
            status: "complete", bytes: gzip.length, sha256, format: "katago-binary-gzip", source: "official",
          });
        if (pathname.startsWith("/__model-download-file__/"))
          return new Response(gzip, { headers: {
            "Content-Length": String(gzip.length), "X-Model-Bytes": String(gzip.length),
            "X-Model-SHA256": sha256, "X-Model-Format": "katago-binary-gzip",
          } });
        if (pathname.startsWith("/__model-download-cleanup__/")) return Response.json({ cleaned: true });
        throw new Error(`Unexpected local relay URL: ${url}`);
      },
    });
  } finally {
    globalThis.location = hostedLocation;
    globalThis.document.baseURI = hostedBaseURI;
  }
  assert.equal(result.bytes, gzip.length);
  assert.equal(result.sha256, sha256);
  assert.ok(await cache.match("http://127.0.0.1:8766/site-play/__model-cache__/weights/tf3-local.gz"));
}

{
  const cache = memoryCache();
  const corrupt = Buffer.from(gzip);
  corrupt[corrupt.length - 1] ^= 0xff;
  await assert.rejects(() => downloadVerifiedModel({
    id: "b20c256",
    meta: {
      label: "Corrupt B20 fixture", dynamicIntegrity: true, maxBytes: 1_000_000,
      format: "katago-binary-gzip", minDecompressedBytes: 100, maxDecompressedBytes: 1_000_000,
    },
    cache, cacheKey: "https://go.example/cache/corrupt.gz",
    endpoint: "./model-download.php?model=b20c256",
    fetchImpl: async () => new Response(corrupt, { headers: {
      "Content-Length": String(corrupt.length), "X-Model-Format": "katago-binary-gzip",
    } }),
  }));
  assert.equal(await cache.match("https://go.example/cache/corrupt.gz"), undefined);
  assert.equal([...cache.entries.keys()].some(key => key.includes("__gobf_staging")), false);
}

{
  // Aborting a slow transfer must cancel the source and every tee, including
  // the Cache Storage writer, without leaving a partial model behind.
  const cache = memoryCache();
  const controller = new AbortController();
  let sourceCancelled = false;
  await assert.rejects(() => downloadVerifiedModel({
    id: "tf3b11c768",
    meta: {
      label: "TF3 abort fixture", dynamicIntegrity: true, maxBytes: 1_000_000,
      sizeEstimate: 100_000, format: "katago-binary-gzip",
      minDecompressedBytes: 1, maxDecompressedBytes: 100_000,
    },
    cache, cacheKey: "https://go.example/cache/tf3-abort.gz",
    endpoint: "./model-download.php?model=tf3b11c768",
    signal: controller.signal,
    fetchImpl: async () => new Response(new ReadableStream({
      start(stream) { stream.enqueue(gzip.slice(0, 32)); },
      cancel() { sourceCancelled = true; },
    }), { headers: { "X-Model-Format": "katago-binary-gzip" } }),
    onProgress(event) {
      if (event.stage === "transferring" && event.loaded > 0) controller.abort();
    },
  }), error => error?.name === "AbortError");
  assert.equal(sourceCancelled, true, "aborting must cancel the underlying fetch body");
  assert.equal(await cache.match("https://go.example/cache/tf3-abort.gz"), undefined);
  assert.equal([...cache.entries.keys()].some(key => key.includes("__gobf_staging")), false,
    "aborting must remove the temporary partial Cache Storage entry");
}

console.log("Static-host, local-relay, gzip-integrity and cancellation model-stream tests passed.");
