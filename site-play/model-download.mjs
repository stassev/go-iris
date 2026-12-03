// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import { createSha256 } from "./sha256-stream.mjs";

/**
 * Serialize transfers that share one progress widget. `onIdle` runs only after
 * the active action and every queued action have settled, including failures.
 */
export function createSerializedDownloadQueue({ onPendingChange = () => {}, onIdle = () => {} } = {}) {
  let pending = 0;
  let tail = Promise.resolve();
  return Object.freeze({
    get pending() { return pending; },
    run(id, action) {
      if (typeof action !== "function") throw new TypeError("A model download action must be a function.");
      pending += 1;
      onPendingChange(pending);
      const task = tail.then(async () => {
        try { return await action(id); }
        finally {
          pending = Math.max(0, pending - 1);
          onPendingChange(pending);
          if (pending === 0) onIdle(id);
        }
      });
      tail = task.catch(() => undefined);
      return task;
    },
  });
}

/**
 * Download one approved model, validate its exact pinned fingerprint (or its
 * bounded dynamic gzip contract), then publish it in Cache Storage. The normal
 * hosted path is a same-origin PHP stream endpoint. Local development continues
 * to use tools/serve_play_site.py, including its staged-transfer progress route.
 * The response is teed into Cache Storage and streaming SHA/gzip validators, so
 * large models do not require a second full-size JavaScript ArrayBuffer.
 */
export async function downloadVerifiedModel({
  id,
  meta,
  cache,
  cacheKey,
  endpoint,
  fetchImpl = globalThis.fetch,
  onProgress = () => {},
  signal = undefined,
}) {
  if (!/^(b6c96|b10c128|humanSL|tf3b11c768|b18c384nbt|b20c256|b28c512nbt|b40c768nbt|import-[a-f0-9]{12,64})$/i.test(String(id))) throw new Error(`Unsupported model download: ${String(id)}.`);
  const dynamicIntegrity = meta?.dynamicIntegrity === true;
  if (!meta || (!dynamicIntegrity && (!Number.isSafeInteger(Number(meta.bytes)) || Number(meta.bytes) <= 0 || !/^[a-f0-9]{64}$/i.test(String(meta.sha256)))))
    throw new Error(`Pinned size or SHA-256 is invalid for ${id}.`);
  if (dynamicIntegrity && (!Number.isSafeInteger(Number(meta.maxBytes)) || Number(meta.maxBytes) <= 0))
    throw new Error(`Dynamic-integrity model ${id} must declare a positive maxBytes safety limit.`);
  if (!cache || typeof cache.match !== "function" || typeof cache.put !== "function")
    throw new Error("The browser model cache is unavailable.");

  const cached = await cache.match(cacheKey);
  if (cached) {
    const bytes = Number(cached.headers?.get?.("content-length") || meta.bytes || 0);
    const sha256 = cached.headers?.get?.("x-content-sha256") || meta.sha256 || null;
    if (dynamicIntegrity && (!Number.isSafeInteger(bytes) || bytes <= 0 || !/^[a-f0-9]{64}$/i.test(String(sha256))))
      throw new Error(`${meta.label} has an incomplete cached integrity record; remove that cached model and download it again.`);
    return { alreadyInstalled: true, bytes, sha256, source: "browser-cache" };
  }

  const base = globalThis.document?.baseURI || globalThis.location?.href || "http://localhost/";
  const target = new URL(endpoint, base);
  const pageOrigin = globalThis.location?.origin;
  if (pageOrigin && target.origin !== pageOrigin)
    throw new Error("Model downloads must use this application's same-origin download endpoint.");
  const requestOptions = {
    method: "GET", mode: "same-origin", credentials: "same-origin", cache: "no-store",
    ...(signal ? { signal } : {}),
  };
  const throwIfCancelled = () => {
    if (signal?.aborted) {
      const error = new Error(`${meta.label} download cancelled.`);
      error.name = "AbortError";
      throw error;
    }
  };
  throwIfCancelled();
  onProgress({ stage: "connecting", message: `Connecting to the approved model source for ${meta.label}…`, loaded: 0, total: Number(meta.bytes || meta.sizeEstimate || 0) });

  let response;
  let expectedBytes = Number(meta.bytes || 0);
  let expectedSha256 = meta.sha256 || null;
  let source = "official";
  const usePythonJobRelay = dynamicIntegrity && target.pathname.includes("/__model-download__/");

  if (usePythonJobRelay) {
    const startResponse = await fetchImpl(target.href, requestOptions);
    throwIfCancelled();
    if (!startResponse.ok) {
      const detail = (await startResponse.text().catch(() => "")).trim().slice(0, 1000);
      throw new Error(`The local model relay could not start ${meta.label} (HTTP ${startResponse.status})${detail ? `: ${detail}` : "."} Check that tools/serve_play_site.py is running and updated.`);
    }
    const started = await startResponse.json().catch(() => null);
    const dynamicJobId = String(started?.jobId || "");
    if (!/^[A-Za-z0-9_-]{20,100}$/.test(dynamicJobId))
      throw new Error(`${meta.label} relay did not return a valid transfer job ID.`);
    const progressUrl = new URL(`/__model-download-progress__/${dynamicJobId}`, target).href;
    const fileUrl = new URL(`/__model-download-file__/${dynamicJobId}`, target).href;
    const cleanupUrl = new URL(`/__model-download-cleanup__/${dynamicJobId}`, target).href;
    try {
      let finished = null;
      while (!finished) {
        throwIfCancelled();
        const statusResponse = await fetchImpl(progressUrl, requestOptions);
        if (!statusResponse.ok) throw new Error(`${meta.label} transfer progress request failed (HTTP ${statusResponse.status}).`);
        const status = await statusResponse.json();
        if (status.status === "error") throw new Error(`${meta.label} download failed: ${status.error || "The official source could not stage the model."}`);
        if (status.status === "cancelled") throw new Error(`${meta.label} download was cancelled on the local relay.`);
        const total = Number(status.total || meta.sizeEstimate || meta.bytes || 0);
        const loaded = Number(status.loaded || 0);
        if (status.status === "complete") {
          finished = status;
          const stagedBytes = Number(status.bytes);
          const stagedSha = String(status.sha256 || "");
          if (!Number.isSafeInteger(stagedBytes) || stagedBytes <= 0 || stagedBytes > Number(meta.maxBytes))
            throw new Error(`${meta.label} relay returned an invalid or excessive model size (${stagedBytes || "unknown"} bytes).`);
          if (!/^[a-f0-9]{64}$/i.test(stagedSha) || status.format !== "katago-binary-gzip")
            throw new Error(`${meta.label} relay did not provide a valid binary-gzip fingerprint.`);
          if (expectedBytes && expectedBytes !== stagedBytes)
            throw new Error(`${meta.label} relay returned ${stagedBytes.toLocaleString()} bytes; expected the pinned ${expectedBytes.toLocaleString()}.`);
          if (expectedSha256 && expectedSha256.toLowerCase() !== stagedSha.toLowerCase())
            throw new Error(`${meta.label} relay SHA-256 does not match the pinned network.`);
          expectedBytes = stagedBytes;
          expectedSha256 = stagedSha;
          source = String(status.source || "official");
          onProgress({ stage: "transferring", message: `Transferring verified ${meta.label} to this browser…`, loaded: 0, total: expectedBytes });
          response = await fetchImpl(fileUrl, requestOptions);
          throwIfCancelled();
          if (!response.ok) throw new Error(`${meta.label} verified file relay failed (HTTP ${response.status}).`);
          const fileSha = response.headers?.get?.("x-model-sha256");
          const fileBytes = Number(response.headers?.get?.("x-model-bytes") || response.headers?.get?.("content-length") || 0);
          if (String(fileSha || "").toLowerCase() !== expectedSha256.toLowerCase() || fileBytes !== expectedBytes || response.headers?.get?.("x-model-format") !== "katago-binary-gzip")
            throw new Error(`${meta.label} verified-file response did not match the completed transfer fingerprint.`);
          break;
        }
        onProgress({
          stage: status.status === "connecting" ? "connecting" : "downloading",
          message: status.status === "connecting"
            ? `Connecting to the official source for ${meta.label}…`
            : `Downloading ${meta.label} · ${(loaded / 1_000_000).toFixed(1)} / ${total ? (total / 1_000_000).toFixed(1) : "unknown"} MB`,
          loaded, total,
        });
        await new Promise((resolve, reject) => {
          const timer = setTimeout(done, 150);
          function done() { signal?.removeEventListener("abort", abort); resolve(); }
          function abort() { clearTimeout(timer); signal?.removeEventListener("abort", abort); const error = new Error(`${meta.label} download cancelled.`); error.name = "AbortError"; reject(error); }
          signal?.addEventListener("abort", abort, { once: true });
          if (signal?.aborted) abort();
        });
      }
    } catch (error) {
      // Release an errored/cancelled staged transfer without the aborted signal.
      try { await fetchImpl(cleanupUrl, { method: "GET", mode: "same-origin", credentials: "same-origin", cache: "no-store" }); } catch {}
      throw error;
    }
  } else {
    response = await fetchImpl(target.href, requestOptions);
    throwIfCancelled();
    if (!response.ok) {
      const detail = (await response.text().catch(() => "")).trim().slice(0, 1000);
      const hostingHint = target.pathname.endsWith("model-download.php")
        ? " Confirm site-play/model-download.php was uploaded and that PHP cURL or allow_url_fopen is enabled."
        : "";
      throw new Error(`${meta.label} download failed (HTTP ${response.status})${detail ? `: ${detail}` : "."}${hostingHint}`);
    }
    const declaredBytes = Number(response.headers?.get?.("content-length") || response.headers?.get?.("x-model-bytes") || 0);
    const responseSha = response.headers?.get?.("x-model-sha256") || null;
    const responseFormat = response.headers?.get?.("x-model-format") || null;
    if (responseFormat && meta.format && responseFormat !== meta.format)
      throw new Error(`${meta.label} source returned format ${responseFormat}; expected ${meta.format}.`);
    if (dynamicIntegrity) {
      if (declaredBytes && declaredBytes > Number(meta.maxBytes))
        throw new Error(`${meta.label} source declared an excessive file size (${declaredBytes.toLocaleString()} bytes).`);
      if (expectedBytes && declaredBytes && expectedBytes !== declaredBytes)
        throw new Error(`${meta.label} source returned ${declaredBytes.toLocaleString()} bytes; expected the pinned ${expectedBytes.toLocaleString()}.`);
      expectedBytes = declaredBytes || expectedBytes;
      if (responseSha && expectedSha256 && responseSha.toLowerCase() !== expectedSha256.toLowerCase())
        throw new Error(`${meta.label} source SHA-256 header does not match the pinned network.`);
      expectedSha256 = responseSha || expectedSha256;
    } else {
      if (declaredBytes && declaredBytes !== expectedBytes)
        throw new Error(`${meta.label} source returned ${declaredBytes.toLocaleString()} bytes; expected ${expectedBytes.toLocaleString()}.`);
      if (responseSha && expectedSha256 && responseSha.toLowerCase() !== expectedSha256.toLowerCase())
        throw new Error(`${meta.label} source SHA-256 header does not match the pinned network.`);
    }
    source = String(response.headers?.get?.("x-model-source") || "official");
  }

  throwIfCancelled();
  if (!response.body?.tee) {
    const data = new Uint8Array(await response.arrayBuffer());
    response = new Response(data, { headers: response.headers });
  }
  const maxBytes = dynamicIntegrity ? Number(meta.maxBytes) : expectedBytes;
  const stageKey = `${cacheKey}${String(cacheKey).includes("?") ? "&" : "?"}__gobf_staging=${encodeURIComponent(id)}`;
  await cache.delete?.(stageKey);
  const format = String(meta.format || response.headers?.get?.("x-model-format") || "");
  const verifyGzip = /gzip$/i.test(format);
  if (verifyGzip && typeof DecompressionStream !== "function")
    throw new Error("This browser cannot validate gzip model files; update to a current browser and retry.");

  const [storageStream, verificationStream] = response.body.tee();
  const [hashStream, gzipStream] = verifyGzip ? verificationStream.tee() : [verificationStream, null];
  const storageReader = storageStream.getReader();
  const hashReader = hashStream.getReader();
  const gzipReader = verifyGzip
    ? gzipStream.pipeThrough(new DecompressionStream("gzip")).getReader()
    : null;
  let abortCancellation = null;
  const cancelBranches = reason => Promise.allSettled([
    storageReader.cancel(reason),
    hashReader.cancel(reason),
    ...(gzipReader ? [gzipReader.cancel(reason)] : []),
  ]);
  const abortBranches = () => {
    const reason = new Error(`${meta.label} download cancelled.`);
    reason.name = "AbortError";
    abortCancellation ||= cancelBranches(reason);
  };
  signal?.addEventListener("abort", abortBranches, { once: true });

  const storageBody = new ReadableStream({
    async pull(controller) {
      try {
        const { done, value } = await storageReader.read();
        if (done) {
          if (abortCancellation) await abortCancellation;
          controller.close();
          storageReader.releaseLock();
        } else controller.enqueue(value);
      } catch (error) {
        controller.error(error);
      }
    },
    cancel(reason) { return storageReader.cancel(reason); },
  });
  const storageHeaders = new Headers({
    "Content-Type": "application/gzip",
    "X-Model-Source": source,
    ...(format ? { "X-Model-Format": format } : {}),
    ...(expectedBytes ? { "Content-Length": String(expectedBytes) } : {}),
  });
  const cacheWrite = cache.put(stageKey, new Response(storageBody, { status: 200, headers: storageHeaders }));
  const hashRead = (async () => {
    const hash = createSha256();
    let loaded = 0;
    try {
      while (true) {
        throwIfCancelled();
        const { done, value } = await hashReader.read();
        if (done) break;
        loaded += value.byteLength;
        if (loaded > maxBytes || (expectedBytes && loaded > expectedBytes))
          throw new Error(`${meta.label} download exceeded its allowed byte count.`);
        hash.update(value);
        const total = expectedBytes || Number(meta.sizeEstimate || 0);
        onProgress({
          stage: dynamicIntegrity ? "transferring" : "downloading",
          message: `${dynamicIntegrity ? "Transferring" : "Downloading"} ${meta.label} · ${(loaded / 1_000_000).toFixed(1)} / ${total ? (total / 1_000_000).toFixed(1) : "unknown"} MB`,
          loaded, total,
        });
      }
      return { loaded, sha256: hash.digest() };
    } finally {
      if (abortCancellation) await abortCancellation;
      hashReader.releaseLock();
    }
  })();
  const gzipRead = gzipReader ? (async () => {
    const maxDecompressed = Number(meta.maxDecompressedBytes || 0);
    const minDecompressed = Number(meta.minDecompressedBytes || 0);
    let decompressed = 0;
    try {
      while (true) {
        throwIfCancelled();
        const { done, value } = await gzipReader.read();
        if (done) break;
        decompressed += value.byteLength;
        if (maxDecompressed && decompressed > maxDecompressed)
          throw new Error(`${meta.label} expands beyond its ${maxDecompressed.toLocaleString()}-byte safety limit.`);
      }
      if (minDecompressed && decompressed < minDecompressed)
        throw new Error(`${meta.label} expands to only ${decompressed.toLocaleString()} bytes; expected at least ${minDecompressed.toLocaleString()}.`);
      return decompressed;
    } finally {
      if (abortCancellation) await abortCancellation;
      gzipReader.releaseLock();
    }
  })() : Promise.resolve(null);

  let loaded = 0;
  let actualSha256 = null;
  try {
    const [, fingerprint] = await Promise.all([cacheWrite, hashRead, gzipRead]);
    loaded = fingerprint.loaded;
    actualSha256 = fingerprint.sha256;
    if (!Number.isSafeInteger(loaded) || loaded <= 0 || loaded > maxBytes)
      throw new Error(`${meta.label} returned an invalid or excessive byte count (${loaded || "unknown"}).`);
    if (expectedBytes && loaded !== expectedBytes)
      throw new Error(`${meta.label} download was incomplete: expected ${expectedBytes.toLocaleString()} bytes, received ${loaded.toLocaleString()}.`);
    if (expectedSha256 && actualSha256.toLowerCase() !== String(expectedSha256).toLowerCase())
      throw new Error(`${meta.label} SHA-256 mismatch; the download was rejected and was not installed.`);

    onProgress({ stage: "verifying", message: `Verifying ${meta.label} SHA-256 and gzip integrity…`, loaded, total: expectedBytes || loaded });
    const staged = await cache.match(stageKey);
    if (!staged) throw new Error(`${meta.label} download finished but its temporary browser-cache entry is missing.`);
    const finalHeaders = new Headers(staged.headers);
    finalHeaders.set("Content-Length", String(loaded));
    finalHeaders.set("X-Content-SHA256", actualSha256);
    finalHeaders.set("X-Model-Source", source);
    if (format) finalHeaders.set("X-Model-Format", format);
    if (meta.modelFile) finalHeaders.set("X-Model-FileName", meta.modelFile);
    await cache.put(cacheKey, new Response(staged.body, { status: 200, headers: finalHeaders }));
    await cache.delete?.(stageKey);
  } catch (error) {
    abortCancellation ||= cancelBranches(error);
    await abortCancellation;
    await Promise.allSettled([cacheWrite, hashRead, gzipRead]);
    await cache.delete?.(stageKey);
    await cache.delete?.(cacheKey);
    if (signal?.aborted || error?.name === "AbortError") {
      const cancelled = new Error(`${meta.label} download cancelled.`);
      cancelled.name = "AbortError";
      throw cancelled;
    }
    throw error;
  } finally {
    signal?.removeEventListener("abort", abortBranches);
  }

  onProgress({ stage: "complete", message: `${meta.label} installed and verified.`, loaded, total: expectedBytes || loaded });
  return { alreadyInstalled: false, bytes: loaded, sha256: actualSha256, source };
}
