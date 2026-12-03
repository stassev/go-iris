/* Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later */
/*
 * Model indirection for the dedicated Play site.
 * BrowserKataGo receives the correct extension/format for the selected model;
 * only a locally cached model whose transfer SHA was verified is substituted.
 */
const CACHE_NAME = "gobf-play-models-v1";
const MODEL_ROOT = "__model-cache__/";
const HUMAN_ASSET = "engine/b18c384nbt-humanv0.bin.gz";
const MANIFEST_ASSET = "engine/engine-assets.json";
const MODEL_INFO = {
  b6c96: {
    sha256: "48d6754de3c4754f95bf6a5ca40957a49e5e915aaaeede133a17b9ccf8fa5fcb",
    asset: "engine/model-b10c128.txt.gz", format: "katago-text-gzip",
  },
  b10c128: {
    sha256: "3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4",
    asset: "engine/model-b10c128.txt.gz", format: "katago-text-gzip",
  },
  tf3b11c768: {
    sha256: null, asset: "engine/model-tf3-b11c768.bin.gz", format: "katago-binary-gzip", minModelVersion: 17,
  },
  b18c384nbt: {
    sha256: null, asset: "engine/model-b18c384nbt.bin.gz", format: "katago-binary-gzip", minModelVersion: 14,
  },
  b20c256: {
    sha256: null, asset: "engine/model-b20c256x2.bin.gz", format: "katago-binary-gzip", minModelVersion: 8,
  },
  b28c512nbt: {
    sha256: null, asset: "engine/model-b28c512nbt.bin.gz", format: "katago-binary-gzip", minModelVersion: 15,
  },
  b40c768nbt: {
    sha256: null, asset: "engine/model-b40c768nbt.bin.gz", format: "katago-binary-gzip", minModelVersion: 15,
  },
  humanSL: {
    sha256: "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5",
    asset: HUMAN_ASSET, format: "katago-binary-gzip",
  },
};

self.addEventListener("install", event => event.waitUntil(self.skipWaiting()));
self.addEventListener("activate", event => event.waitUntil(self.clients.claim()));

function scopedUrl(relativePath) { return new URL(relativePath, self.registration.scope).href; }
async function modelCache() { return caches.open(CACHE_NAME); }
async function activeConfig() {
  const cache = await modelCache();
  const response = await cache.match(scopedUrl(`${MODEL_ROOT}active.json`));
  if (!response) return null;
  try { return await response.json(); } catch { return null; }
}
async function cachedModel(id) {
  const cache = await modelCache();
  return cache.match(scopedUrl(`${MODEL_ROOT}weights/${id}.gz`));
}
function unavailable(message) {
  return new Response(message, { status: 503, headers: { "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "no-store" } });
}
function validSha(value) { return /^[a-f0-9]{64}$/i.test(String(value || "")); }

self.addEventListener("fetch", event => {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  const scope = new URL(self.registration.scope);
  if (url.origin !== scope.origin || !url.pathname.startsWith(scope.pathname)) return;
  const relativePath = url.pathname.slice(scope.pathname.length);

  if (relativePath === MANIFEST_ASSET) {
    event.respondWith((async () => {
      const network = await fetch(request);
      if (!network.ok) return network;
      const manifest = await network.clone().json();
      const config = await activeConfig();
      const modelId = config?.standardModelId;
      const baseInfo = MODEL_INFO[modelId];
      const modelFile = String(config?.modelFile || baseInfo?.asset?.split("/").at(-1) || "");
      const modelFormat = String(config?.modelFormat || baseInfo?.format || "");
      const modelMinVersion = Number(config?.modelMinVersion ?? baseInfo?.minModelVersion ?? 0);
      if (!modelId || modelId === "humanSL" || !modelFile || !/^[A-Za-z0-9._-]+\.(?:bin|txt)\.gz$/i.test(modelFile) ||
          !["katago-binary-gzip", "katago-text-gzip"].includes(modelFormat))
        return unavailable("No supported standard KataGo network is selected in this browser profile.");
      const payload = await cachedModel(modelId);
      if (!payload) return unavailable(`Selected standard model ${modelId} is missing from the verified local model cache.`);
      const cachedSha = payload.headers.get("X-Content-SHA256") || baseInfo?.sha256;
      if (!validSha(cachedSha)) return unavailable(`Selected model ${modelId} has no valid verified SHA-256 cache record; download it again.`);
      manifest.activeModelId = modelId;
      manifest.activeNetwork = {
        id: modelId, family: String(config?.modelFamily || modelId),
        file: modelFile, format: modelFormat, minModelVersion: modelMinVersion,
      };
      manifest.model = modelFile;
      manifest.modelFormat = modelFormat;
      manifest.modelMinVersion = modelMinVersion;
      manifest.modelBytes = Number(payload.headers.get("Content-Length") || 0) || null;
      manifest.sha256 = { ...(manifest.sha256 || {}), model: cachedSha };

      const humanId = String(config?.humanModelId || "humanSL");
      const humanInfo = MODEL_INFO[humanId];
      const humanPayload = await cachedModel(humanId);
      if (humanPayload) {
        const humanFile = String(config?.humanModelFile || humanInfo?.asset?.split("/").at(-1) || "");
        const humanSha = humanPayload.headers.get("X-Content-SHA256") || humanInfo?.sha256;
        if (!validSha(humanSha) || !/^[A-Za-z0-9._-]+\.bin\.gz$/i.test(humanFile))
          return unavailable("The selected Human SL model has no valid verified cache fingerprint or filename.");
        manifest.humanModelId = humanId;
        manifest.humanModel = humanFile;
        manifest.humanModelBytes = Number(config?.humanModelBytes || humanPayload.headers.get("Content-Length") || 0) || null;
        manifest.humanModelMetaEncoderVersion = Number(config?.humanModelMetaEncoderVersion ?? 1);
        manifest.sha256 = { ...(manifest.sha256 || {}), humanModel: humanSha };
      }
      const headers = new Headers(network.headers);
      headers.set("Content-Type", "application/json; charset=utf-8");
      headers.delete("Content-Length");
      headers.set("Cache-Control", "no-store");
      return new Response(JSON.stringify(manifest), { status: 200, headers });
    })());
    return;
  }

  // Standard and Human SL network URLs are resolved dynamically from the
  // selected cached models; unrelated engine assets pass through untouched.
  if (relativePath.startsWith("engine/") && /\.(?:bin|txt)\.gz$/i.test(relativePath)) {
    event.respondWith((async () => {
      const config = await activeConfig();
      const modelId = config?.standardModelId;
      const baseInfo = MODEL_INFO[modelId];
      const modelFile = String(config?.modelFile || baseInfo?.asset?.split("/").at(-1) || "");
      if (relativePath === `engine/${modelFile}` && modelId && modelId !== "humanSL") {
        const response = await cachedModel(modelId);
        if (!response) return unavailable(`Selected standard network ${modelId} is not cached. Select/download it in the Play site first.`);
        const sha = response.headers.get("X-Content-SHA256") || baseInfo?.sha256;
        if (!validSha(sha)) return unavailable(`Selected model ${modelId} is missing its verified SHA-256 cache record.`);
        const headers = new Headers(response.headers);
        headers.set("Cache-Control", "no-store"); headers.set("X-Content-SHA256", sha);
        return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
      }
      const humanId = String(config?.humanModelId || "humanSL");
      const humanInfo = MODEL_INFO[humanId];
      const humanFile = String(config?.humanModelFile || humanInfo?.asset?.split("/").at(-1) || "");
      if (relativePath === `engine/${humanFile}`) {
        const response = await cachedModel(humanId);
        if (!response) return unavailable("Human SL is not installed in this browser profile. Download or import it in the Play site's Networks panel first.");
        const sha = response.headers.get("X-Content-SHA256") || humanInfo?.sha256;
        if (!validSha(sha)) return unavailable("The Human SL model does not have a verified SHA-256 cache record.");
        const headers = new Headers(response.headers); headers.set("X-Content-SHA256", sha); headers.set("Cache-Control", "no-store");
        return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
      }
      // A model-looking engine URL that is not the selected standard or Human
      // SL asset is never allowed to fall through to the site host. That would
      // risk silently loading a bundled baseline network under the wrong
      // filename/format when model profiles are switched.
      return unavailable(`Engine model asset ${relativePath} does not match the verified network selected in this browser profile.`);
    })());
    return;
  }
});
