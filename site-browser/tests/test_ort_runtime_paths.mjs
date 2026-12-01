// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import assert from "node:assert/strict";
import { resolveOrtWasmPathPrefix } from "../ort-runtime-paths.mjs";

const page = "http://127.0.0.1:8766/site-browser/index.html?physical=1&integrated=1";
assert.equal(
  resolveOrtWasmPathPrefix("vendor/onnxruntime-web/", page, "https://cdn.example/ort/dist/"),
  "http://127.0.0.1:8766/site-browser/vendor/onnxruntime-web/",
  "relative vendor path must become an absolute same-origin URL under site-browser"
);
assert.equal(
  resolveOrtWasmPathPrefix("vendor/onnxruntime-web", page, "https://cdn.example/ort/dist/"),
  "http://127.0.0.1:8766/site-browser/vendor/onnxruntime-web/",
  "missing trailing slash must be normalized"
);
assert.equal(
  resolveOrtWasmPathPrefix("/static/ort/", page, "https://cdn.example/ort/dist/"),
  "http://127.0.0.1:8766/static/ort/",
  "root-relative path must remain on the same origin"
);
assert.equal(
  resolveOrtWasmPathPrefix("https://cdn.example/ort/1.31.1/dist/", page, "https://cdn.example/fallback/"),
  "https://cdn.example/ort/1.31.1/dist/",
  "absolute CDN URL must remain unchanged"
);
assert.throws(
  () => resolveOrtWasmPathPrefix("", page, ""),
  /not configured/,
  "missing local and fallback paths must fail clearly"
);
console.log("ONNX Runtime WASM URL tests passed (relative, root-relative, absolute CDN and trailing-slash paths).");
