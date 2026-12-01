// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
// Model and ONNX Runtime Web paths are local to this static-site directory.
window.GO_BOARD_BROWSER_CONFIG = {
  manifestUrl: "models/manifest.json",
  modelsBaseUrl: "models/",
  browserKataGoBaseUrl: "engine/",
  onnxRuntimeVersion: "1.31.1",
  ortScriptUrl: "vendor/onnxruntime-web/ort.min.js",
  wasmBaseUrl: "vendor/onnxruntime-web/",
  executionProvider: "wasm",
  blurSigmaPx: 0.65,
  occlusionThreshold: 0.55,
  minStateConfidence: 0.55,
  // Public OGS OAuth application ID (not a secret). Register a PKCE-enabled
  // public application and set the exact deployed static-page redirect URI.
  // Leave blank to let each user paste the public client ID in the UI.
  ogsClientId: "",
};
