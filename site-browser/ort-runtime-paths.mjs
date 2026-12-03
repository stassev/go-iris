// Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
// ONNX Runtime Web imports its WASM companion .mjs file dynamically. Its
// wasmPaths prefix must therefore be an absolute URL, not a relative/bare
// module specifier. Resolve it against the current static page so deployments
// at /, /site-browser/, or an arbitrary hosting subpath all work.
export function resolveOrtWasmPathPrefix(configuredBase, documentBase, fallbackBase) {
  const configured = String(configuredBase || fallbackBase || "").trim();
  if (!configured) {
    throw new TypeError("ONNX Runtime Web WASM path is not configured.");
  }
  const resolved = new URL(configured, documentBase);
  if (!resolved.pathname.endsWith("/")) {
    resolved.pathname = `${resolved.pathname}/`;
  }
  return resolved.href;
}
