#!/usr/bin/env bash
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
# Install the optional Playwright + Chromium runtime used by the real threaded-search E2E test.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
command -v npm >/dev/null 2>&1 || { echo "[browser-e2e-install] ERROR: npm is required (install Node.js 20+)." >&2; exit 2; }
command -v npx >/dev/null 2>&1 || { echo "[browser-e2e-install] ERROR: npx is required (install Node.js 20+)." >&2; exit 2; }
cd "$ROOT"
echo "[browser-e2e-install] Installing Playwright without changing package.json/package-lock.json…"
npm install --no-save --package-lock=false playwright
echo "[browser-e2e-install] Installing Chromium browser runtime…"
npx playwright install chromium
echo "[browser-e2e-install] Done. Run KATAGO_BROWSER_E2E=1 ./tools/build_browser_katago.sh to require the real browser search test."
