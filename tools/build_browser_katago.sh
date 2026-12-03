#!/usr/bin/env bash
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
# Reproducibly assemble the real threaded KataGo WASM engine for this static site.
# Downloads and verifies the official g170e b10c128 network, patches upstream for
# arbitrary SGF/photo root setups, builds both evaluation and threaded-search WASM,
# executes CPU/model/ABI/root-setup tests, then installs site-browser/engine assets.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# The native engine build must never mutate author-maintained browser weight notices.
# shellcheck source=tools/preserve_site_browser_weights_licence.sh
source "$ROOT/tools/preserve_site_browser_weights_licence.sh"
GO_BOARD_FELLOW_EMSDK_ROOT="${EMSDK_INSTALL_ROOT:-${EMSDK_DIR:-$HOME/emsdk}}"
export EMSDK_INSTALL_ROOT="$GO_BOARD_FELLOW_EMSDK_ROOT"
UPSTREAM_URL="https://github.com/saigo-online/katago-webgpu.git"
# This exact upstream revision is the source layout validated by the project's
# root-position/Human-SL patcher. Override only when intentionally upgrading it.
UPSTREAM_REF="${KATAGO_WEBGPU_REF:-d5ad1c0423dba989c60a2f06b1848e7eec2b5941}"
EXPECTED_EMSDK_VERSION="${EMSDK_VERSION:-6.0.13}"
MODEL_ID="g170e-b10c128-s1141046784-d204142634"
MODEL_UPSTREAM_NAME="kata1-b10c128-s1141046784-d204142634.txt.gz"
ENGINE_DIR="$ROOT/site-browser/engine"
MODEL_FILE="$ENGINE_DIR/model-b10c128.txt.gz"
HUMAN_MODEL_ID="b18c384nbt-humanv0"
HUMAN_MODEL_FILE="$ENGINE_DIR/$HUMAN_MODEL_ID.bin.gz"
WORK_ROOT="${KATAGO_WEBGPU_BUILD_ROOT:-${TMPDIR:-/tmp}/gbf-katago-webgpu-build}"
UPSTREAM="$WORK_ROOT/katago-webgpu"
LOG_DIR="$ROOT/build-logs"
ASSET_INSTALL_STARTED=0
PLAY_WORKFLOW_E2E_RESULT="not run"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/katago-wasm-$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "$LOG_FILE") 2>&1

fail() { echo "[build] ERROR: $*" >&2; exit 2; }
on_error() {
  rc=$?
  if [[ "$ASSET_INSTALL_STARTED" == "1" ]]; then
    rm -f "$ENGINE_DIR/engine-assets.json"
    echo "[build] Removed incomplete engine manifest; do not publish this engine output." >&2
  fi
  echo "[build] FAILED (exit $rc) at line ${BASH_LINENO[0]:-unknown}. Full log: $LOG_FILE" >&2
  echo "[build] No completed engine manifest is written until all compile and smoke tests pass." >&2
  if [[ "$ASSET_INSTALL_STARTED" == "0" ]]; then
    echo "[build] The previously installed browser engine assets were intentionally left unchanged because validation failed before installation." >&2
    echo "[build] The previously installed engine remains in place. Standard KataGo can continue if it satisfies the standard API checks; Human SL requires the newer dual-evaluator runtime until this build completes." >&2
  fi
  exit "$rc"
}
trap on_error ERR
if [[ "${DEBUG:-0}" == "1" ]]; then export PS4='+ [${BASH_SOURCE##*/}:${LINENO}] '; set -x; fi

printf '\n=== Go-Board-Fellow-NN Browser KataGo build ===\n'
echo "[build] Project: $ROOT"
echo "[build] Log: $LOG_FILE"
echo "[build] Upstream: $UPSTREAM_URL @ $UPSTREAM_REF"
echo "[build] Standard network: $MODEL_ID (CC0 g170 family)"
echo "[build] Optional Human SL network: $HUMAN_MODEL_ID (downloaded now, browser-loaded only on selection)"

for tool in git python3 node tee; do command -v "$tool" >/dev/null 2>&1 || fail "required command not found: $tool"; done
NODE_VERSION="$(node --version)"
NODE_MAJOR="${NODE_VERSION#v}"; NODE_MAJOR="${NODE_MAJOR%%.*}"
[[ "$NODE_MAJOR" =~ ^[0-9]+$ ]] && (( NODE_MAJOR >= 20 )) || fail "Node.js 20+ is required for upstream WASM smoke tests (found $NODE_VERSION)."
[[ -f "$GO_BOARD_FELLOW_EMSDK_ROOT/emsdk_env.sh" ]] || fail "Emscripten SDK not found at $GO_BOARD_FELLOW_EMSDK_ROOT. Run ./tools/setup_browser_katago.sh, or set EMSDK_DIR to an installed SDK."
# shellcheck disable=SC1090
source "$GO_BOARD_FELLOW_EMSDK_ROOT/emsdk_env.sh" >/dev/null
command -v emcc >/dev/null 2>&1 || fail "emcc unavailable after sourcing $GO_BOARD_FELLOW_EMSDK_ROOT/emsdk_env.sh"
EMCC_OUTPUT="$(emcc --version)"
EMCC_VERSION="${EMCC_OUTPUT%%$'\n'*}"
EMCC_MAJOR="$(python3 - "$EMCC_VERSION" <<'PY'
import re,sys
m=re.search(r"(?:emcc|Emscripten)[^0-9]*([0-9]+)\.",sys.argv[1],re.I)
print(m.group(1) if m else "0")
PY
)"
[[ "$EMCC_MAJOR" =~ ^[0-9]+$ ]] && (( EMCC_MAJOR >= 6 )) || fail "Emscripten 6+ is required; detected: $EMCC_VERSION"
EMCC_SEMVER="$(python3 - "$EMCC_VERSION" <<'PYVER'
import re,sys
m=re.search(r"\b([0-9]+\.[0-9]+\.[0-9]+)\b",sys.argv[1])
print(m.group(1) if m else "")
PYVER
)"
[[ "$EMCC_SEMVER" == "$EXPECTED_EMSDK_VERSION" ]] || fail "This release is validated with Emscripten $EXPECTED_EMSDK_VERSION; found $EMCC_SEMVER ($EMCC_VERSION). Set EMSDK_VERSION explicitly to select a different SDK after validating it."
echo "[build] Node: $NODE_VERSION"
echo "[build] Compiler: $EMCC_VERSION"
if [[ ! -d /usr/include/eigen3/Eigen ]]; then
  fail "Eigen headers missing at /usr/include/eigen3/Eigen. Install eigen (Manjaro/Arch: sudo pacman -S --needed eigen; Debian/Ubuntu: sudo apt install libeigen3-dev), then rerun."
fi

# The known model is fetched automatically and verified against a pinned byte count,
# SHA-256, and complete gzip stream. KATAGO_B10_NET is only an alternate source for
# the exact same bytes; a different model is intentionally rejected by the frontend.
if [[ -n "${KATAGO_B10_NET:-}" ]]; then
  python3 "$ROOT/tools/download_katago_model.py" --output "$MODEL_FILE" --source-file "$KATAGO_B10_NET"
else
  python3 "$ROOT/tools/download_katago_model.py" --output "$MODEL_FILE"
fi
# The Human SL model is distributed under its own KataGo Neural Network License,
# not the CC0 g170 license. Fetch it at site-build time; the browser lazily downloads
# it only after a visitor selects Human SL and caches it locally after SHA verification.
if [[ -n "${KATAGO_HUMAN_NET:-}" ]]; then
  python3 "$ROOT/tools/download_katago_human_model.py" --output "$HUMAN_MODEL_FILE" --source-file "$KATAGO_HUMAN_NET"
else
  python3 "$ROOT/tools/download_katago_human_model.py" --output "$HUMAN_MODEL_FILE"
fi
install -m 0644 "$ROOT/site-browser/models/HUMAN-SL-NETWORK-LICENSE.txt" "$ENGINE_DIR/HUMAN-SL-NETWORK-LICENSE.txt"

mkdir -p "$WORK_ROOT"
if [[ ! -d "$UPSTREAM/.git" ]]; then
  if [[ -e "$UPSTREAM" ]]; then fail "$UPSTREAM exists but is not a Git checkout; remove it or set KATAGO_WEBGPU_BUILD_ROOT to a clean path."; fi
  echo "[upstream] Cloning KataGo WebGPU source (no model or credentials are fetched from a service account)."
  git clone --filter=blob:none "$UPSTREAM_URL" "$UPSTREAM"
fi
echo "[upstream] Fetching ref: $UPSTREAM_REF"
git -C "$UPSTREAM" fetch --depth 1 origin "$UPSTREAM_REF"
git -C "$UPSTREAM" checkout --detach FETCH_HEAD
# Rebuilds always start clean. This restores patched files to the exact fetched commit.
git -C "$UPSTREAM" reset --hard FETCH_HEAD
UPSTREAM_COMMIT="$(git -C "$UPSTREAM" rev-parse HEAD)"
UPSTREAM_DATE="$(git -C "$UPSTREAM" show -s --format=%cI HEAD)"
echo "[upstream] Exact source commit: $UPSTREAM_COMMIT ($UPSTREAM_DATE)"

for required in \
  "$UPSTREAM/cpp/kataeval/kataeval.cpp" \
  "$UPSTREAM/scripts/build-eval.sh" \
  "$UPSTREAM/web/demo/kata-worker.js" \
  "$UPSTREAM/LICENSE" \
  "$UPSTREAM/web/test-search-mt.mjs" \
  "$UPSTREAM/web/test-fallback.mjs" \
  "$UPSTREAM/web/test-eval.mjs" \
  "$UPSTREAM/web/test-handicap.mjs"; do
  [[ -s "$required" ]] || fail "upstream layout mismatch; required file missing: $required"
done

# This official B10 network is text-float format. Preserve .txt.gz in the model
# filename consumed by KataGo: desc.cpp selects the parser from the supplied path.
mkdir -p "$UPSTREAM/cpp/tests/models"
install -m 0644 "$MODEL_FILE" "$UPSTREAM/cpp/tests/models/$MODEL_ID.txt.gz"
python3 "$ROOT/tools/patch_katago_webgpu.py" \
  "$UPSTREAM/cpp/kataeval/kataeval.cpp" \
  "$UPSTREAM/scripts/build-eval.sh" \
  "$UPSTREAM/web/demo/kata-worker.js" \
  "$UPSTREAM/web/test-fallback.mjs" \
  "$UPSTREAM/web/test-eval.mjs" \
  "$UPSTREAM/web/test-handicap.mjs"

# Stage 1: non-threaded evaluator used to test that the compressed net loads and
# inference produces finite outputs on the Eigen CPU fallback (Node has no WebGPU).
echo "[build] Building non-threaded evaluator (CPU/WebGPU evaluation ABI)…"
(
  cd "$UPSTREAM"
  MT=0 bash scripts/build-eval.sh
  node web/test-fallback.mjs
  node web/test-eval.mjs web/demo/model-b10c128.txt.gz
  node web/test-handicap.mjs web/demo/model-b10c128.txt.gz
)

# Stage 2: threaded build. This is the actual opponent / analysis engine; MT=1 is
# required for KataGo's real search implementation (AsyncBot / NNEvaluator).
echo "[build] Building threaded KataGo search worker (real search, 8 search-thread ceiling)…"
(
  cd "$UPSTREAM"
  MT=1 bash scripts/build-eval.sh
  # The module is imported into kata-worker.js. Patch Emscripten's generated
  # allocator to spawn kataeval-mt.js itself as the pthread worker entrypoint.
  python3 "$ROOT/tools/patch_emscripten_pthread_bootstrap.py" web/demo/kataeval-mt.js
  node web/test-search-mt.mjs
)

# Exercise the project-specific setup-board C API on the real threaded build. This
# validates a non-empty photo/SGF root, one branch move, the returned board and an
# intentionally illegal replay; it is not merely a Worker mock or source-fixture test.
# The default test covers raw Human SL repeated turns. The non-default stronger
# dual-evaluator search test is opt-in so it cannot block ordinary setup.
if [[ "${KATAGO_TEST_HUMAN_SL_GUIDED_SEARCH:-0}" == "1" ]]; then
  echo "[tests] Optional higher-visit Human SL guided-search diagnostic enabled."
else
  echo "[tests] Optional higher-visit Human SL guided-search diagnostic skipped (set KATAGO_TEST_HUMAN_SL_GUIDED_SEARCH=1 to run it)."
fi
node "$ROOT/tools/test_katago_root_setup.mjs" \
  "$UPSTREAM/web/demo/kataeval-mt.js" \
  "$UPSTREAM/web/demo/model-b10c128.txt.gz" \
  "$HUMAN_MODEL_FILE"

# Project browser suites are independent of compilation but are repeated here so a
# user gets one self-contained command and one useful build log.
echo "[tests] Running the photo-recognition browser JavaScript regression suites…"
PHOTO_BROWSER_TESTS=(
  test_ort_runtime_paths.mjs
  test-grid-decoder.mjs
  test-grid-input-color.mjs
  test-opencv-resampling.mjs
  test_adaptive_white_balance.mjs
  test_browser_katago.mjs
  test_game_tree.mjs
  test_geometry.mjs
  test_go_game.mjs
  test_manual_grid_fit.mjs
  test_online_providers.mjs
  test_physical_white_balance_session.mjs
)
for test_name in "${PHOTO_BROWSER_TESTS[@]}"; do
  test_file="$ROOT/site-browser/tests/$test_name"
  [[ -f "$test_file" ]] || fail "required photo-recognition regression suite is missing: $test_name"
  echo "[tests] node site-browser/tests/$test_name"
  node "$test_file"
done

SRC="$UPSTREAM/web/demo"
for f in kata-worker.js kataeval-mt.js kataeval-mt.wasm model-b10c128.txt.gz; do
  [[ -s "$SRC/$f" ]] || fail "upstream build did not produce required asset: $SRC/$f"
done
mkdir -p "$ENGINE_DIR"
# The previous manifest must not survive a partial replacement of generated assets.
# Invalidate it only after compilation, upstream tests and project tests have passed.
ASSET_INSTALL_STARTED=1
rm -f "$ENGINE_DIR/engine-assets.json"
install -m 0644 "$SRC/kata-worker.js" "$ENGINE_DIR/kata-worker.js"
install -m 0644 "$SRC/kataeval-mt.js" "$ENGINE_DIR/kataeval-mt.js"
install -m 0644 "$SRC/kataeval-mt.wasm" "$ENGINE_DIR/kataeval-mt.wasm"
install -m 0644 "$SRC/model-b10c128.txt.gz" "$ENGINE_DIR/model-b10c128.txt.gz"
# The optional large Human SL network is already downloaded and verified above.
install -m 0644 "$UPSTREAM/LICENSE" "$ENGINE_DIR/UPSTREAM-LICENSE.txt"

python3 - "$ENGINE_DIR" "$UPSTREAM_COMMIT" "$UPSTREAM_URL" "$MODEL_ID" "$MODEL_UPSTREAM_NAME" "$UPSTREAM_REF" "$EMCC_SEMVER" <<'PY'
import hashlib, json, pathlib, sys
engine = pathlib.Path(sys.argv[1])
commit, upstream, model_id, model_source_name, upstream_ref, emscripten_version = sys.argv[2:]
def source_used(filename, fallback):
    note = engine / (filename + ".source.json")
    if note.is_file():
        try:
            data = json.loads(note.read_text(encoding="utf-8"))
            return data.get("source_url", fallback)
        except (OSError, ValueError, TypeError):
            pass
    return fallback
model_source_used = source_used("model-b10c128.txt.gz", "https://media.katagotraining.org/uploaded/networks/models/kata1/" + model_source_name)
human_source_used = source_used("b18c384nbt-humanv0.bin.gz", "https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz")
def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
files = {"worker":"kata-worker.js", "module":"kataeval-mt.js", "wasm":"kataeval-mt.wasm", "model":"model-b10c128.txt.gz", "humanModel":"b18c384nbt-humanv0.bin.gz"}
manifest = {
  "schemaVersion": 1,
  "engine": "KataGo WebGPU",
  "engineVersion": "upstream-source-pinned-by-commit",
  "upstream": upstream,
  "upstreamRef": upstream_ref,
  "upstreamCommit": commit,
  "emscriptenVersion": emscripten_version,
  "threadedSearch": True,
  "rulesApiVersion": "japanese-chinese-aga-v2",
  "ownershipApiVersion": "tree-direct-nn-v2",
  "areaOfInterestApiVersion": "one-ply-root-allow-moves-v1",
  "humanSLSearchApiVersion": "dual-evaluator-human-search-v3-restorable",
  "humanSLPolicySymmetrySamples": 2,
  "humanSLDefaultMode": "raw-policy-t1",
  "pthreadWorkerBootstrap": "module-url-v1",
  "standardModelLoader": "suffix-aware-v1",
  "pthreadPoolSize": 14,
  "searchThreadsMax": 8,
  "threadPoolBudget": {
    "nnServerThreads": 2,
    "asyncBotSearchThread": 1,
    "analysisCallbackThread": 1,
    "searchThreadsMax": 8,
    "reservedWorkers": 2,
    "minimumRequiredWorkers": 12,
    "poolSize": 14
  },
  "backend": "WebGPU with Eigen CPU fallback",
  "modelId": model_id,
  "modelFormat": "katago-text-gzip",
  "modelSourceUrl": "https://media.katagotraining.org/uploaded/networks/models/kata1/" + model_source_name,
  "modelSourceUsed": model_source_used,
  "modelMirrorUrl": "https://huggingface.co/salty-flower/weiqi-models/resolve/4e432c4280c6a447c264084f825ee512e91a21e3/payload/kata1-b10c128.txt.gz",
  "modelSourceFilename": model_source_name,
  "modelBytes": (engine / files["model"]).stat().st_size,
  "modelLicense": "CC0-1.0 (KataGo g170 network family)",
  "humanModelId": "b18c384nbt-humanv0",
  "humanModelBytes": (engine / files["humanModel"]).stat().st_size,
  "humanModelSourceUrl": "https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz",
  "humanModelSourceUsed": human_source_used,
  "humanModelMirrorUrl": "https://huggingface.co/salty-flower/weiqi-models/resolve/4e432c4280c6a447c264084f825ee512e91a21e3/payload/b18c384nbt-humanv0.bin.gz",
  "humanModelLicense": "KataGo Neural Network License (permissive; not CC0)",
  **files,
  "sha256": {key:sha(engine / name) for key,name in files.items()},
}
(engine / "engine-assets.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
# The actual source is now captured in the manifest; remove transient sidecars.
for name in (files["model"], files["humanModel"]):
    (engine / (name + ".source.json")).unlink(missing_ok=True)
(engine / "SOURCE-COMMIT.txt").write_text(
  f"Repository: {upstream}\nCommit: {commit}\nModel: {model_id}\n"
  f"Model canonical source: {manifest['modelSourceUrl']}\nModel source used: {manifest['modelSourceUsed']}\nModel mirror: {manifest['modelMirrorUrl']}\nModel format: {manifest['modelFormat']}\nModel SHA-256: {manifest['sha256']['model']}\n"
  f"Human SL model: {manifest['humanModelId']}\nHuman SL canonical source: {manifest['humanModelSourceUrl']}\nHuman SL source used: {manifest['humanModelSourceUsed']}\nHuman SL mirror: {manifest['humanModelMirrorUrl']}\nHuman SL SHA-256: {manifest['sha256']['humanModel']}\n"
  f"Emscripten version: {emscripten_version}\nUpstream ref: {upstream_ref}\n\n"
  "Generated by tools/build_browser_katago.sh. The worker, JS/WASM binaries and networks are generated/downloaded build assets.\n",
  encoding="utf-8")
(engine / "NETWORK-LICENSE-CC0.txt").write_text(
  "KataGo g170 network family — CC0 1.0 Universal\n"
  "The official KataGo network licensing page identifies the g170 run networks as CC0.\n"
  "https://katagotraining.org/network_license/\n"
  "Network: " + model_id + "\nSource: " + manifest["modelSourceUrl"] + "\n"
  "SHA-256: " + manifest["sha256"]["model"] + "\n",
  encoding="utf-8")
# Preserve the upstream model licence beside the Human SL weights; the text must
# remain with redistributed copies of the network.
# The build caller copies this into ENGINE_DIR before manifest generation.
if not (engine / "HUMAN-SL-NETWORK-LICENSE.txt").is_file():
    raise SystemExit("Human SL network license notice is missing")
print("[manifest] engine-assets.json written; generated asset checksums:")
print(json.dumps(manifest["sha256"], indent=2))
PY

# Keep site-browser/engine/README.md as maintained source documentation.
# Build-generated facts belong in engine-assets.json and SOURCE-COMMIT.txt;
# a successful engine build must not overwrite the checked-in README or make
# the source-release integrity manifest stale.

# Check manifest, asset digests, model gzip integrity, legal notices and static-host header declarations.
python3 "$ROOT/tools/verify_browser_katago.py" --site "$ROOT/site-browser"
# Serve the actual output over HTTP and verify URLs, headers, content and byte hashes.
python3 "$ROOT/tools/test_browser_site_http.py" --site "$ROOT/site-browser"

# Install the same verified engine assets in the separate play-only site. This is
# a byte-for-byte copy; it does not download a second model or compile a second WASM.
bash "$ROOT/tools/install_play_site_assets.sh"
python3 "$ROOT/tools/verify_browser_katago.py" --site "$ROOT/site-play"
python3 "$ROOT/tools/test_browser_site_http.py" --site "$ROOT/site-play"

# Run the Play tests only after asset installation. This catches any accidental
# replacement of the Play-specific adapter by the photo-site module.
echo "[tests] Checking and exercising the installed Play-site client and ownership pipeline…"
node --check "$ROOT/site-play/app.mjs"
node --check "$ROOT/site-play/lib/browser-katago.mjs"
# Run only suites shipped in this source release. A wildcard can pick up stale
# files left behind when an existing checkout is updated by extracting an archive.
PLAY_BROWSER_TESTS=(
  test_analysis_branch_path.mjs
  test_analysis_config.mjs
  test_analysis_overlay.mjs
  test_analysis_score.mjs
  test_auto_play_control.mjs
  test_board_geometry.mjs
  test_distraction_free_zoom.mjs
  test_browser_katago.mjs
  test_browser_katago_fallback.mjs
  test_browser_katago_settings.mjs
  test_game_clock.mjs
  test_history_balance.mjs
  test_human_sl_repeat_turns.mjs
  test_model_cache_sw.mjs
  test_model_download.mjs
  test_model_download_stream.mjs
  test_sha256_stream.mjs
  test_move_tree_layout.mjs
  test_network_import.mjs
  test_pass_feedback.mjs
  test_physical_board.mjs
  test_play_core.mjs
  test_play_ui_contract.mjs
  test_player_config.mjs
  test_unified_workflow.mjs
)
for test_name in "${PLAY_BROWSER_TESTS[@]}"; do
  test_file="$ROOT/site-play/tests/$test_name"
  [[ -f "$test_file" ]] || fail "required Play-site regression suite is missing: $test_name"
  echo "[tests] node site-play/tests/$test_name"
  node "$test_file"
done

# Real Chromium UI/game-flow integration test. It serves a disposable copy of
# the actual Play app and stubs only the native engine worker/photo bridge; the
# separate test_katago_root_setup.mjs above remains the real compiled-WASM test.
PLAY_E2E_MODE="${KATAGO_PLAY_WORKFLOW_E2E:-auto}"
if [[ "$PLAY_E2E_MODE" != "0" ]]; then
  if python3 - <<'PYPLAY'
import os, shutil, sys
try:
    from playwright.sync_api import sync_playwright
except Exception:
    sys.exit(1)
try:
    manager = sync_playwright().start()
    path = (os.environ.get("GBF_CHROMIUM_EXECUTABLE") or shutil.which("chromium")
            or shutil.which("chromium-browser") or manager.chromium.executable_path)
    ok = bool(path and os.path.isfile(path))
    manager.stop()
    sys.exit(0 if ok else 1)
except Exception:
    sys.exit(1)
PYPLAY
  then
    echo "[tests] Playwright + Chromium detected; running complete Play UI/photo-import workflow E2E…"
    PYTHONUNBUFFERED=1 python3 -u "$ROOT/site-play/tests/test_play_workflow_browser.py"
    PLAY_WORKFLOW_E2E_RESULT="passed"
  elif [[ "$PLAY_E2E_MODE" == "1" ]]; then
    fail "KATAGO_PLAY_WORKFLOW_E2E=1 but Python Playwright/Chromium is unavailable. Install with: python3 -m pip install -r requirements-browser-tests.txt && python3 -m playwright install chromium; optionally set GBF_CHROMIUM_EXECUTABLE=/path/to/chromium."
  else
    echo "[tests] SKIP Play UI workflow E2E: Python Playwright/Chromium is unavailable. Install requirements-browser-tests.txt and Chromium, or set KATAGO_PLAY_WORKFLOW_E2E=1 to require it."
    PLAY_WORKFLOW_E2E_RESULT="skipped (Playwright/Chromium unavailable)"
  fi
else
  echo "[tests] Play UI workflow E2E explicitly disabled (KATAGO_PLAY_WORKFLOW_E2E=0)."
  PLAY_WORKFLOW_E2E_RESULT="explicitly disabled"
fi

if [[ "${KATAGO_BROWSER_E2E:-auto}" != "0" ]]; then
  if node --input-type=module -e "await import('playwright')" >/dev/null 2>&1; then
    echo "[tests] Playwright detected; running a real Chromium/CPU-WASM browser search…"
    node "$ROOT/tools/test_browser_katago_e2e.mjs" --cpu
  elif [[ "${KATAGO_BROWSER_E2E:-auto}" == "1" ]]; then
    fail "KATAGO_BROWSER_E2E=1 but the optional Playwright package is missing. Install with: npm install --no-save playwright && npx playwright install chromium"
  else
    echo "[tests] SKIP optional real-browser E2E: Playwright is not installed. For automated Chromium+CPU-WASM search install: npm install --no-save playwright && npx playwright install chromium; then rerun with KATAGO_BROWSER_E2E=1."
  fi
else
  echo "[tests] Optional Playwright browser E2E explicitly disabled (KATAGO_BROWSER_E2E=0)."
fi

echo ""
ASSET_INSTALL_STARTED=0
echo "[build] SUCCESS: Browser KataGo assets installed in: $ENGINE_DIR and site-play/engine"
echo "[build] Source commit: $UPSTREAM_COMMIT"
echo "[build] Standard model: $MODEL_ID (download verified and copied into site-browser/engine/)"
echo "[build] Human SL model: $HUMAN_MODEL_ID (download verified, licence copied; browser fetch remains lazy)"
echo "[build] Tests passed: MT=0/MT=1 engine checks, native root/history/raw-Human-SL/two-turn smoke, all photo-site JavaScript regression modules, all Play JavaScript regression modules, model/asset manifest and HTTP deployment checks."
echo "[build] Optional higher-visit Human SL guided-search test: ${KATAGO_TEST_HUMAN_SL_GUIDED_SEARCH:-0} (opt-in diagnostic; not a standard setup gate)."
echo "[build] Photo-import/Play UI Chromium workflow E2E: $PLAY_WORKFLOW_E2E_RESULT (uses a deterministic fake worker; native WASM is tested separately)."
if [[ "${KATAGO_BROWSER_E2E:-auto}" == "0" ]]; then
  echo "[build] Browser E2E: explicitly disabled."
elif node --input-type=module -e "await import('playwright')" >/dev/null 2>&1; then
  echo "[build] Browser E2E: Playwright Chromium CPU-WASM search passed."
else
  echo "[build] Browser E2E: skipped (Playwright not installed; see site-browser/README.md)."
fi
echo "[build] Build log: $LOG_FILE"
echo "[build] Photo site: ./tools/serve_browser_site.py --port 8765 (http://127.0.0.1:8765/)"
echo "[build] Play site:   ./tools/serve_play_site.py --port 8766 (http://127.0.0.1:8766/)"
echo "[build] Engine smoke: http://127.0.0.1:8765/katago-smoke.html?cpu=1"
echo "[build] For CPU-only browser testing, open /katago-smoke.html?cpu=1"
