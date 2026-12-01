#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Patch the current saigo-online/katago-webgpu sources for Go-Board-Fellow-NN.

The upstream threaded worker accepts move history from an empty board. This
project also starts from photographed positions and SGF AB/AW root setup. Add a
small explicit root-board C API, replay moves from that board in KataGo's real
BoardHistory, and prevent AsyncBot tree reuse across different roots. Extend the
worker with network integrity verification and the root-board setter.

The final upstream link is switched from emcc to em++ because emdawnwebgpu
requires the C++ linker driver; source files continue to compile with emcc.
All source anchors are unique on purpose: upstream drift aborts the build
instead of producing a subtly incompatible browser engine. Semantic C++
anchors tolerate formatting-only whitespace changes while remaining unique.
"""
from __future__ import annotations
import pathlib
import re
import sys
from collections.abc import Callable


def replace_once(path: pathlib.Path, old: str, new: str, description: str) -> None:
    text = path.read_text(encoding="utf-8")
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"Cannot patch {description}: expected one anchor in {path}, found {count}.")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def replace_once_regex(
    path: pathlib.Path,
    pattern: re.Pattern[str],
    replacement: str | Callable[[re.Match[str]], str],
    description: str,
) -> None:
    """Replace one structurally identified upstream source fragment.

    This tolerates harmless formatting changes while still requiring exactly
    one semantic anchor. Missing or ambiguous anchors remain fatal.
    """
    source = path.read_text(encoding="utf-8")
    matches = list(pattern.finditer(source))
    if len(matches) != 1:
        raise SystemExit(
            f"Cannot patch {description}: expected one regex anchor in {path}, "
            f"found {len(matches)}."
        )
    path.write_text(pattern.sub(replacement, source, count=1), encoding="utf-8")


def patch_final_visit_count(cpp: pathlib.Path) -> None:
    """Return the completed search's exact root visit count.

    The pinned upstream source uses two leading spaces before scalarsOut[3],
    whereas earlier project fixtures used four. Match the semantic output
    statement, not its indentation or incidental spacing between assignments.
    Require one complete line so upstream drift/duplication still fails closed.
    """
    pattern = re.compile(
        r"^(?P<indent>[ \t]*)scalarsOut\[3\][ \t]*=[ \t]*snap\.visits;"
        r"(?P<tail>[ \t]+scalarsOut\[4\][ \t]*=[ \t]*pvLen;"
        r"[ \t]*scalarsOut\[5\][ \t]*=[ \t]*nc;"
        r"[ \t]*scalarsOut\[6\][ \t]*=[ \t]*nOwn;)[ \t]*(?://[^\n]*)?$",
        re.MULTILINE,
    )

    def replacement(match: re.Match[str]) -> str:
        indent = match.group("indent")
        return (
            f"{indent}scalarsOut[3] = done ? gSearchFinalVisits.load(std::memory_order_acquire) : snap.visits;\n"
            f"{indent}{match.group('tail')}"
        )

    replace_once_regex(cpp, pattern, replacement, "return exact final visit count after a search completes")


def main() -> int:
    if len(sys.argv) != 7:
        print("usage: patch_katago_webgpu.py kataeval.cpp build-eval.sh kata-worker.js test-fallback.mjs test-eval.mjs test-handicap.mjs", file=sys.stderr)
        return 2
    cpp, build, worker, fallback_test, eval_test, handicap_test = map(pathlib.Path, sys.argv[1:])
    for path in (cpp, build, worker, fallback_test, eval_test, handicap_test):
        if not path.is_file():
            raise SystemExit(f"Expected upstream source file is missing: {path}")

    replace_once(cpp, '#include <algorithm>\n', '#include <algorithm>\n#include <memory>\n#include <stdexcept>\n#include <utility>\n#include "../core/rand.h"\n',
                 "memory, random symmetry and runtime-error includes")

    replace_once(cpp,
        'NNEvaluator* gNNEval = nullptr;    // 1 server thread owns the WebGPU device (deferred init)\n',
        'NNEvaluator* gNNEval = nullptr;    // standard evaluator / search\n'
        'NNEvaluator* gHumanNNEval = nullptr; // optional CPU/Eigen Human SL evaluator\n',
        "separate optional Human SL evaluator")
    # ensureKataEngine() reads this flag while constructing AsyncBot. The
    # upstream snapshot declaration is later in the file, so declare it beside
    # the bot globals to keep the generated C++ valid (and request-scoped).
    replace_once(cpp,
        'std::vector<std::pair<Loc, Player>> gBotLine;  // the bot\'s current line — for tree reuse\n',
        'std::vector<std::pair<Loc, Player>> gBotLine;  // the bot\'s current line — for tree reuse\n'
        'static std::atomic<bool> gSnapWantOwn{false}; // declared before ensureKataEngine\n',
        "declare ownership request flag before engine initialization")

    replace_once(cpp,
        '    /*requireExactNNLen*/true, /*inputsUseNHWC*/false,  // WebGPU = NCHW\n',
        '    /*requireExactNNLen*/true, /*inputsUseNHWC*/(kgeBackendIsGpu() == 0),  // WebGPU=NCHW, Eigen CPU=NHWC\n',
        "correct input tensor layout for Eigen CPU fallback")

    replace_once(cpp,
        'static std::atomic<bool> gSnapWantOwn{true};\n',
        '// gSnapWantOwn is declared beside the bot globals before ensureKataEngine().\n'
        '// Toggle tree-averaged ownership snapshots per request; avoid their cost for ordinary play searches.\n'
        'KATAEVAL_EXPORT int kgeSetWantOwnership(int enabled) {\n'
        '  gSnapWantOwn.store(enabled != 0, std::memory_order_relaxed);\n'
        '  if(gBot != nullptr) gBot->setAlwaysIncludeOwnerMap(enabled != 0);\n'
        '  return 1;\n'
        '}\n',
        'opt-in tree-averaged ownership snapshot API')
    # The pinned upstream search entry point unconditionally sets this flag to
    # true. Remove that override so the worker's request-scoped setter is honored
    # by both search and direct evaluation; otherwise ordinary searches keep
    # computing ownership and explicit `wantOwnership: false` is ignored.
    replace_once(cpp,
        '    gSnapWantOwn.store(true);   // interactive search: keep the ownership heatmap fresh\n',
        '    // Ownership is controlled per request by kgeSetWantOwnership.\n',
        'remove unconditional ownership enable in kgeSearchBegin')
    replace_once(cpp,
        '  gBot->setAlwaysIncludeOwnerMap(true);  // so getAverageTreeOwnership (the territory heatmap) is available\n',
        '  gBot->setAlwaysIncludeOwnerMap(gSnapWantOwn.load());  // allocate per-node ownership only when requested\n',
        'make KataGo neural owner-map storage request-scoped')

    replace_once(cpp, 'std::string gErr = "";\n',
        'std::string gErr = "";\n'
        'std::vector<int> gInitialStones;\n'
        'std::vector<int> gAreaAllowedRootMoves;\n'
        'Player gAreaAllowedRootPlayer = P_BLACK;\n'
        'bool gAreaRootRestrictionEnabled = false;\n'
        'Player gInitialPlayer = P_BLACK;\n'
        'bool gHasInitialPosition = false;\n'
        'bool gNeedsPositionReset = true;\n'
        'bool gHumanSLSearchEnabled = false;\n'
        'bool gBotHasHumanEvaluator = false;\n'
        'std::string gHumanSLSearchProfile;\n'
        'int gInitialHandicapCount = 0;\n'
        'int gRulesId = 0; // 0 Japanese, 1 Chinese, 2 AGA area, 3 AGA territory\n'
        'Rules gRules = Rules::parseRules("japanese");\n',
        "initial-position and selectable-rules state")

    # The analysis snapshot is intentionally throttled and can lag behind the
    # completed search. kgePollAll previously returned snap.visits even after
    # the final move callback had fired, which made the build smoke test (and
    # any UI reading a final result immediately) report stale visit counts.
    # Capture exact root visits from the Search* supplied to AsyncBot's onMove
    # callback, after runWholeSearch has joined its search threads, then expose
    # that final value only once gSearchDone is true.
    replace_once(cpp,
        'static std::atomic<Loc> gSearchBestLoc{Board::NULL_LOC};\n',
        'static std::atomic<Loc> gSearchBestLoc{Board::NULL_LOC};\n'
        'static std::atomic<int> gSearchFinalVisits{0}; // exact root visits captured after search completion\n',
        "final search-visit result storage")
    replace_once(cpp,
        '    gSearchBestLoc.store(Board::NULL_LOC);\n',
        '    gSearchBestLoc.store(Board::NULL_LOC);\n'
        '    gSearchFinalVisits.store(0, std::memory_order_release);\n',
        "reset final search visits at search start")
    replace_once(cpp,
        '      [](Loc loc, int, Search*) { gSearchBestLoc.store(loc); gSearchDone.store(true); },\n',
        '      [](Loc loc, int, Search* search) {\n'
        '        gSearchBestLoc.store(loc);\n'
        '        ReportedSearchValues finalValues;\n'
        '        int finalVisits = 0;\n'
        '        if(search != nullptr && search->getRootValues(finalValues)) finalVisits = (int)finalValues.visits;\n'
        '        gSearchFinalVisits.store(finalVisits, std::memory_order_release);\n'
        '        gSearchDone.store(true, std::memory_order_release);\n'
        '      },\n',
        "capture exact final visits in the completed-search callback")
    patch_final_visit_count(cpp)

    replace_once(cpp,
        'KATAEVAL_EXPORT const char* kgeError(void) { return gErr.c_str(); }\n',
        'KATAEVAL_EXPORT const char* kgeError(void) { return gErr.c_str(); }\n'
        '// Go-Board-Fellow-NN: four engine-native rulesets, including the AGA territory variant.\n'
        'KATAEVAL_EXPORT int kgeSetRules(int rulesId) {\n'
        '  if(rulesId < 0 || rulesId > 3) { gErr = "unsupported rules id (Japanese=0, Chinese=1, AGA area=2, AGA territory=3)"; return 0; }\n'
        '  if(rulesId != gRulesId) {\n'
        '    if(rulesId == 0) gRules = Rules::parseRules("japanese");\n'
        '    else if(rulesId == 1) gRules = Rules::parseRules("chinese");\n'
        '    else if(rulesId == 2) gRules = Rules::parseRules("aga");\n'
        '    else gRules = Rules::parseRules(R"AGA({\"ko\":\"SITUATIONAL\",\"scoring\":\"TERRITORY\",\"tax\":\"NONE\",\"suicide\":false,\"hasButton\":false,\"whiteHandicapBonus\":\"0\",\"friendlyPassOk\":true})AGA");\n'
        '    gRulesId = rulesId; gNeedsPositionReset = true;\n'
        '  }\n'
        '  return 1;\n'
        '}\n'
        '// Go-Board-Fellow-NN: 0 empty, 1 black, 2 white. The next player belongs to the root.\n'
        'KATAEVAL_EXPORT int kgeSetInitialPosition(const int* stones, int boardSize, int nextPla, int handicapCount) {\n'
        '  try {\n'
        '    if(stones == nullptr || boardSize != gXLen || (nextPla != P_BLACK && nextPla != P_WHITE) || handicapCount < 0 || handicapCount > 9) {\n'
        '      gErr = "invalid initial-position arguments"; return 0;\n'
        '    }\n'
        '    std::vector<int> incoming(stones, stones + boardSize * boardSize);\n'
        '    for(int c : incoming) if(c < 0 || c > 2) { gErr = "invalid initial-position stone value"; return 0; }\n'
        '    const bool changed = !gHasInitialPosition || incoming != gInitialStones || (Player)nextPla != gInitialPlayer || handicapCount != gInitialHandicapCount;\n'
        '    if(changed) { gInitialStones = std::move(incoming); gInitialPlayer = (Player)nextPla; gInitialHandicapCount = handicapCount; gNeedsPositionReset = true; }\n'
        '    gHasInitialPosition = true;\n'
        '    return 1;\n'
        '  } catch(const std::exception& e) { gErr = e.what(); return 0; }\n'
        '}\n'
        'KATAEVAL_EXPORT int kgeSetAreaAllowedMoves(const int* moveLocs, int count, int player) {\n'
        '  if(count == 0) { gAreaAllowedRootMoves.clear(); gAreaRootRestrictionEnabled = false; return 1; }\n'
        '  if(moveLocs == nullptr || count < 1 || count > gXLen * gYLen || (player != P_BLACK && player != P_WHITE)) { gErr = "invalid area-of-interest move restriction"; return 0; }\n'
        '  try {\n'
        '    std::vector<int> incoming; incoming.reserve((size_t)count);\n'
        '    for(int i = 0; i < count; i++) { int loc = moveLocs[i]; if(loc < 0 || loc >= gXLen * gYLen) { gErr = "area-of-interest move is outside the board"; return 0; } incoming.push_back(loc); }\n'
        '    std::sort(incoming.begin(), incoming.end()); incoming.erase(std::unique(incoming.begin(), incoming.end()), incoming.end());\n'
        '    if(incoming.empty()) { gErr = "area-of-interest restriction contains no board points"; return 0; }\n'
        '    gAreaAllowedRootMoves = std::move(incoming); gAreaAllowedRootPlayer = (Player)player; gAreaRootRestrictionEnabled = true; return 1;\n'
        '  } catch(const std::exception& e) { gErr = e.what(); return 0; }\n'
        '}\n',
        "root-position, rules-selection and area-of-interest C APIs")

    replace_once(cpp,
        '  Rules rules = Rules::getTrompTaylorish();\n'
        '  rules.komi = (float)komi;\n'
        '  board = Board(gXLen, gYLen);\n',
        '  Rules rules = gRules;\n'
        '  rules.komi = (float)komi;\n'
        '  board = Board(gXLen, gYLen);\n',
        "apply selected rules to every search history")

    replace_once(cpp,
        '  board = Board(gXLen, gYLen);\n'
        '  auto toLoc = [](int mv) {\n'
        '    return (mv < 0) ? Board::PASS_LOC : Location::getLoc(mv % gXLen, mv / gXLen, gXLen);\n'
        '  };\n',
        '  board = Board(gXLen, gYLen);\n'
        '  auto toLoc = [](int mv) {\n'
        '    return (mv < 0) ? Board::PASS_LOC : Location::getLoc(mv % gXLen, mv / gXLen, gXLen);\n'
        '  };\n'
        '  if(gHasInitialPosition) {\n'
        '    for(int y = 0; y < gYLen; y++) for(int x = 0; x < gXLen; x++) {\n'
        '      int c = gInitialStones[(size_t)y * gXLen + x];\n'
        '      if(c == 1) board.setStone(Location::getLoc(x, y, gXLen), C_BLACK);\n'
        '      else if(c == 2) board.setStone(Location::getLoc(x, y, gXLen), C_WHITE);\n'
        '    }\n'
        '    hist = BoardHistory(board, gInitialPlayer, rules, 0);\n'
        '    if(gInitialHandicapCount >= 2) hist.setAssumeMultipleStartingBlackMovesAreHandicap(true);\n'
        '    Player expectedPla = gInitialPlayer;\n'
        '    for(int i = 0; i < numMoves; i++) {\n'
        '      Loc loc = toLoc(moveLocs[i]);\n'
        '      Player pla = (Player)moveCols[i];\n'
        '      if(pla != expectedPla) throw std::runtime_error("branch move colour does not follow the root player-to-move");\n'
        '      if(!hist.isLegal(board, loc, pla)) throw std::runtime_error("selected SGF branch contains a move illegal from its root setup");\n'
        '      hist.makeBoardMoveAssumeLegal(board, loc, pla, NULL);\n'
        '      expectedPla = (pla == P_BLACK) ? P_WHITE : P_BLACK;\n'
        '    }\n'
        '    return;\n'
        '  }\n',
        "setup-aware BoardHistory replay")

    replace_once(cpp,
        '  if(gBot->getSearch()->getRootNode() != NULL && common == gBotLine.size()) {\n',
        '  if(!gNeedsPositionReset && gBot->getSearch()->getRootNode() != NULL && common == gBotLine.size()) {\n',
        "AsyncBot root-reuse guard")
    replace_once(cpp,
        '    gBot->setPosition(rootPla, board, hist);\n'
        '  }\n'
        '  gBotLine = newLine;\n',
        '    gBot->setPosition(rootPla, board, hist);\n'
        '    gNeedsPositionReset = false;\n'
        '  }\n'
        '  gBotLine = newLine;\n',
        "AsyncBot reset state")

    replace_once(build,
        '_kgeSetStrength,_kgeSetPolicyOptimism',
        '_kgeSetStrength,_kgeSetRules,_kgeSetInitialPosition,_kgeSetWantOwnership,_kgeSetAreaAllowedMoves,_kgeSetPolicyOptimism,_kgeLoadHumanModel,_kgeSetHumanSLSearch,_kgeGetHumanPolicy',
        "Emscripten export list including Japanese, Chinese and both AGA rules selectors")
    # emdawnwebgpu registers C++ linker requirements. Emscripten accepts `emcc`
    # for compiling individual .cpp translation units, but its final link must use
    # `em++` (or DEFAULT_TO_CXX); otherwise recent SDKs fail with:
    # "emdawnwebgpu requires C++. Link using em++ ... instead of emcc."
    replace_once(build,
        'emcc "${OBJS[@]}" --use-port=emdawnwebgpu -sUSE_ZLIB=1',
        'em++ "${OBJS[@]}" --use-port=emdawnwebgpu -sUSE_ZLIB=1',
        "C++ linker driver required by emdawnwebgpu")
    replace_once(build,
        'LINKEXTRA=( -pthread -sPTHREAD_POOL_SIZE=33 -sINITIAL_MEMORY=512MB )  # 1 NN server + up to 32 search threads',
        'LINKEXTRA=( -pthread -sPTHREAD_POOL_SIZE=14 -sPTHREAD_POOL_SIZE_STRICT=2 -sINITIAL_MEMORY=512MB -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=2048MB )  # 2 NN servers + 1 AsyncBot + 1 analysis callback + 8 search threads + 2 reserve workers',
        "dual-evaluator Human SL pthread budget: 14 workers for up to 8 search threads")

    # The upstream helper is used for optional developer/demo nets after the core
    # WASM has linked. With set -e, its original `[ -f "$1" ] && ...` body returns
    # status 1 when a non-shipped optional model is absent, incorrectly aborting an
    # otherwise successful project build. Missing optional bundles are not errors.
    replace_once(build,
        'bundle() { [ -f "$1" ] && { cp "$1" "$ROOT/web/demo/$2"; echo "==> bundled $(basename "$1") -> web/demo/$2"; }; }',
        'bundle() {\n'
        '  local source="${1:-}" target="${2:?bundle target is required}"\n'
        '  if [[ -n "$source" && -f "$source" ]]; then\n'
        '    cp "$source" "$ROOT/web/demo/$target"\n'
        '    echo "==> bundled $(basename "$source") -> web/demo/$target"\n'
        '  else\n'
        '    echo "==> skipped optional bundle ${source:-<not configured>} -> web/demo/$target"\n'
        '  fi\n'
        '  return 0\n'
        '}',
        "optional demo-model bundles must not fail the core engine build")

    # The official pinned g170e B10 file is text-float data (.txt.gz). The upstream
    # bundle command originally relabels it .bin.gz, which makes KataGo select its
    # binary-float decoder and fail at conv1. Keep the correct suffix end-to-end.
    replace_once(build,
        'bundle "$ROOT/cpp/tests/models/g170e-b10c128-s1141046784-d204142634.bin.gz" model-b10c128.bin.gz',
        'bundle "$ROOT/cpp/tests/models/g170e-b10c128-s1141046784-d204142634.txt.gz" model-b10c128.txt.gz',
        "preserve the standard network's text-float file suffix")

    replace_once(worker,
        'const MAXMV = 2048, PVCAP = 32, MAXCAND = 8;   // MAXMV matches the page (analyze.html) so long games aren\'t truncated\n',
        'const MAXMV = 8192, PVCAP = 32, MAXCAND = 8;   // allow long SGF branches; reject overflow rather than truncate\n'
        '// Forward nested pthread Worker failures to the page; Firefox otherwise may leave\n'
        '// Emscripten pool initialization pending with no useful page-console exception.\n'
        'let gbfPthreadSpawnCount = 0;\n'
        'const GBFNativeWorker = self.Worker;\n'
        'self.Worker = class GBFObservedPthreadWorker extends GBFNativeWorker {\n'
        '  constructor(url, options) {\n'
        '    const id = ++gbfPthreadSpawnCount;\n'
        '    diag(`pthread worker ${id}: creating ${String(url)} (${options?.name || \'unnamed\'})`);\n'
        '    try { super(url, options); } catch (error) { diag(`pthread worker ${id}: constructor failed: ${error && error.message || error}`); throw error; }\n'
        '    this.addEventListener(\'message\', event => {\n'
        '      const cmd = event.data && event.data.cmd;\n'
        '      if (cmd === 3) diag(`pthread worker ${id}: module initialized`);\n'
        '      else if (cmd === 8) diag(`pthread worker ${id}: bootstrap error: ${event.data.error || \'unknown error\'}`);\n'
        '    });\n'
        '    this.addEventListener(\'error\', event => diag(`pthread worker ${id}: error: ${event.message || event.type || \'worker failed\'}${event.filename ? ` (${event.filename}:${event.lineno || 0})` : \'\'}`));\n'
        '    this.addEventListener(\'messageerror\', () => diag(`pthread worker ${id}: message deserialization failed`));\n'
        '  }\n'
        '};\n',
        "larger move-list capacity and nested pthread diagnostics")
    replace_once(worker,
        'let M = null, N = 19, ready = false;\n',
        'let M = null, N = 19, ready = false, rootPtr = 0, humanPolicyPtr = 0, areaMovesPtr = 0, humanReady = false;\n',
        "persistent setup-board buffer")
    replace_once(worker,
        'async function init(netFile, boardSize, wasmBinary, jsText, forceCpu, fp16, optimism) {',
        'async function init(netFile, boardSize, wasmBinary, forceCpu, fp16, optimism, netSha256, netFormat) {',
        "worker init signature carries verified hash and standard-model format")

    # In this pinned Emscripten output, PThread.allocateUnusedWorker() uses the
    # private _scriptName variable. Because kataeval-mt.js is importScripts()'d
    # into kata-worker.js, _scriptName resolves to kata-worker.js, which recursively
    # launches the wrapper instead of an Emscripten pthread worker. Pass the real
    # sibling module URL through a project-specific Module option; a later build
    # step patches the generated Emscripten module to consume this option.
    replace_once(worker,
        "  // The module is loaded via importScripts INTO this worker, so emscripten's\n"
        "  // _scriptName would point at kata-worker.js — it would then spawn pthread workers\n"
        "  // as new Worker('kata-worker.js') (re-running THIS file) instead of the pthread\n"
        "  // bootstrap. mainScriptUrlOrBlob tells it the real module URL so pthread + wasm\n"
        "  // loading resolve correctly.\n"
        "  // Spawn pthread workers from a blob: URL (built from the page-fetched JS text), not\n"
        "  // the https URL — a nested new Worker(https-url) fails over a self-signed/overridden\n"
        "  // cert. The blob is same-origin and in-memory, so no cert is involved.\n"
        "  const moduleBlob = new Blob([jsText], { type: 'text/javascript' });\n"
        "  diag('createKata: spawning thread pool…');\n"
        "  M = await createKata({\n"
        "    // The page fetched the wasm for us (a worker's fetch() also fails over the cert);\n"
        "    // use those bytes directly so the worker never fetches the wasm.\n"
        "    wasmBinary,\n"
        "    mainScriptUrlOrBlob: moduleBlob,\n",
        "  // Emscripten's generated pthread bootstrap uses _scriptName. Since this module\n"
        "  // is imported into kata-worker.js, _scriptName is the wrapper URL, not this file.\n"
        "  // Pass the actual sibling module URL to the project-patched PThread allocator so\n"
        "  // nested workers load kataeval-mt.js directly and enter Emscripten's pthread path.\n"
        "  const pthreadMainScriptUrl = new URL('kataeval-mt.js', self.location.href).href;\n"
        "  diag(`createKata: spawning thread pool from ${pthreadMainScriptUrl}…`);\n"
        "  M = await createKata({\n"
        "    // The page fetched the wasm for us (a worker's fetch() also fails over the cert);\n"
        "    // use those bytes directly so the worker never fetches the wasm.\n"
        "    wasmBinary,\n"
        "    pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl,\n",
        "launch real Emscripten pthread script rather than recursively launching wrapper")
    replace_once(worker,
        'async function cachedNet(url) {\n'
        '  let cache = null;\n'
        '  try { cache = await caches.open(\'saigo-nets-v1\'); } catch (_) { cache = null; }\n'
        '  if (cache) { const hit = await cache.match(url); if (hit) return await hit.arrayBuffer(); }\n'
        '  const res = await fetch(url);\n'
        '  if (!res.ok) throw new Error(\'fetch \' + url + \' -> \' + res.status);\n'
        '  if (cache) { try { await cache.put(url, res.clone()); } catch (_) {} }\n'
        '  return await res.arrayBuffer();\n'
        '}',
        'async function cachedNet(url, expectedSha256, progressState) {\n'
        '  const check = async (bytes) => {\n'
        '    if (!expectedSha256 || !self.crypto || !crypto.subtle) throw new Error(\'Web Crypto or the model SHA-256 is unavailable; load this site over HTTPS.\');\n'
        '    const digest = await crypto.subtle.digest(\'SHA-256\', bytes);\n'
        '    const actual = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, \'0\')).join(\'\');\n'
        '    if (actual.toLowerCase() !== String(expectedSha256).toLowerCase()) throw new Error(\'KataGo network SHA-256 mismatch.\');\n'
        '  };\n'
        '  let cache = null;\n'
        '  try { cache = await caches.open(\'gbf-katago-nets-v1\'); } catch (_) { cache = null; }\n'
        '  if (cache) {\n'
        '    const hit = await cache.match(url);\n'
        '    if (hit) {\n'
        '      const bytes = await hit.arrayBuffer();\n'
        '      try { await check(bytes); if (progressState) postMessage({ progress: true, state: \'human-model-cached\', loaded: bytes.byteLength, total: bytes.byteLength, message: \'Using the cached Human SL network.\' }); return bytes; }\n'
        '      catch (_) { await cache.delete(url); }\n'
        '    }\n'
        '  }\n'
        '  const res = await fetch(url);\n'
        '  if (!res.ok) throw new Error(\'fetch \' + url + \' -> \' + res.status);\n'
        '  let bytes;\n'
        '  if (progressState && res.body && res.body.getReader) {\n'
        '    const reader = res.body.getReader(), chunks = [];\n'
        '    const total = Number(res.headers.get(\'content-length\')) || 0; let loaded = 0, lastReport = 0;\n'
        '    for (;;) {\n'
        '      const part = await reader.read(); if (part.done) break;\n'
        '      chunks.push(part.value); loaded += part.value.byteLength;\n'
        '      if (loaded - lastReport >= 2 * 1024 * 1024 || (total && loaded >= total)) {\n'
        '        postMessage({ progress: true, state: progressState, loaded, total, message: \'Downloading Human SL network\' }); lastReport = loaded;\n'
        '      }\n'
        '    }\n'
        '    const joined = new Uint8Array(loaded); let offset = 0;\n'
        '    for (const chunk of chunks) { joined.set(chunk, offset); offset += chunk.byteLength; }\n'
        '    bytes = joined.buffer;\n'
        '  } else bytes = await res.arrayBuffer();\n'
        '  await check(bytes);\n'
        '  if (cache) { try { await cache.put(url, new Response(bytes.slice(0), { headers: { \'Content-Type\': \'application/octet-stream\' } })); } catch (_) {} }\n'
        '  return bytes;\n'
        '}',
        "model cache with SHA verification and download progress")
    replace_once(worker,
        '  M.FS.writeFile(\'/model.bin.gz\', new Uint8Array(await cachedNet(netFile)));',
        '  const modelPath = standardModelPath(netFile, netFormat);\n'
        '  M.FS.writeFile(modelPath, new Uint8Array(await cachedNet(netFile, netSha256)));',
        "select the standard network parser from the validated binary/text format")
    replace_once(worker,
        "['/model.bin.gz', N]",
        "[modelPath, N]",
        "pass the correctly suffixed standard network path to kgeLoad")
    replace_once(worker,
        'async function init(netFile, boardSize, wasmBinary, forceCpu, fp16, optimism, netSha256, netFormat) {',
        'function standardModelPath(netFile, netFormat) {\n'
        '  const pathname = new URL(netFile, self.location.href).pathname.toLowerCase();\n'
        '  const binary = netFormat === \'katago-binary-gzip\';\n'
        '  const text = netFormat === \'katago-text-gzip\';\n'
        '  if (binary && pathname.endsWith(\'.bin.gz\')) return \'/model.bin.gz\';\n'
        '  if (text && pathname.endsWith(\'.txt.gz\')) return \'/model.txt.gz\';\n'
        '  throw new Error(\'KataGo model format and filename do not match: \' + netFormat + \' / \' + pathname);\n'
        '}\n'
        'async function init(netFile, boardSize, wasmBinary, forceCpu, fp16, optimism, netSha256, netFormat) {',
        "dispatch standard model loading by explicit format and original suffix")
    replace_once(worker,
        '  if (!ok) throw new Error(\'kgeLoad: \' + M.ccall(\'kgeError\', \'string\', [], []));',
        '  if (!ok) throw new Error(\'kgeLoad: \' + M.ccall(\'kgeError\', \'string\', [], []));\n'
        '  if (forceCpu && M.ccall(\'kgeBackendIsGpu\', \'number\', [], []) !== 0) throw new Error(\'forceCpu was requested but KataGo selected WebGPU\');',
        "verify explicitly requested Eigen CPU backend")
    replace_once(worker,
        '  mlPtr = M._malloc(MAXMV * 4); mcPtr = M._malloc(MAXMV * 4);\n',
        '  mlPtr = M._malloc(MAXMV * 4); mcPtr = M._malloc(MAXMV * 4);\n'
        '  rootPtr = M._malloc(N * N * 4);\n'
        '  humanPolicyPtr = M._malloc((N * N + 1) * 4);\n'
        '  areaMovesPtr = M._malloc(N * N * 4);\n',
        "root-board heap allocation")
    replace_once(worker,
        '    if (type === \'init\') postMessage({ id, ok: true, ...(await init(e.data.netFile, e.data.boardSize, e.data.wasmBinary, e.data.jsText, e.data.forceCpu, e.data.fp16, e.data.optimism)) });',
        '    if (type === \'init\') postMessage({ id, ok: true, ...(await init(e.data.netFile, e.data.boardSize, e.data.wasmBinary, e.data.forceCpu, e.data.fp16, e.data.optimism, e.data.netSha256, e.data.netFormat)) });',
        "worker init dispatch, model hash and explicit format")
    replace_once(worker,
        'function writeMoves(moves) {\n'
        '  const n = Math.min(moves.length, MAXMV);\n'
        '  const mi = mlPtr >> 2, ci = mcPtr >> 2;\n'
        '  for (let i = 0; i < n; i++) { M.HEAP32[mi + i] = moves[i].loc; M.HEAP32[ci + i] = moves[i].col; }\n'
        '  return n;\n'
        '}',
        'function writeMoves(moves) {\n'
        '  if (moves.length > MAXMV) throw new Error(\'selected SGF line exceeds the engine replay limit of \' + MAXMV + \' moves; shorten the selected SGF line before requesting engine analysis.\');\n'
        '  const n = moves.length;\n'
        '  const mi = mlPtr >> 2, ci = mcPtr >> 2;\n'
        '  for (let i = 0; i < n; i++) { M.HEAP32[mi + i] = moves[i].loc; M.HEAP32[ci + i] = moves[i].col; }\n'
        '  return n;\n'
        '}\n'
        '// Set the actual root board before replaying SGF moves.\n'
        'function setInitialPosition(req) {\n'
        '  if (!Array.isArray(req.stones) || req.stones.length !== N * N) throw new Error(\'invalid root-board setup\');\n'
        '  if (req.initialToPlay !== 1 && req.initialToPlay !== 2) throw new Error(\'invalid root player-to-move\');\n'
        '  for (const stone of req.stones) if (stone !== 0 && stone !== 1 && stone !== 2) throw new Error(\'invalid root-board stone value\');\n'
        '  const rulesId = ({ japanese: 0, chinese: 1, \'aga-area\': 2, \'aga-territory\': 3 })[req.rules || \'japanese\'] ?? -1;\n'
        '  if (rulesId < 0) throw new Error(\'unsupported KataGo ruleset: \' + req.rules);\n'
        '  const rulesOk = M.ccall(\'kgeSetRules\', \'number\', [\'number\'], [rulesId]);\n'
        '  if (!rulesOk) throw new Error(\'kgeSetRules: \' + M.ccall(\'kgeError\', \'string\', [], []));\n'
        '  const ownershipOk = M.ccall(\'kgeSetWantOwnership\', \'number\', [\'number\'], [req.wantOwnership ? 1 : 0]);\n'
        '  if (!ownershipOk) throw new Error(\'kgeSetWantOwnership: \' + M.ccall(\'kgeError\', \'string\', [], []));\n'
        '  const handicap = Number(req.handicap || 0);\n'
        '  if (!Number.isInteger(handicap) || handicap < 0 || handicap > 9) throw new Error(\'invalid handicap count\');\n'
        '  M.HEAP32.set(req.stones, rootPtr >> 2);\n'
        '  const ok = M.ccall(\'kgeSetInitialPosition\', \'number\', [\'number\', \'number\', \'number\', \'number\'], [rootPtr, N, req.initialToPlay, handicap]);\n'
        '  if (!ok) throw new Error(\'kgeSetInitialPosition: \' + M.ccall(\'kgeError\', \'string\', [], []));\n'
        '  const areaMoves = req.allowedRootMoves || [];\n'
        '  if (!Array.isArray(areaMoves) || areaMoves.length > N * N || areaMoves.some(v => !Number.isInteger(v) || v < 0 || v >= N * N)) throw new Error(\'invalid area-of-interest root moves\');\n'
        '  if (areaMoves.length) M.HEAP32.set(areaMoves, areaMovesPtr >> 2);\n'
        '  const areaOk = M.ccall(\'kgeSetAreaAllowedMoves\', \'number\', [\'number\',\'number\',\'number\'], [areaMoves.length ? areaMovesPtr : 0, areaMoves.length, req.toPlay || req.initialToPlay]);\n'
        '  if (!areaOk) throw new Error(\'kgeSetAreaAllowedMoves: \' + M.ccall(\'kgeError\', \'string\', [], []));\n'
        '}',
        "worker root-board setter")
    replace_once(worker,
        'async function search(req, token) {\n'
        '  if (!ready) throw new Error(\'engine not initialized\');\n'
        '  const moves = req.moves || [];',
        'async function search(req, token) {\n'
        '  if (!ready) throw new Error(\'engine not initialized\');\n'
        '  setInitialPosition(req);\n'
        '  const humanSearchOk = M.ccall(\'kgeSetHumanSLSearch\', \'number\', [\'string\', \'number\'], [String(req.humanSLProfile || \'\'), req.humanSLStrong ? 1 : 0]);\n'
        '  if (!humanSearchOk) throw new Error(\'kgeSetHumanSLSearch: \' + M.ccall(\'kgeError\', \'string\', [], []));\n'
        '  const moves = req.moves || [];', 
        "search root-board injection")
    replace_once(worker,
        'async function evalPos(req) {\n'
        '  if (!ready) throw new Error(\'engine not initialized\');\n'
        '  const n = writeMoves(req.moves || []);',
        'async function evalPos(req) {\n'
        '  if (!ready) throw new Error(\'engine not initialized\');\n'
        '  setInitialPosition(req);\n'
        '  const n = writeMoves(req.moves || []);',
        "analysis root-board injection")
    replace_once(worker,
        '    else if (type === \'strength\') {      // limit playing strength for the next search\n',
        '    else if (type === \'stop\') {\n'
        '      const ok = M.ccall(\'kgeStopSearch\', \'number\', [], []);\n'
        '      postMessage({ id, ok: !!ok });\n'
        '    }\n'
        '    else if (type === \'strength\') {      // limit playing strength for the next search\n',
        "worker stop message")
    replace_once(worker,
        "  if (t === 'eval' || t === 'search') pollToken++;\n",
        "  if (t === 'eval' || t === 'search' || t === 'stop') pollToken++;\n",
        "stop supersedes any active search/ponder")

    # Do not return success with an untouched heap buffer if the model unexpectedly
    # lacks its ownership head. The JS caller reuses this buffer, so an absent C++
    # map must be an explicit failure rather than stale-but-finite ownership values.
    replace_once(cpp,
        '    if(ownerOut && out->whiteOwnerMap != NULL)\n'
        '      for(int i = 0; i < hw; i++) ownerOut[i] = out->whiteOwnerMap[i];\n',
        '    if(ownerOut) {\n'
        '      if(out->whiteOwnerMap == NULL) { gErr = "direct neural evaluator returned no ownership head"; return 0; }\n'
        '      for(int i = 0; i < hw; i++) ownerOut[i] = out->whiteOwnerMap[i];\n'
        '    }\n',
        "fail closed when the direct neural ownership head is absent")

    worker_source = worker.read_text(encoding="utf-8")
    if "ownership:" not in worker_source or "M.HEAPF32.slice" not in worker_source:
        raise SystemExit("Pinned KataGo worker no longer exposes its native per-intersection ownership array; refusing to build a UI-only territory estimate.")
    # Territory has two genuine KataGo sources: the tree-averaged map in search
    # snapshots, and the direct neural ownership head used when that snapshot has
    # not yet been populated. Assert the entire worker->C++->NN buffer path here;
    # a UI fallback cannot compensate for a missing/changed compiled ABI.
    direct_worker_contract = (
        "req.owner ? oPtr : 0" in worker_source
        and "owner: req.owner ? M.HEAPF32.slice" in worker_source
        and "async function evalPos(req)" in worker_source
    )
    if not direct_worker_contract:
        raise SystemExit("Pinned KataGo worker no longer requests and returns the direct NN ownership buffer; refusing to build an incomplete territory engine.")
    cpp_source = cpp.read_text(encoding="utf-8")
    direct_cpp_contract = (
        "KATAEVAL_EXPORT int kgeEvalSeqKata" in cpp_source
        and "/*includeOwnerMap*/ownerOut != nullptr" in cpp_source
        and "if(ownerOut)" in cpp_source
        and "out->whiteOwnerMap == NULL" in cpp_source
        and "ownerOut[i] = out->whiteOwnerMap[i]" in cpp_source
    )
    if not direct_cpp_contract:
        raise SystemExit("Pinned KataGo C++ source no longer provides the direct white-perspective NN ownership output ABI.")
    if "getAverageTreeOwnership" not in cpp_source or "gSnapWantOwn" not in cpp_source:
        raise SystemExit("Pinned KataGo C++ source lacks the tree-averaged ownership snapshot implementation.")
    if "kgeSetAreaAllowedMoves" not in worker_source or "allowedRootMoves" not in worker_source or "areaMovesPtr" not in worker_source:
        raise SystemExit("Pinned KataGo worker does not forward the area-of-interest allowed root moves to the native search ABI.")
    flag_declaration = cpp_source.find("static std::atomic<bool> gSnapWantOwn{false};")
    engine_initializer = cpp_source.find("ensureKataEngine()")
    if flag_declaration < 0 or engine_initializer < 0 or flag_declaration > engine_initializer:
        raise SystemExit("Ownership request flag must be declared before ensureKataEngine(); refusing to emit uncompilable C++.")
    if "gSnapWantOwn.store(true)" in cpp_source or "kgeSetWantOwnership(int enabled)" not in cpp_source:
        raise SystemExit("Pinned KataGo C++ source does not honor request-scoped ownership selection; refusing to build a misleading territory toggle.")
    if "gBot->setAlwaysIncludeOwnerMap(true)" in cpp_source or "setAlwaysIncludeOwnerMap(gSnapWantOwn.load())" not in cpp_source:
        raise SystemExit("Pinned KataGo build does not gate neural owner-map storage on the request; refusing an always-on performance regression.")

    replace_once(cpp,
        '// Shared prologue for BOTH search entry points: engine init, tree reuse (advance via\n',
        '// Go-Board-Fellow-NN: load the optional SGF-metadata Human SL net in a CPU-only worker.\n'
        'KATAEVAL_EXPORT int kgeLoadHumanModel(const char* modelFile, int boardSize) {\n'
        '  try {\n'
        '    if(modelFile == nullptr || modelFile[0] == \'\\0\' || boardSize < 2 || boardSize > NNPos::MAX_BOARD_LEN) { gErr = "invalid Human SL model path or board size"; return 0; }\n'
        '    if(kgeBackendIsGpu() != 0) { gErr = "Human SL requires the Eigen CPU backend; WebGPU does not implement SGF-metadata inputs"; return 0; }\n'
        '    if(gHumanNNEval != nullptr) return 1;\n'
        '    if(gModelPath.empty() || gXLen != boardSize || gYLen != boardSize) { gErr = "Human SL board size does not match the loaded standard evaluator"; return 0; }\n'
        '    if(!ensureKataEngine()) { gErr = "standard KataGo evaluator initialization failed"; return 0; }\n'
        '    ConfigParser cfg;\n'
        '    std::unique_ptr<NNEvaluator> eval(new NNEvaluator(\n'
        '      "kge-human-sl", std::string(modelFile), "", &kgeLogger(),\n'
        '      1, gXLen, gYLen, true, true, 8, 6, false, "", enabled_t::False, 1, std::vector<int>{-1},\n'
        '      "gbf-human-sl", false, 0, true, cfg));\n'
        '    if(!eval->requiresSGFMetadata()) { gErr = "selected Human SL file is not an SGF-metadata KataGo network"; return 0; }\n'
        '    eval->spawnServerThreads(); gHumanNNEval = eval.release();\n'
        '    // Do not replace the ordinary KataGo AsyncBot for imitation mode.\n'
        '    // The separate dual-evaluator bot is created only if the user opts into >1 Human SL visit.\n'
        '    return 1;\n'
        '  } catch(const std::bad_alloc&) { gErr = "not enough WebAssembly memory to load the 18-block Human SL model; close other tabs/apps or use Standard KataGo"; return 0; }\n'
        '    catch(const std::exception& e) { gErr = e.what(); return 0; }\n'
        '}\n'
        '// Restore the normal one-evaluator bot when leaving optional stronger Human SL search.\n'
        '// Reuse gNNEval: calling ensureKataEngine() here would allocate a duplicate evaluator.\n'
        'static bool ensureStandardAsyncBot() {\n'
        '  if(gBot != nullptr && !gBotHasHumanEvaluator) return true;\n'
        '  if(gNNEval == nullptr) { gErr = "standard KataGo evaluator is unavailable"; return false; }\n'
        '  try {\n'
        '    if(gBot != nullptr) { stopPonder(); delete gBot; gBot = nullptr; }\n'
        '    gBot = new AsyncBot(SearchParams::basicDecentParams(), gNNEval, (NNEvaluator*)NULL, &kgeLogger(), "kge-search");\n'
        '    gBot->setAlwaysIncludeOwnerMap(gSnapWantOwn.load());\n'
        '    gBotHasHumanEvaluator = false; gBotLine.clear(); gNeedsPositionReset = true;\n'
        '    return true;\n'
        '  } catch(const std::exception& e) { if(gBot != nullptr) { delete gBot; gBot = nullptr; } gBotHasHumanEvaluator = false; gErr = e.what(); return false; }\n'
        '}\n'
        'static bool ensureHumanSLAsyncBot() {\n'
        '  if(gBot != nullptr && gBotHasHumanEvaluator) return true;\n'
        '  if(gNNEval == nullptr || gHumanNNEval == nullptr) { gErr = "Human SL guided search requires both the standard and Human SL evaluators"; return false; }\n'
        '  try {\n'
        '    if(gBot != nullptr) { stopPonder(); delete gBot; gBot = nullptr; }\n'
        '    gBot = new AsyncBot(SearchParams::basicDecentParams(), gNNEval, gHumanNNEval, &kgeLogger(), "gbf-human-sl-search");\n'
        '    gBot->setAlwaysIncludeOwnerMap(gSnapWantOwn.load());\n'
        '    gBotHasHumanEvaluator = true; gBotLine.clear(); gNeedsPositionReset = true;\n'
        '    return true;\n'
        '  } catch(const std::exception& e) {\n'
        '    const std::string humanSearchError = e.what();\n'
        '    if(gBot != nullptr) { delete gBot; gBot = nullptr; }\n'
        '    gBotHasHumanEvaluator = false;\n'
        '    ensureStandardAsyncBot(); gErr = humanSearchError; return false;\n'
        '  }\n'
        '}\n'
        'KATAEVAL_EXPORT int kgeSetHumanSLSearch(const char* profileName, int enabled) {\n'
        '  if(!enabled) {\n'
        '    if(gHumanSLSearchEnabled || gBotHasHumanEvaluator) {\n'
        '      gHumanSLSearchEnabled = false; gHumanSLSearchProfile.clear();\n'
        '      if(!ensureStandardAsyncBot()) return 0;\n'
        '      gBotLine.clear(); gNeedsPositionReset = true;\n'
        '    }\n'
        '    return 1;\n'
        '  }\n'
        '  if(gHumanNNEval == nullptr || profileName == nullptr) { gErr = "Human SL search needs a loaded Human model and valid profile"; return 0; }\n'
        '  try {\n'
        '    std::string name(profileName); SGFMetadata profile = SGFMetadata::getProfile(name);\n'
        '    if(!profile.initialized) { gErr = "Human SL search profile did not initialize"; return 0; }\n'
        '    if(!ensureHumanSLAsyncBot()) return 0;\n'
        '    if(!gHumanSLSearchEnabled || gHumanSLSearchProfile != name) {\n'
        '      stopPonder(); gHumanSLSearchEnabled = true; gHumanSLSearchProfile = name;\n'
        '      gBotLine.clear(); gNeedsPositionReset = true;\n'
        '    }\n'
        '    return 1;\n'
        '  } catch(const std::exception& e) { gErr = e.what(); return 0; }\n'
        '}\n'
        'KATAEVAL_EXPORT int kgeGetHumanPolicy(const int* moveLocs, const int* moveCols, int numMoves,\n'
        '                                    int toPla, double komi, const char* profileName, float* policyOut) {\n' 
        '  if(gHumanNNEval == nullptr || policyOut == nullptr || profileName == nullptr) { gErr = "Human SL model is not loaded or arguments are invalid"; return 0; }\n'
        '  try {\n'
        '    if(toPla != P_BLACK && toPla != P_WHITE) { gErr = "invalid player to move for Human SL"; return 0; }\n'
        '    if(numMoves < 0 || numMoves > 8192 || (numMoves > 0 && (moveLocs == nullptr || moveCols == nullptr))) { gErr = "Human SL branch exceeds the 8192-move limit or has null move arrays"; return 0; }\n'
        '    if(!gHasInitialPosition) { gErr = "initial board position was not set before Human SL inference"; return 0; }\n'
        '    Player expectedPla = gInitialPlayer;\n'
        '    for(int i = 0; i < numMoves; i++) {\n'
        '      if(moveLocs[i] < -1 || moveLocs[i] >= gXLen * gYLen) { gErr = "Human SL branch contains an invalid move location"; return 0; }\n'
        '      if(moveCols[i] != P_BLACK && moveCols[i] != P_WHITE) { gErr = "Human SL branch contains an invalid move colour"; return 0; }\n'
        '      if(moveCols[i] != expectedPla) { gErr = "Human SL branch has an out-of-turn move"; return 0; }\n'
        '      expectedPla = (expectedPla == P_BLACK) ? P_WHITE : P_BLACK;\n'
        '    }\n'
        '    if(expectedPla != (Player)toPla) { gErr = "Human SL side-to-move does not match the selected branch"; return 0; }\n'
        '    stopPonder();\n'
        '    Board board; BoardHistory hist; buildBoardHist(moveLocs, moveCols, numMoves, komi, board, hist);\n'
        '    std::string pName(profileName);\n'
        '    bool validProfile = false;\n'
        '    for(const char* era : {"rank_", "preaz_"}) {\n'
        '      for(const char* rank : {"20k","19k","18k","17k","16k","15k","14k","13k","12k","11k","10k","9k","8k","7k","6k","5k","4k","3k","2k","1k","1d","2d","3d","4d","5d","6d","7d","8d","9d"}) if(pName == std::string(era) + rank) validProfile = true;\n'
        '    }\n'
        '    if(!validProfile) { gErr = "unsupported Human SL profile"; return 0; }\n'
        '    SGFMetadata profile = SGFMetadata::getProfile(pName);\n'
        '    if(!profile.initialized) { gErr = "Human SL profile did not initialize"; return 0; }\n'
        '    MiscNNInputParams params; NNResultBuf buf; Rand symmetryRand;\n'
        '    std::unique_ptr<std::shared_ptr<NNOutput>> averaged(gHumanNNEval->averageMultipleSymmetries(\n'
        '      board, hist, (Player)toPla, &profile, params, buf, false, symmetryRand, 2));\n'
        '    if(!averaged || !*averaged) { gErr = "Human SL evaluator returned no averaged policy"; return 0; }\n'
        '    const std::shared_ptr<NNOutput> out = *averaged;\n'
        '    for(int y = 0; y < gYLen; y++) for(int x = 0; x < gXLen; x++) {\n'
        '      Loc loc = Location::getLoc(x, y, gXLen); int dst = y * gXLen + x;\n'
        '      if(hist.isLegal(board, loc, (Player)toPla)) {\n'
        '        float p = out->policyProbs[NNPos::locToPos(loc, gXLen, gXLen, gYLen)];\n'
        '        policyOut[dst] = (std::isfinite(p) && p > 0.0f) ? p : 0.0f;\n'
        '      } else policyOut[dst] = 0.0f;\n'
        '    }\n'
        '    float passP = out->policyProbs[NNPos::locToPos(Board::PASS_LOC, gXLen, gXLen, gYLen)];\n'
        '    policyOut[gXLen * gYLen] = (std::isfinite(passP) && passP > 0.0f) ? passP : 0.0f;\n'
        '    // This externally sampled move is not the searched child; force a fresh root next turn.\n'
        '    gBotLine.clear(); gNeedsPositionReset = true;\n'
        '    return 1;\n' 
        '  } catch(const std::exception& e) { gErr = e.what(); return 0; }\n'
        '}\n'
        '// Shared prologue for BOTH search entry points: engine init, tree reuse (advance via\n',
        "Human SL model loading and rank-conditioned policy C APIs")

    # Enforce the important distinction: the documented one-visit imitation path
    # must not eagerly construct the heavier dual-evaluator AsyncBot. The bot is
    # created lazily only by an explicit >1-visit guided-search request. Raw Human
    # SL policy sampling averages two symmetries, as recommended by KataGo.
    patched_cpp = cpp.read_text(encoding="utf-8")
    load_fn = patched_cpp[patched_cpp.find("KATAEVAL_EXPORT int kgeLoadHumanModel"):patched_cpp.find("static bool ensureStandardAsyncBot")]
    policy_fn = patched_cpp[patched_cpp.find("KATAEVAL_EXPORT int kgeGetHumanPolicy"):patched_cpp.find("// Shared prologue for BOTH search entry points")]
    setter_fn = patched_cpp[patched_cpp.find("KATAEVAL_EXPORT int kgeSetHumanSLSearch"):patched_cpp.find("KATAEVAL_EXPORT int kgeGetHumanPolicy")]
    if "new AsyncBot" in load_fn or "ensureHumanSLAsyncBot" not in setter_fn:
        raise SystemExit("Human SL dual-evaluator AsyncBot must be lazy and only enabled for the optional stronger search mode.")
    if "ensureStandardAsyncBot" not in setter_fn or "gBotHasHumanEvaluator" not in setter_fn:
        raise SystemExit("Disabling stronger Human SL search must restore the ordinary single-evaluator KataGo bot.")
    if "averageMultipleSymmetries" not in policy_fn or "symmetryRand, 2" not in policy_fn:
        raise SystemExit("Raw Human SL imitation policy must use the documented two-symmetry averaged policy.")

    # The native search can use both evaluators. One visit stays a raw-policy
    # imitation path; >1 visits use KataGo's documented weightless Human-SL
    # exploration recipe. Set these parameters inside SearchParams, not on the
    # worker request payload, and leave the standard search defaults untouched.
    # A finite chosen-move PiklLambda is essential: KataGo's default huge value
    # effectively disables utility filtering, so extra visits would otherwise
    # fail to make the selected human-like move stronger. Lambda=0.5 matches the
    # official analysis-guide example's exp(utility / 0.5) weighting.
    # The pinned upstream source has two spaces before this comment, while
    # compatible upstream formatting revisions may use one space or a tab.
    # Match the statement/comment structurally and preserve the original line.
    human_search_anchor = re.compile(
        r"(?m)^(?P<indent>[ \t]*)gBot->setParamsNoClearing\(params\);"
        r"(?P<gap>[ \t]+)// keep the reused tree[ \t]*$"
    )
    human_search_parameters = (
        "if(gHumanSLSearchEnabled) {\n"
        "  SGFMetadata humanProfile = SGFMetadata::getProfile(gHumanSLSearchProfile);\n"
        '  if(!humanProfile.initialized) { gErr = "Human SL search profile is invalid"; return false; }\n'
        "  params.humanSLProfile = humanProfile;\n"
        "  params.ignorePreRootHistory = false;\n"
        "  params.humanSLRootExploreProbWeightless = 0.5;\n"
        "  params.humanSLCpuctPermanent = 2.0;\n"
        "  params.humanSLChosenMoveProp = 1.0;\n"
        "  params.humanSLChosenMovePiklLambda = 0.5; // weight human prior by exp(utility / 0.5)\n"
        "  params.humanSLChosenMoveIgnorePass = true;\n"
        "  params.chosenMoveTemperature = 1.0; params.chosenMoveTemperatureEarly = 1.0;\n"
        "  params.rootNumSymmetriesToSample = 2;\n"
        "}\n"
    )
    replace_once_regex(
        cpp, human_search_anchor,
        lambda match: human_search_parameters + match.group(0),
        "native Human SL guided-search parameters",
    )

    # Apply the area restriction AFTER updating SearchParams, through AsyncBot's
    # public mutator API. getSearch() deliberately returns const Search* because
    # an asynchronous search may still be running; mutating through it is both
    # rejected by the compiler and unsafe. AsyncBot's setters stop/wait first,
    # then forward to Search. A depth of one excludes off-rectangle root moves
    # only, then normal replies are allowed.
    area_restriction = (
        "\n// KaTrain-style area of interest: ban off-rectangle root moves for one ply only.\n"
        "// The opponent and all later plies remain unrestricted; pass is deliberately left legal.\n"
        "{\n"
        "  std::vector<int> blackBans, whiteBans;\n"
        "  if(gAreaRootRestrictionEnabled) { std::vector<int>& banned = (gAreaAllowedRootPlayer == P_BLACK) ? blackBans : whiteBans;\n"
        "    banned.assign(Board::MAX_ARR_SIZE, 1);\n"
        "    for(int flatLoc : gAreaAllowedRootMoves) { Loc loc = Location::getLoc(flatLoc % gXLen, flatLoc / gXLen, gXLen); if(loc < 0 || loc >= Board::MAX_ARR_SIZE) { gErr = \"area-of-interest location mapping failed\"; return false; } banned[(size_t)loc] = 0; }\n"
        "  }\n"
        "  gBot->setAvoidMoveUntilByLoc(blackBans, whiteBans);\n"
        "  gBot->setAvoidMoveUntilRescaleRoot(gAreaRootRestrictionEnabled);\n"
        "}\n"
    )
    set_params_anchor = re.compile(
        r"(?m)^(?P<indent>[ \t]*)gBot->setParamsNoClearing\(params\);"
        r"(?P<tail>[ \t]+// keep the reused tree[ \t]*)$"
    )
    replace_once_regex(
        cpp, set_params_anchor,
        lambda match: match.group(0) + area_restriction,
        "apply area-of-interest restriction after setting search params",
    )

    patched_cpp = cpp.read_text(encoding="utf-8")
    if ("kgeSetAreaAllowedMoves" not in patched_cpp
            or "gBot->setAvoidMoveUntilByLoc(blackBans, whiteBans)" not in patched_cpp
            or "gBot->setAvoidMoveUntilRescaleRoot(gAreaRootRestrictionEnabled)" not in patched_cpp):
        raise SystemExit("Pinned KataGo C++ source lacks the const-correct AsyncBot area-of-interest root-move restriction.")

    # These upstream tests also pass the filename to kgeLoad. They must use a .txt.gz
    # path in the WASM FS; otherwise the exact same bytes are parsed as binary floats.
    for test_path in (fallback_test, eval_test, handicap_test):
        replace_once(test_path,
            "const model = process.argv[2] || here + 'demo/model-b10c128.bin.gz';",
            "const model = process.argv[2] || here + 'demo/model-b10c128.txt.gz';",
            f"{test_path.name} default model path")
        replace_once(test_path,
            "M.FS.writeFile('/m.bin.gz', new Uint8Array(readFileSync(model)));",
            "M.FS.writeFile('/m.txt.gz', new Uint8Array(readFileSync(model)));",
            f"{test_path.name} virtual model filename")
        replace_once(test_path,
            "['/m.bin.gz', ",
            "['/m.txt.gz', ",
            f"{test_path.name} kgeLoad filename")

    replace_once(worker,
        'async function handleMessage(e) {\n',
        'async function loadHumanModel(req) {\n'
        '  if (!ready) throw new Error(\'engine not initialized\');\n'
        '  if (M.ccall(\'kgeBackendIsGpu\', \'number\', [], []) !== 0) throw new Error(\'Human SL is supported only by the Eigen CPU backend.\');\n'
        '  if (humanReady) return { humanReady: true, alreadyLoaded: true };\n'
        '  const bytes = await cachedNet(req.url, req.sha256, \'downloading-human-model\');\n'
        '  postMessage({ progress: true, state: \'loading-human-model\', loaded: bytes.byteLength, total: bytes.byteLength, message: \'Human SL download verified; initializing the 18-block CPU network…\' });\n'
        '  M.FS.writeFile(\'/human-model.bin.gz\', new Uint8Array(bytes));\n'        '  const ok = await M.ccall(\'kgeLoadHumanModel\', \'number\', [\'string\', \'number\'], [\'/human-model.bin.gz\', N], { async: true });\n'
        '  if (!ok) throw new Error(\'kgeLoadHumanModel: \' + M.ccall(\'kgeError\', \'string\', [], []));\n'
        '  humanReady = true; return { humanReady: true, modelId: req.modelId || \'b18c384nbt-humanv0\' };\n'
        '}\n'
        'async function getHumanPolicy(req) {\n'
        '  if (!humanReady) throw new Error(\'Human SL model has not been loaded.\');\n'
        '  M.ccall(\'kgeStopSearch\', \'number\', [], []);\n'
        '  setInitialPosition(req); const n = writeMoves(req.moves || []);\n'
        '  const ok = await M.ccall(\'kgeGetHumanPolicy\', \'number\', [\'number\',\'number\',\'number\',\'number\',\'number\',\'string\',\'number\'],\n'
        '    [mlPtr, mcPtr, n, req.toPlay, req.komi ?? 7.5, String(req.profile || \'rank_5k\'), humanPolicyPtr], { async: true });\n'
        '  if (!ok) throw new Error(\'kgeGetHumanPolicy: \' + M.ccall(\'kgeError\', \'string\', [], []));\n'
        '  return { policy: M.HEAPF32.slice(humanPolicyPtr >> 2, (humanPolicyPtr >> 2) + N * N + 1), profile: String(req.profile || \'rank_5k\'), policyQueries: 1, policySymmetrySamples: 2, policyEvaluations: 2 };\n'
        '}\n'
        'async function handleMessage(e) {\n',
        "worker-side lazy Human SL model loading and policy query")

    replace_once(worker,
        '    if (type === \'init\') postMessage({ id, ok: true, ...(await init(e.data.netFile, e.data.boardSize, e.data.wasmBinary, e.data.forceCpu, e.data.fp16, e.data.optimism, e.data.netSha256, e.data.netFormat)) });',
        '    if (type === \'init\') postMessage({ id, ok: true, ...(await init(e.data.netFile, e.data.boardSize, e.data.wasmBinary, e.data.forceCpu, e.data.fp16, e.data.optimism, e.data.netSha256, e.data.netFormat)) });\n'
        '    else if (type === \'load-human\') postMessage({ id, ok: true, ...(await loadHumanModel(e.data)) });\n'
        '    else if (type === \'human-policy\') { const r = await getHumanPolicy(e.data); postMessage({ id, ok: true, ...r }, [r.policy.buffer]); }',
        "Human SL worker message dispatch")

    replace_once(worker,
        "  if (t === 'eval' || t === 'search' || t === 'stop') pollToken++;\n",
        "  if (['eval', 'search', 'stop', 'load-human', 'human-policy'].includes(t)) pollToken++;\n",
        "Human SL requests supersede active search and ponder")

    print("Patched KataGo WebGPU with arbitrary root setup, format-correct text/binary standard-model loading, verified model loading, lazy optional Human SL guided search, and two-symmetry raw-policy imitation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
