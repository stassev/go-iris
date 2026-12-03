# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Offline fixture tests for project-specific KataGo source patching."""
from __future__ import annotations
import pathlib
import shlex
import subprocess
import sys
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
PATCHER = ROOT / "tools" / "patch_katago_webgpu.py"


def test_final_visit_patch_matches_pinned_upstream_two_space_indentation(tmp_path: pathlib.Path) -> None:
    # This is copied verbatim from saigo-online/katago-webgpu at the pinned
    # d5ad1c0423dba989c60a2f06b1848e7eec2b5941 commit (kataeval.cpp line 927).
    from tools.patch_katago_webgpu import patch_final_visit_count

    cpp = tmp_path / "kataeval.cpp"
    cpp.write_text(
        "void poll() {\n"
        "  scalarsOut[0] = done ? locToIdx(gSearchBestLoc.load()) : snap.best;\n"
        "  scalarsOut[1] = done ? 1 : 0;   scalarsOut[2] = gPollReused.load();\n"
        "  scalarsOut[3] = snap.visits;    scalarsOut[4] = pvLen;   scalarsOut[5] = nc;   scalarsOut[6] = nOwn;\n"
        "}\n",
        encoding="utf-8",
    )
    patch_final_visit_count(cpp)
    patched = cpp.read_text(encoding="utf-8")
    assert "  scalarsOut[3] = done ? gSearchFinalVisits.load(std::memory_order_acquire) : snap.visits;" in patched
    assert "  scalarsOut[4] = pvLen;   scalarsOut[5] = nc;   scalarsOut[6] = nOwn;" in patched


def test_final_visit_patch_tolerates_whitespace_but_requires_unique_line(tmp_path: pathlib.Path) -> None:
    from tools.patch_katago_webgpu import patch_final_visit_count

    for index, indent in enumerate(("    ", "\t")):
        cpp = tmp_path / f"kataeval-{index}.cpp"
        cpp.write_text(
            f"{indent}scalarsOut[3]  =  snap.visits;  scalarsOut[4] = pvLen; scalarsOut[5] = nc; scalarsOut[6] = nOwn;\n",
            encoding="utf-8",
        )
        patch_final_visit_count(cpp)
        assert "gSearchFinalVisits.load(std::memory_order_acquire)" in cpp.read_text(encoding="utf-8")

    ambiguous = tmp_path / "ambiguous.cpp"
    line = "  scalarsOut[3] = snap.visits; scalarsOut[4] = pvLen; scalarsOut[5] = nc; scalarsOut[6] = nOwn;\n"
    ambiguous.write_text(line + line, encoding="utf-8")
    with pytest.raises(SystemExit, match="expected one regex anchor.*found 2"):
        patch_final_visit_count(ambiguous)


def test_patch_current_worker_root_and_human_sl_apis(tmp_path: pathlib.Path) -> None:
    cpp = tmp_path / "kataeval.cpp"
    build = tmp_path / "build-eval.sh"
    worker = tmp_path / "kata-worker.js"
    fallback_test = tmp_path / "test-fallback.mjs"
    eval_test = tmp_path / "test-eval.mjs"
    handicap_test = tmp_path / "test-handicap.mjs"
    cpp.write_text('''#include <algorithm>
std::string gErr = "";
NNEvaluator* gNNEval = nullptr;    // 1 server thread owns the WebGPU device (deferred init)
AsyncBot* gBot = nullptr;
std::vector<std::pair<Loc, Player>> gBotLine;  // the bot's current line — for tree reuse
void ensureKataEngine() {
  gBot->setAlwaysIncludeOwnerMap(true);  // so getAverageTreeOwnership (the territory heatmap) is available
    /*requireExactNNLen*/true, /*inputsUseNHWC*/false,  // WebGPU = NCHW
}
static std::atomic<bool> gSnapWantOwn{true};
static std::atomic<bool> gSearchDone{true};
static std::atomic<Loc> gSearchBestLoc{Board::NULL_LOC};
void kgeSearchBegin() {
    gSnapWantOwn.store(true);   // interactive search: keep the ownership heatmap fresh
    gSearchDone = false;
    gSearchBestLoc.store(Board::NULL_LOC);
    gBot->genMoveAsyncAnalyze(rootPla, 0, TimeControls(), 1.0,
      [](Loc loc, int, Search*) { gSearchBestLoc.store(loc); gSearchDone.store(true); },
      0.08, 0.05, analyzeCb);
}
KATAEVAL_EXPORT int kgePollAll(int* scalarsOut) {
  scalarsOut[3] = snap.visits;    scalarsOut[4] = pvLen;   scalarsOut[5] = nc;   scalarsOut[6] = nOwn;
    return 1;
}
float getAverageTreeOwnership(int perspective, int root, int includePass) { return 0.0f; }
KATAEVAL_EXPORT int kgeEvalSeqKata(const int* moveLocs, const int* moveCols, int numMoves,
                                   int toPla, double komi, int* boardOut, float* policyOut, float* valueOut, float* ownerOut) {
  gNNEval->evaluate(board, hist, (Player)toPla, params, buf,
                    /*skipCache*/false, /*includeOwnerMap*/ownerOut != nullptr);
    if(ownerOut && out->whiteOwnerMap != NULL)
      for(int i = 0; i < hw; i++) ownerOut[i] = out->whiteOwnerMap[i];
  return 1;
}
KATAEVAL_EXPORT const char* kgeError(void) { return gErr.c_str(); }
void buildBoardHist(const int* moveLocs, const int* moveCols, int numMoves, double komi, Board& board, BoardHistory& hist) {
  Rules rules = Rules::getTrompTaylorish();
  rules.komi = (float)komi;
  board = Board(gXLen, gYLen);
  auto toLoc = [](int mv) {
    return (mv < 0) ? Board::PASS_LOC : Location::getLoc(mv % gXLen, mv / gXLen, gXLen);
  };
}
  if(gBot->getSearch()->getRootNode() != NULL && common == gBotLine.size()) {
    gBot->setPosition(rootPla, board, hist);
  }
  gBotLine = newLine;
  gBot->setParamsNoClearing(params);  // keep the reused tree
// Shared prologue for BOTH search entry points: engine init, tree reuse (advance via
''', encoding="utf-8")
    build.write_text('''EXPORTS="_kgeStopSearch,_kgeSetStrength,_kgeSetPolicyOptimism"
LINKEXTRA=( -pthread -sPTHREAD_POOL_SIZE=33 -sINITIAL_MEMORY=512MB )  # 1 NN server + up to 32 search threads
echo "==> linking -> web/demo/$OUTNAME.js"
emcc "${OBJS[@]}" --use-port=emdawnwebgpu -sUSE_ZLIB=1 \
  -fexceptions -o "$ROOT/web/demo/$OUTNAME.js"
bundle() { [ -f "$1" ] && { cp "$1" "$ROOT/web/demo/$2"; echo "==> bundled $(basename "$1") -> web/demo/$2"; }; }
bundle "$ROOT/cpp/tests/models/g170e-b10c128-s1141046784-d204142634.bin.gz" model-b10c128.bin.gz
''', encoding="utf-8")
    worker.write_text('''const MAXMV = 2048, PVCAP = 32, MAXCAND = 8;   // MAXMV matches the page (analyze.html) so long games aren't truncated
let M = null, N = 19, ready = false;
async function init(netFile, boardSize, wasmBinary, jsText, forceCpu, fp16, optimism) {
  // The module is loaded via importScripts INTO this worker, so emscripten's
  // _scriptName would point at kata-worker.js — it would then spawn pthread workers
  // as new Worker('kata-worker.js') (re-running THIS file) instead of the pthread
  // bootstrap. mainScriptUrlOrBlob tells it the real module URL so pthread + wasm
  // loading resolve correctly.
  // Spawn pthread workers from a blob: URL (built from the page-fetched JS text), not
  // the https URL — a nested new Worker(https-url) fails over a self-signed/overridden
  // cert. The blob is same-origin and in-memory, so no cert is involved.
  const moduleBlob = new Blob([jsText], { type: 'text/javascript' });
  diag('createKata: spawning thread pool…');
  M = await createKata({
    // The page fetched the wasm for us (a worker's fetch() also fails over the cert);
    // use those bytes directly so the worker never fetches the wasm.
    wasmBinary,
    mainScriptUrlOrBlob: moduleBlob,
    locateFile: (p) => new URL(p, self.location.href).href,
  });
}
async function cachedNet(url) {
  let cache = null;
  try { cache = await caches.open('saigo-nets-v1'); } catch (_) { cache = null; }
  if (cache) { const hit = await cache.match(url); if (hit) return await hit.arrayBuffer(); }
  const res = await fetch(url);
  if (!res.ok) throw new Error('fetch ' + url + ' -> ' + res.status);
  if (cache) { try { await cache.put(url, res.clone()); } catch (_) {} }
  return await res.arrayBuffer();
}
  M.FS.writeFile('/model.bin.gz', new Uint8Array(await cachedNet(netFile)));
  const ok = await M.ccall('kgeLoad', 'number', ['string', 'number'], ['/model.bin.gz', N], { async: true });
  if (!ok) throw new Error('kgeLoad: ' + M.ccall('kgeError', 'string', [], []));
  mlPtr = M._malloc(MAXMV * 4); mcPtr = M._malloc(MAXMV * 4);
    function writeMoves(moves) {
  const n = Math.min(moves.length, MAXMV);
  const mi = mlPtr >> 2, ci = mcPtr >> 2;
  for (let i = 0; i < n; i++) { M.HEAP32[mi + i] = moves[i].loc; M.HEAP32[ci + i] = moves[i].col; }
  return n;
}
async function search(req, token) {
  if (!ready) throw new Error('engine not initialized');
  const moves = req.moves || [];
}
async function evalPos(req) {
  if (!ready) throw new Error('engine not initialized');
  const n = writeMoves(req.moves || []);
  const HW = N * N;
  const ok = await M.ccall('kgeEvalSeqKata', 'number', ['number','number','number','number','number','number','number','number','number'],
    [mlPtr, mcPtr, n, req.toPlay, req.komi ?? 7.5, bPtr, pPtr, vPtr, req.owner ? oPtr : 0], { async: true });
  if (!ok) throw new Error('kgeEvalSeqKata: ' + M.ccall('kgeError', 'string', [], []));
  return { owner: req.owner ? M.HEAPF32.slice(oPtr >> 2, (oPtr >> 2) + HW) : null };
}
function pollStats() { return { ownership: nOwn > 0 ? M.HEAPF32.slice(ownPtr >> 2, (ownPtr >> 2) + nOwn) : null }; }
    else if (type === 'strength') {      // limit playing strength for the next search
}
async function handleMessage(e) {
  const { id, type } = e.data;
  try {
    if (type === 'init') postMessage({ id, ok: true, ...(await init(e.data.netFile, e.data.boardSize, e.data.wasmBinary, e.data.jsText, e.data.forceCpu, e.data.fp16, e.data.optimism)) });
    else if (type === 'stop') postMessage({ id, ok: true });
  } catch (error) { postMessage({ id, ok: false, error: String(error) }); }
}
onmessage = (e) => {
  const t = e.data.type;
  if (t === 'eval' || t === 'search') pollToken++;
};
''', encoding="utf-8")

    test_source = lambda board: (
        "const model = process.argv[2] || here + 'demo/model-b10c128.bin.gz';\n"
        "M.FS.writeFile('/m.bin.gz', new Uint8Array(readFileSync(model)));\n"
        f"M.ccall('kgeLoad', 'number', ['string', 'number'], ['/m.bin.gz', {board}], {{ async: true }});\n"
    )
    fallback_test.write_text(test_source(19), encoding="utf-8")
    eval_test.write_text(test_source(19), encoding="utf-8")
    handicap_test.write_text(test_source("N"), encoding="utf-8")
    subprocess.run([
        sys.executable, str(PATCHER), str(cpp), str(build), str(worker),
        str(fallback_test), str(eval_test), str(handicap_test),
    ], check=True)
    c = cpp.read_text(encoding="utf-8")
    b = build.read_text(encoding="utf-8")
    w = worker.read_text(encoding="utf-8")
    # The upstream test fixture is intentionally a partial worker excerpt, so
    # syntax-check the newly injected diagnostic wrapper as a standalone unit.
    diag_start = w.index("// Forward nested pthread Worker failures")
    diag_end = w.index("let M =", diag_start)
    diagnostic_snippet = (
        "const diag = () => {};\n"
        "const self = { Worker: class { addEventListener() {} } };\n"
        + w[diag_start:diag_end]
    )
    diagnostic_file = worker.with_name("pthread-diagnostics-syntax.js")
    diagnostic_file.write_text(diagnostic_snippet, encoding="utf-8")
    subprocess.run(["node", "--check", str(diagnostic_file)], check=True, timeout=10)
    patched_tests = [p.read_text(encoding="utf-8") for p in (fallback_test, eval_test, handicap_test)]
    assert "kgeSetInitialPosition" in c and "gNeedsPositionReset" in c
    assert "kgeSetRules(int rulesId)" in c
    assert 'if(rulesId == 0) gRules = Rules::parseRules("japanese")' in c
    assert 'else if(rulesId == 1) gRules = Rules::parseRules("chinese")' in c
    assert 'else if(rulesId == 2) gRules = Rules::parseRules("aga")' in c
    assert '"scoring":"TERRITORY"' in c and '"ko":"SITUATIONAL"' in c
    assert '"whiteHandicapBonus":"0"' in c
    assert "kgeSetWantOwnership(int enabled)" in c and "gSnapWantOwn.store(enabled != 0" in c
    assert "gSnapWantOwn{false}" in c and "gSnapWantOwn{true}" not in c
    assert c.index("static std::atomic<bool> gSnapWantOwn{false}") < c.index("void ensureKataEngine()"), "ownership flag must be declared before ensureKataEngine reads it"
    assert "Ownership request flag must be declared before ensureKataEngine()" in PATCHER.read_text(encoding="utf-8")
    assert "gSnapWantOwn.store(true)" not in c and "Ownership is controlled per request" in c
    assert "setAlwaysIncludeOwnerMap(gSnapWantOwn.load())" in c
    assert "gBot->setAlwaysIncludeOwnerMap(true)" not in c
    assert "gBot->setAlwaysIncludeOwnerMap(enabled != 0)" in c
    assert "gInitialHandicapCount" in c and "setAssumeMultipleStartingBlackMovesAreHandicap(true)" in c
    assert "Rules rules = gRules;" in c
    assert "!gNeedsPositionReset" in c
    assert "static std::atomic<int> gSearchFinalVisits{0}" in c
    assert "search->getRootValues(finalValues)" in c
    assert "gSearchFinalVisits.store(finalVisits, std::memory_order_release)" in c
    assert "done ? gSearchFinalVisits.load(std::memory_order_acquire) : snap.visits" in c
    assert "NNEvaluator* gHumanNNEval" in c
    assert "inputsUseNHWC*/(kgeBackendIsGpu() == 0)" in c
    assert "kgeLoadHumanModel" in c and "kgeGetHumanPolicy" in c
    assert "params.humanSLRootExploreProbWeightless = 0.5" in c
    assert "params.humanSLCpuctPermanent = 2.0" in c
    assert "params.humanSLChosenMovePiklLambda = 0.5" in c, "higher visits must apply utility filtering or the added search will not affect move choice"
    assert "modelFile[0] == '\\0'" in c  # emitted C++ must contain the valid '\0' character literal
    assert "requiresSGFMetadata()" in c and "SGFMetadata::getProfile" in c
    load_human = c[c.index("KATAEVAL_EXPORT int kgeLoadHumanModel"):c.index("static bool ensureStandardAsyncBot")]
    human_setter = c[c.index("KATAEVAL_EXPORT int kgeSetHumanSLSearch"):c.index("KATAEVAL_EXPORT int kgeGetHumanPolicy")]
    human_policy = c[c.index("KATAEVAL_EXPORT int kgeGetHumanPolicy"):c.index("// Shared prologue for BOTH search entry points")]
    assert "new AsyncBot" not in load_human, "normal one-visit imitation must not allocate a dual-evaluator AsyncBot"
    assert "ensureHumanSLAsyncBot" in human_setter, "dual-evaluator search is lazy and only entered when explicitly enabled"
    assert "ensureStandardAsyncBot" in human_setter, "returning to one-visit imitation must restore the simple single-evaluator bot"
    assert "gBotHasHumanEvaluator" in human_setter, "switching away from stronger search must discard the dual-evaluator bot"
    standard_helper = c[c.index("static bool ensureStandardAsyncBot"):c.index("static bool ensureHumanSLAsyncBot")]
    human_bot_helper = c[c.index("static bool ensureHumanSLAsyncBot"):c.index("KATAEVAL_EXPORT int kgeSetHumanSLSearch")]
    assert "gBot = new AsyncBot(SearchParams::basicDecentParams(), gNNEval, (NNEvaluator*)NULL" in standard_helper
    assert "ensureStandardAsyncBot();" not in standard_helper, "standard-bot restoration must not recurse on its own allocation failure"
    assert "ensureStandardAsyncBot();" in human_bot_helper, "failed optional bot allocation must attempt to restore ordinary KataGo"
    assert "averageMultipleSymmetries" in human_policy and "symmetryRand, 2" in human_policy
    assert "policyQueries: 1, policySymmetrySamples: 2, policyEvaluations: 2" in w
    assert "policySymmetrySamples: 2" in w
    assert "_kgeSetRules" in b and "_kgeSetInitialPosition" in b and "_kgeSetWantOwnership" in b and "_kgeLoadHumanModel" in b
    assert "PTHREAD_POOL_SIZE=14" in b and "PTHREAD_POOL_SIZE_STRICT=2" in b and "INITIAL_MEMORY=512MB" in b
    assert "2 NN servers + 1 AsyncBot + 1 analysis callback + 8 search threads + 2 reserve workers" in b
    assert "GBFObservedPthreadWorker" in w and "pthread worker" in w and "message deserialization failed" in w
    assert "pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl" in w
    assert "new URL('kataeval-mt.js', self.location.href).href" in w
    assert "mainScriptUrlOrBlob: moduleBlob" not in w
    assert "e.data.jsText" not in w
    assert 'em++ "${OBJS[@]}" --use-port=emdawnwebgpu' in b
    assert 'emcc "${OBJS[@]}" --use-port=emdawnwebgpu' not in b
    assert "ALLOW_MEMORY_GROWTH=1" in b and "MAXIMUM_MEMORY=2048MB" in b
    assert 'if [[ -n "$source" && -f "$source" ]]' in b
    assert 'skipped optional bundle' in b and 'return 0' in b
    assert "not enough WebAssembly memory" in c
    assert "KataGo network SHA-256 mismatch" in w
    assert "function setInitialPosition(req)" in w
    assert "M.ccall('kgeSetRules'" in w and "req.rules" in w
    assert "req.handicap" in w and "['number', 'number', 'number', 'number']" in w
    assert "req.wantOwnership ? 1 : 0" in w and "kgeSetWantOwnership" in w
    assert "ownership:" in w and "M.HEAPF32.slice" in w
    assert "req.owner ? oPtr : 0" in w and "owner: req.owner ? M.HEAPF32.slice" in w
    assert "/*includeOwnerMap*/ownerOut != nullptr" in c
    assert "if(ownerOut)" in c and "direct neural evaluator returned no ownership head" in c
    assert "ownerOut[i] = out->whiteOwnerMap[i]" in c
    assert "function loadHumanModel(req)" in w and "function getHumanPolicy(req)" in w
    assert "humanOnly" not in w
    assert "type === 'load-human'" in w and "type === 'human-policy'" in w
    assert "forceCpu was requested but KataGo selected WebGPU" in w
    assert "cachedNet(netFile, netSha256)" in w
    assert "function standardModelPath(netFile, netFormat)" in w
    assert "katago-binary-gzip" in w and "katago-text-gzip" in w
    assert "M.FS.writeFile(modelPath" in w
    assert "[modelPath, N]" in w
    assert "M.FS.writeFile('/model.txt.gz'" not in w
    assert "['/model.txt.gz', N]" not in w
    assert "model-b10c128.txt.gz" in b
    assert all("model-b10c128.txt.gz" in t and "'/m.txt.gz'" in t and "['/m.txt.gz', " in t for t in patched_tests)
    assert all("model-b10c128.bin.gz" not in t and "'/m.bin.gz'" not in t for t in patched_tests)
    assert "moves.length > MAXMV" in w
    assert "load-human', 'human-policy" in w
    assert "kgeSetHumanSLSearch" in w
    assert "req.humanSLStrong ? 1 : 0" in w
    assert "kgeSetAreaAllowedMoves" in c and "gAreaAllowedRootMoves" in c
    assert "gBot->setAvoidMoveUntilByLoc(blackBans, whiteBans)" in c
    assert "gBot->setAvoidMoveUntilRescaleRoot(gAreaRootRestrictionEnabled)" in c
    assert "Search* areaSearch = gBot->getSearch()" not in c, "getSearch() is const and must only be used for inspection"
    params_pos = c.index("gBot->setParamsNoClearing(params);  // keep the reused tree")
    area_pos = c.index("gBot->setAvoidMoveUntilByLoc(blackBans, whiteBans)")
    assert area_pos > params_pos, "the native area restriction must be applied after the reused AsyncBot receives its new parameters"
    assert "areaMovesPtr = M._malloc(N * N * 4)" in w
    assert "M.ccall('kgeSetAreaAllowedMoves'" in w and "req.toPlay || req.initialToPlay" in w

    # An absent optional model must not trip `set -e`; a present model must copy.
    build.write_text(
        'set -euo pipefail\nROOT=' + shlex.quote(str(tmp_path / "project")) + '\n'
        + b[b.index('bundle() {'):], encoding="utf-8"
    )
    project = tmp_path / "project"
    (project / "cpp" / "tests" / "models").mkdir(parents=True)
    (project / "web" / "demo").mkdir(parents=True)
    existing = project / "cpp" / "tests" / "models" / "present.bin.gz"
    existing.write_bytes(b"present-model")
    with build.open("a", encoding="utf-8") as f:
        f.write('\nbundle "${MISSING_OPTIONAL_NET:-}" missing.bin.gz\n')
        f.write(f'bundle "{existing}" present.bin.gz\n')
    subprocess.run(["bash", str(build)], check=True, capture_output=True, text=True)
    assert not (project / "web" / "demo" / "missing.bin.gz").exists()
    assert (project / "web" / "demo" / "present.bin.gz").read_bytes() == b"present-model"



def test_human_search_patch_anchor_accepts_whitespace_variants(tmp_path: pathlib.Path) -> None:
    """The pinned upstream comment alignment must not break the patcher."""
    import re

    sys.path.insert(0, str(ROOT))
    from tools.patch_katago_webgpu import replace_once_regex

    pattern = re.compile(
        r"(?m)^(?P<indent>[ \t]*)gBot->setParamsNoClearing\(params\);"
        r"(?P<gap>[ \t]+)// keep the reused tree[ \t]*$"
    )
    for index, spacing in enumerate((" ", "  ", "\t")):
        source = tmp_path / f"kataeval-{index}.cpp"
        source.write_text(
            f"  gBot->setParamsNoClearing(params);{spacing}// keep the reused tree\n",
            encoding="utf-8",
        )
        replace_once_regex(
            source, pattern, lambda match: "// patched\n" + match.group(0), "test anchor"
        )
        patched = source.read_text(encoding="utf-8")
        assert patched.startswith("// patched\n")
        assert "gBot->setParamsNoClearing(params);" in patched

    ambiguous = tmp_path / "ambiguous.cpp"
    ambiguous.write_text(
        "gBot->setParamsNoClearing(params); // keep the reused tree\n"
        "gBot->setParamsNoClearing(params);  // keep the reused tree\n",
        encoding="utf-8",
    )
    try:
        replace_once_regex(ambiguous, pattern, "// patched\n", "ambiguous test")
    except SystemExit as exc:
        assert "found 2" in str(exc)
    else:
        raise AssertionError("ambiguous Human SL patch anchor was accepted")
