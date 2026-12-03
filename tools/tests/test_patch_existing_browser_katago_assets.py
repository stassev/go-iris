# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
PATCHER = ROOT / "tools" / "patch_existing_browser_katago_assets.py"
OLD_MODULE = 'var pthreadMainJs=_scriptName;worker=new Worker(pthreadMainJs,{workerData:"em-pthread",name:"em-pthread"});'
NEW_MODULE = 'var pthreadMainJs=Module["pthreadMainScriptUrlOrBlob"]||_scriptName;worker=new Worker(pthreadMainJs,{workerData:"em-pthread",name:"em-pthread"});'
OLD_DIAGNOSTICS = """  constructor(url, options) {
    const id = ++gbfPthreadSpawnCount;
    diag(`pthread worker ${id}: creating`);
    try { super(url, options); } catch (error) { diag(`pthread worker ${id}: constructor failed: ${error && error.message || error}`); throw error; }
    this.addEventListener('error', event => diag(`pthread worker ${id}: error: ${event.message || event.type || 'worker failed'}${event.filename ? ` (${event.filename}:${event.lineno || 0})` : ''}`));
    this.addEventListener('messageerror', () => diag(`pthread worker ${id}: message deserialization failed`));
  }
"""
OLD_WORKER = """  // The module is loaded via importScripts INTO this worker, so emscripten's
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
"""
NEW_WORKER = """  // Emscripten's generated pthread bootstrap uses _scriptName. Since this module
  // is imported into kata-worker.js, _scriptName is the wrapper URL, not this file.
  // Pass the actual sibling module URL to the project-patched PThread allocator so
  // nested workers load kataeval-mt.js directly and enter Emscripten's pthread path.
  const pthreadMainScriptUrl = new URL('kataeval-mt.js', self.location.href).href;
  diag(`createKata: spawning thread pool from ${pthreadMainScriptUrl}…`);
  M = await createKata({
    // The page fetched the wasm for us (a worker's fetch() also fails over the cert);
    // use those bytes directly so the worker never fetches the wasm.
    wasmBinary,
    pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl,
"""
OLD_SIGNATURE = 'async function init(netFile, boardSize, wasmBinary, forceCpu, fp16, optimism, netSha256) {'
LEGACY_SIGNATURE = 'async function init(netFile, boardSize, wasmBinary, jsText, forceCpu, fp16, optimism, netSha256) {'
NEW_SIGNATURE = 'async function init(netFile, boardSize, wasmBinary, forceCpu, fp16, optimism, netSha256, netFormat) {'
OLD_DISPATCH = "    if (type === 'init') postMessage({ id, ok: true, ...(await init(e.data.netFile, e.data.boardSize, e.data.wasmBinary, e.data.forceCpu, e.data.fp16, e.data.optimism, e.data.netSha256)) });"
LEGACY_DISPATCH = "    if (type === 'init') postMessage({ id, ok: true, ...(await init(e.data.netFile, e.data.boardSize, e.data.wasmBinary, e.data.jsText, e.data.forceCpu, e.data.fp16, e.data.optimism, e.data.netSha256)) });"
NEW_DISPATCH = "    if (type === 'init') postMessage({ id, ok: true, ...(await init(e.data.netFile, e.data.boardSize, e.data.wasmBinary, e.data.forceCpu, e.data.fp16, e.data.optimism, e.data.netSha256, e.data.netFormat)) });"


def _sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_engine(engine: pathlib.Path, *, legacy: bool = False) -> None:
    engine.mkdir(parents=True)
    model_loader = ("  M.FS.writeFile('/model.txt.gz', new Uint8Array(await cachedNet(netFile, netSha256)));\n"
                    "  const ok = await M.ccall('kgeLoad', 'number', ['string', 'number'], ['/model.txt.gz', N], { async: true });\n")
    signature = LEGACY_SIGNATURE if legacy else OLD_SIGNATURE
    dispatch = LEGACY_DISPATCH if legacy else OLD_DISPATCH
    worker = signature + "\n" + model_loader + OLD_DIAGNOSTICS + OLD_WORKER + "\n" + dispatch + "\n"
    module = "prefix;" + OLD_MODULE + ";suffix"
    (engine / "kata-worker.js").write_text(worker, encoding="utf-8")
    (engine / "kataeval-mt.js").write_text(module, encoding="utf-8")
    manifest = {
        "engine": "KataGo WebGPU",
        "threadedSearch": True,
        "rulesApiVersion": "japanese-chinese-aga-v2",
        "pthreadPoolSize": 14,
        "searchThreadsMax": 8,
        "threadPoolBudget": {"minimumRequiredWorkers": 12, "poolSize": 14},
        "sha256": {
            "worker": _sha(engine / "kata-worker.js"),
            "module": _sha(engine / "kataeval-mt.js"),
            "wasm": "wasm-unchanged",
            "model": "model-unchanged",
        },
    }
    (engine / "engine-assets.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def test_hotfix_updates_worker_module_and_manifest_without_touching_other_assets(tmp_path: pathlib.Path) -> None:
    engine = tmp_path / "site-play" / "engine"
    _make_engine(engine)
    wasm = engine / "kataeval-mt.wasm"
    model = engine / "model-b10c128.txt.gz"
    wasm.write_bytes(b"wasm bytes must remain unchanged")
    model.write_bytes(b"model bytes must remain unchanged")
    before = {p.name: _sha(p) for p in (wasm, model)}

    subprocess.run([sys.executable, str(PATCHER), "--engine-dir", str(engine)], check=True, capture_output=True, text=True)

    worker = (engine / "kata-worker.js").read_text(encoding="utf-8")
    module = (engine / "kataeval-mt.js").read_text(encoding="utf-8")
    manifest = json.loads((engine / "engine-assets.json").read_text(encoding="utf-8"))
    assert NEW_SIGNATURE in worker
    assert "creating ${String(url)}" in worker
    assert "module initialized" in worker
    assert "bootstrap error" in worker
    assert NEW_WORKER in worker
    assert NEW_DISPATCH in worker
    assert "function standardModelPath(netFile, netFormat)" in worker
    assert "katago-binary-gzip" in worker and "katago-text-gzip" in worker
    assert "M.FS.writeFile(modelPath" in worker
    assert "['modelPath', N]" not in worker  # ccall uses a variable, not a string literal
    assert "[modelPath, N]" in worker
    assert "['/model.txt.gz', N]" not in worker
    # Execute the injected helper, not just its string representation. KataGo
    # selects its parser from the suffix of the path passed to kgeLoad.
    helper = re.search(r"function standardModelPath\(netFile, netFormat\) \{[\s\S]*?\n\}", worker)
    assert helper, "format-aware loader helper must be present exactly as executable JS"
    node_check = "\n".join([
        "globalThis.self = { location: { href: 'https://example.test/engine/kata-worker.js' } };",
        helper.group(0),
        "const assert = require('node:assert/strict');",
        "assert.equal(standardModelPath('https://example.test/models/tf3.bin.gz', 'katago-binary-gzip'), '/model.bin.gz');",
        "assert.equal(standardModelPath('https://example.test/models/b10.txt.gz', 'katago-text-gzip'), '/model.txt.gz');",
        "assert.throws(() => standardModelPath('https://example.test/models/tf3.bin.gz', 'katago-text-gzip'), /do not match/);",
        "assert.throws(() => standardModelPath('https://example.test/models/b10.txt.gz', 'katago-binary-gzip'), /do not match/);",
    ])
    subprocess.run(["node", "-e", node_check], check=True, capture_output=True, text=True)
    assert NEW_MODULE in module
    assert manifest["standardModelLoader"] == "suffix-aware-v1"
    assert "e.data.jsText" not in worker
    assert "new Blob([jsText]" not in worker
    assert manifest["pthreadWorkerBootstrap"] == "module-url-v1"
    assert manifest["sha256"]["worker"] == _sha(engine / "kata-worker.js")
    assert manifest["sha256"]["module"] == _sha(engine / "kataeval-mt.js")
    assert {p.name: _sha(p) for p in (wasm, model)} == before

    # The operation is safe to rerun after an interrupted install.
    subprocess.run([sys.executable, str(PATCHER), "--engine-dir", str(engine)], check=True, capture_output=True, text=True)
    assert manifest["pthreadWorkerBootstrap"] == json.loads((engine / "engine-assets.json").read_text())["pthreadWorkerBootstrap"]
    assert (engine / "kata-worker.js").read_text(encoding="utf-8") == worker
    assert (engine / "kataeval-mt.js").read_text(encoding="utf-8") == module



def test_hotfix_supports_legacy_worker_init_signature_with_js_text_argument(tmp_path: pathlib.Path) -> None:
    engine = tmp_path / "legacy-engine"
    _make_engine(engine, legacy=True)
    result = subprocess.run([sys.executable, str(PATCHER), "--engine-dir", str(engine)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    worker = (engine / "kata-worker.js").read_text(encoding="utf-8")
    assert NEW_SIGNATURE in worker
    assert NEW_DISPATCH in worker
    assert "e.data.jsText" not in worker
    assert "new Blob([jsText]" not in worker
    assert "function standardModelPath(netFile, netFormat)" in worker


def test_hotfix_refuses_an_unrecognized_generated_runtime_without_writing(tmp_path: pathlib.Path) -> None:
    engine = tmp_path / "engine"
    _make_engine(engine)
    module_path = engine / "kataeval-mt.js"
    module_path.write_text("different Emscripten allocator", encoding="utf-8")
    before_worker = (engine / "kata-worker.js").read_bytes()
    before_manifest = (engine / "engine-assets.json").read_bytes()

    result = subprocess.run([sys.executable, str(PATCHER), "--engine-dir", str(engine)], capture_output=True, text=True)
    assert result.returncode != 0
    assert "Emscripten pthread allocator" in result.stderr
    assert (engine / "kata-worker.js").read_bytes() == before_worker
    assert (engine / "engine-assets.json").read_bytes() == before_manifest


def test_hotfix_preflights_all_site_directories_before_writing_any(tmp_path: pathlib.Path) -> None:
    first = tmp_path / "site-browser" / "engine"
    second = tmp_path / "site-play" / "engine"
    _make_engine(first)
    _make_engine(second)
    (second / "kataeval-mt.js").write_text("unknown allocator shape", encoding="utf-8")
    first_worker_before = (first / "kata-worker.js").read_bytes()
    first_manifest_before = (first / "engine-assets.json").read_bytes()

    result = subprocess.run([
        sys.executable, str(PATCHER),
        "--engine-dir", str(first), "--engine-dir", str(second),
    ], capture_output=True, text=True)
    assert result.returncode != 0
    assert "No engine directories were modified" in result.stderr
    assert (first / "kata-worker.js").read_bytes() == first_worker_before
    assert (first / "engine-assets.json").read_bytes() == first_manifest_before
