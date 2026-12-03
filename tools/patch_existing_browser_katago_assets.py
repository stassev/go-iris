#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Hot-patch already-built Browser KataGo assets without rebuilding C++ or WASM.

The v1.8.6.1 generated Emscripten runtime used _scriptName from kata-worker.js
when allocating pthread workers. This script fixes the generated JS module and
its wrapper in-place, then refreshes only their manifest hashes and worker ABI markers.
It fixes the TF3 standard-network loader mismatch by selecting /model.bin.gz
for binary-gzip networks and /model.txt.gz for text-float networks. The .wasm
and network files are never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

OLD_MODULE = 'var pthreadMainJs=_scriptName;worker=new Worker(pthreadMainJs,{workerData:"em-pthread",name:"em-pthread"});'
NEW_MODULE = 'var pthreadMainJs=Module["pthreadMainScriptUrlOrBlob"]||_scriptName;worker=new Worker(pthreadMainJs,{workerData:"em-pthread",name:"em-pthread"});'

OLD_WORKER_BOOTSTRAP = """  // The module is loaded via importScripts INTO this worker, so emscripten's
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
NEW_WORKER_BOOTSTRAP = """  // Emscripten's generated pthread bootstrap uses _scriptName. Since this module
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
OLD_WORKER_DIAGNOSTICS = """  constructor(url, options) {
    const id = ++gbfPthreadSpawnCount;
    diag(`pthread worker ${id}: creating`);
    try { super(url, options); } catch (error) { diag(`pthread worker ${id}: constructor failed: ${error && error.message || error}`); throw error; }
    this.addEventListener('error', event => diag(`pthread worker ${id}: error: ${event.message || event.type || 'worker failed'}${event.filename ? ` (${event.filename}:${event.lineno || 0})` : ''}`));
    this.addEventListener('messageerror', () => diag(`pthread worker ${id}: message deserialization failed`));
  }
"""
NEW_WORKER_DIAGNOSTICS = """  constructor(url, options) {
    const id = ++gbfPthreadSpawnCount;
    diag(`pthread worker ${id}: creating ${String(url)} (${options?.name || 'unnamed'})`);
    try { super(url, options); } catch (error) { diag(`pthread worker ${id}: constructor failed: ${error && error.message || error}`); throw error; }
    this.addEventListener('message', event => {
      const cmd = event.data && event.data.cmd;
      if (cmd === 3) diag(`pthread worker ${id}: module initialized`);
      else if (cmd === 8) diag(`pthread worker ${id}: bootstrap error: ${event.data.error || 'unknown error'}`);
    });
    this.addEventListener('error', event => diag(`pthread worker ${id}: error: ${event.message || event.type || 'worker failed'}${event.filename ? ` (${event.filename}:${event.lineno || 0})` : ''}`));
    this.addEventListener('messageerror', () => diag(`pthread worker ${id}: message deserialization failed`));
  }
"""
# v2.2.5 build outputs already removed jsText from the worker init signature.
# Also accept the immediately preceding legacy worker form for safe in-place upgrades.
OLD_INIT_SIGNATURE = 'async function init(netFile, boardSize, wasmBinary, forceCpu, fp16, optimism, netSha256) {'
LEGACY_INIT_SIGNATURE = 'async function init(netFile, boardSize, wasmBinary, jsText, forceCpu, fp16, optimism, netSha256) {'
NEW_INIT_SIGNATURE = 'async function init(netFile, boardSize, wasmBinary, forceCpu, fp16, optimism, netSha256, netFormat) {'
OLD_INIT_DISPATCH = "    if (type === 'init') postMessage({ id, ok: true, ...(await init(e.data.netFile, e.data.boardSize, e.data.wasmBinary, e.data.forceCpu, e.data.fp16, e.data.optimism, e.data.netSha256)) });"
LEGACY_INIT_DISPATCH = "    if (type === 'init') postMessage({ id, ok: true, ...(await init(e.data.netFile, e.data.boardSize, e.data.wasmBinary, e.data.jsText, e.data.forceCpu, e.data.fp16, e.data.optimism, e.data.netSha256)) });"
NEW_INIT_DISPATCH = "    if (type === 'init') postMessage({ id, ok: true, ...(await init(e.data.netFile, e.data.boardSize, e.data.wasmBinary, e.data.forceCpu, e.data.fp16, e.data.optimism, e.data.netSha256, e.data.netFormat)) });"
OLD_MODEL_WRITE = "  M.FS.writeFile('/model.txt.gz', new Uint8Array(await cachedNet(netFile, netSha256)));"
NEW_MODEL_WRITE = (
    "  const modelPath = standardModelPath(netFile, netFormat);\n"
    "  M.FS.writeFile(modelPath, new Uint8Array(await cachedNet(netFile, netSha256)));"
)
OLD_MODEL_ARGUMENT = "['/model.txt.gz', N]"
NEW_MODEL_ARGUMENT = "[modelPath, N]"
MODEL_PATH_HELPER_OLD = NEW_INIT_SIGNATURE
MODEL_PATH_HELPER_NEW = (
    "function standardModelPath(netFile, netFormat) {\n"
    "  const pathname = new URL(netFile, self.location.href).pathname.toLowerCase();\n"
    "  const binary = netFormat === 'katago-binary-gzip';\n"
    "  const text = netFormat === 'katago-text-gzip';\n"
    "  if (binary && pathname.endsWith('.bin.gz')) return '/model.bin.gz';\n"
    "  if (text && pathname.endsWith('.txt.gz')) return '/model.txt.gz';\n"
    "  throw new Error('KataGo model format and filename do not match: ' + netFormat + ' / ' + pathname);\n"
    "}\n"
    + NEW_INIT_SIGNATURE
)


def replace_once(text: str, old: str, new: str, description: str) -> tuple[str, bool]:
    old_count, new_count = text.count(old), text.count(new)
    if old_count == 0 and new_count == 1:
        return text, False
    if old_count != 1 or new_count:
        raise RuntimeError(
            f"cannot patch {description}: expected one old anchor and no new anchor; "
            f"found old={old_count}, new={new_count}. No assets were written."
        )
    return text.replace(old, new, 1), True


def insert_before_once(text: str, anchor: str, prefix: str, description: str) -> tuple[str, bool]:
    """Insert a helper exactly once immediately before a unique function signature."""
    if prefix in text:
        return text, False
    count = text.count(anchor)
    if count != 1:
        raise RuntimeError(f"cannot insert {description}: expected one anchor, found {count}")
    return text.replace(anchor, prefix + anchor, 1), True


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_engine(engine: Path) -> dict:
    """Validate and stage a complete engine-directory patch without writing."""
    manifest_path = engine / "engine-assets.json"
    worker_path = engine / "kata-worker.js"
    module_path = engine / "kataeval-mt.js"
    for path in (manifest_path, worker_path, module_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"required existing engine asset is missing or empty: {path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("engine") != "KataGo WebGPU" or manifest.get("threadedSearch") is not True:
        raise RuntimeError(f"not a supported threaded Browser KataGo manifest: {manifest_path}")
    if manifest.get("rulesApiVersion") != "japanese-chinese-aga-v2":
        raise RuntimeError(f"engine does not have the current four-ruleset API: {manifest_path}")
    budget = manifest.get("threadPoolBudget", {})
    if (manifest.get("pthreadPoolSize") != 14 or manifest.get("searchThreadsMax") != 8
            or budget.get("minimumRequiredWorkers") != 12 or budget.get("poolSize") != 14):
        raise RuntimeError(
            f"engine does not declare the dual-evaluator 14-worker pool and 12-worker minimum budget: {manifest_path}"
        )

    worker_text = worker_path.read_text(encoding="utf-8")
    module_text = module_path.read_text(encoding="utf-8")
    changes = False

    worker_text, changed = replace_once(worker_text, OLD_WORKER_DIAGNOSTICS, NEW_WORKER_DIAGNOSTICS, f"nested pthread diagnostics in {worker_path}")
    changes |= changed
    worker_text, changed = replace_once(worker_text, OLD_WORKER_BOOTSTRAP, NEW_WORKER_BOOTSTRAP, f"worker bootstrap in {worker_path}")
    changes |= changed
    # Select exactly one recognized pre-format-aware worker ABI. Do not run
    # replace_once() sequentially over alternatives: that helper intentionally
    # rejects a missing anchor, even when the other supported legacy form exists.
    signature_candidates = (LEGACY_INIT_SIGNATURE, OLD_INIT_SIGNATURE)
    found_signatures = [value for value in signature_candidates if value in worker_text]
    if len(found_signatures) > 1:
        raise RuntimeError(f"multiple legacy worker init signatures found in {worker_path}")
    if found_signatures:
        worker_text = worker_text.replace(found_signatures[0], NEW_INIT_SIGNATURE, 1)
        changes = True
    elif NEW_INIT_SIGNATURE not in worker_text:
        raise RuntimeError(f"cannot patch worker init signature in {worker_path}: no recognized ABI")

    dispatch_candidates = (LEGACY_INIT_DISPATCH, OLD_INIT_DISPATCH)
    found_dispatches = [value for value in dispatch_candidates if value in worker_text]
    if len(found_dispatches) > 1:
        raise RuntimeError(f"multiple legacy worker init dispatches found in {worker_path}")
    if found_dispatches:
        worker_text = worker_text.replace(found_dispatches[0], NEW_INIT_DISPATCH, 1)
        changes = True
    elif NEW_INIT_DISPATCH not in worker_text:
        raise RuntimeError(f"cannot patch worker init dispatch in {worker_path}: no recognized ABI")
    worker_text, changed = replace_once(worker_text, OLD_MODEL_WRITE, NEW_MODEL_WRITE, f"format-aware standard model write in {worker_path}")
    changes |= changed
    worker_text, changed = replace_once(worker_text, OLD_MODEL_ARGUMENT, NEW_MODEL_ARGUMENT, f"format-aware standard model argument in {worker_path}")
    changes |= changed
    helper_prefix = MODEL_PATH_HELPER_NEW[:-len(NEW_INIT_SIGNATURE)]
    worker_text, changed = insert_before_once(worker_text, NEW_INIT_SIGNATURE, helper_prefix, f"standard model path helper in {worker_path}")
    changes |= changed
    module_text, changed = replace_once(module_text, OLD_MODULE, NEW_MODULE, f"Emscripten pthread allocator in {module_path}")
    changes |= changed

    if "creating ${String(url)}" not in worker_text or "module initialized" not in worker_text or "bootstrap error" not in worker_text:
        raise RuntimeError(f"nested pthread diagnostics are incomplete in {worker_path}")
    if "pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl" not in worker_text:
        raise RuntimeError(f"worker does not pass the explicit pthread module URL: {worker_path}")
    if "new URL('kataeval-mt.js', self.location.href).href" not in worker_text:
        raise RuntimeError(f"worker does not resolve the sibling kataeval-mt.js URL: {worker_path}")
    if 'Module["pthreadMainScriptUrlOrBlob"]||_scriptName' not in module_text:
        raise RuntimeError(f"generated Emscripten allocator does not consume pthreadMainScriptUrlOrBlob: {module_path}")
    if "e.data.jsText" in worker_text or "new Blob([jsText]" in worker_text:
        raise RuntimeError(f"obsolete JS-Blob pthread bootstrap remains in {worker_path}")
    # The helper rejects format/extension mismatches before writing into Emscripten FS.
    if not all(token in worker_text for token in (
            "function standardModelPath(netFile, netFormat)", "katago-binary-gzip",
            "katago-text-gzip", "KataGo model format and filename do not match",
            "M.FS.writeFile(modelPath", "[modelPath, N]")):
        raise RuntimeError(f"format-aware standard model loading is incomplete in {worker_path}")
    if OLD_MODEL_WRITE in worker_text or OLD_MODEL_ARGUMENT in worker_text:
        raise RuntimeError(f"worker still forces the text-float model filename in {worker_path}")

    # Stage manifest checksums from the exact bytes that will be written.
    worker_bytes = worker_text.encode("utf-8")
    module_bytes = module_text.encode("utf-8")
    hashes = manifest.setdefault("sha256", {})
    hashes["worker"] = hashlib.sha256(worker_bytes).hexdigest()
    hashes["module"] = hashlib.sha256(module_bytes).hexdigest()
    manifest["pthreadWorkerBootstrap"] = "module-url-v1"
    manifest["standardModelLoader"] = "suffix-aware-v1"
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    return {
        "engine": engine,
        "worker_path": worker_path,
        "module_path": module_path,
        "manifest_path": manifest_path,
        "worker_bytes": worker_bytes,
        "module_bytes": module_bytes,
        "manifest_bytes": manifest_bytes,
        "changes": changes,
        "manifest": manifest,
    }


def write_engine_plan(plan: dict) -> bool:
    """Write a previously validated plan and verify the resulting files."""
    engine = plan["engine"]
    plan["worker_path"].write_bytes(plan["worker_bytes"])
    plan["module_path"].write_bytes(plan["module_bytes"])
    plan["manifest_path"].write_bytes(plan["manifest_bytes"])

    fresh = json.loads(plan["manifest_path"].read_text(encoding="utf-8"))
    if fresh["sha256"]["worker"] != sha256(plan["worker_path"]) or fresh["sha256"]["module"] != sha256(plan["module_path"]):
        raise RuntimeError(f"manifest hash refresh failed for {engine}")
    print(f"[pthread-hotfix] {'patched' if plan['changes'] else 'already fixed'} {engine}")
    print(f"[pthread-hotfix] worker SHA-256: {fresh['sha256']['worker']}")
    print(f"[pthread-hotfix] module SHA-256: {fresh['sha256']['module']}")
    print("[pthread-hotfix] WASM and both network files were not modified.")
    return plan["changes"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1], help="project root (defaults to this release folder)")
    parser.add_argument("--engine-dir", type=Path, action="append", help="patch a specific engine directory; may be repeated")
    args = parser.parse_args()

    if args.engine_dir:
        engines = [path.resolve() for path in args.engine_dir]
    else:
        root = args.project_root.resolve()
        engines = [root / "site-browser" / "engine", root / "site-play" / "engine"]
        engines = [path for path in engines if (path / "engine-assets.json").is_file()]
    if not engines:
        parser.error("no built engine manifest found; build Browser KataGo first")

    # Preflight every target first, so a missing second site does not leave the first patched.
    for engine in engines:
        for filename in ("engine-assets.json", "kata-worker.js", "kataeval-mt.js"):
            if not (engine / filename).is_file():
                parser.error(f"missing required runtime asset: {engine / filename}")
    plans = []
    for engine in engines:
        try:
            plans.append(prepare_engine(engine))
        except Exception as exc:
            print(f"[pthread-hotfix] ERROR {engine}: {exc}", file=sys.stderr)
            print("[pthread-hotfix] No engine directories were modified.", file=sys.stderr)
            return 1
    try:
        for plan in plans:
            write_engine_plan(plan)
    except Exception as exc:
        print(f"[pthread-hotfix] ERROR while writing staged patch: {exc}", file=sys.stderr)
        print("[pthread-hotfix] Re-run the same command; the patch is idempotent.", file=sys.stderr)
        return 1
    print(f"[pthread-hotfix] PASS: {len(plans)} engine directory/ies updated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
