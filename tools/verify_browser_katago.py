#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Verify generated Browser KataGo assets and deployment header configuration."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MODEL = "g170e-b10c128-s1141046784-d204142634"
EXPECTED_MODEL_FILE = "model-b10c128.txt.gz"
EXPECTED_MODEL_FORMAT = "katago-text-gzip"
EXPECTED_MODEL_SHA = "3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4"
EXPECTED_HUMAN_MODEL = "b18c384nbt-humanv0"
EXPECTED_HUMAN_BYTES = 99_066_230
EXPECTED_HUMAN_SHA = "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_headers(site: Path) -> int:
    errors = 0
    headers = site / "_headers"
    if not headers.is_file():
        print(f"[verify] FAIL missing static-host _headers file: {headers}", file=sys.stderr)
        return 1
    data = headers.read_text(encoding="utf-8", errors="replace")
    for value in (
        "Cross-Origin-Opener-Policy: same-origin",
        "Cross-Origin-Embedder-Policy: require-corp",
    ):
        if value in data:
            print(f"[verify] OK   static host header configured: {value}")
        else:
            print(f"[verify] FAIL site-browser/_headers missing: {value}", file=sys.stderr)
            errors += 1
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", type=Path, default=ROOT / "site-browser", help="site-browser directory (or copied deployment tree)")
    args = ap.parse_args()
    site = args.site.resolve()
    engine = site / "engine"
    manifest_path = engine / "engine-assets.json"
    errors = 0

    if not manifest_path.is_file():
        print("[verify] NOT READY: no generated Browser KataGo engine is installed.", file=sys.stderr)
        print(f"[verify] Missing manifest: {manifest_path}", file=sys.stderr)
        print("[verify] This is expected in the source-only ZIP before the build.", file=sys.stderr)
        print("[verify] Run from the repository root: ./tools/setup_browser_katago.sh", file=sys.stderr)
        print("[verify] The setup command must continue from '[setup] Emscripten ready' to '[build]'.", file=sys.stderr)
        print("[verify] If it stops earlier, inspect the newest build-logs/setup-browser-katago-*.log.", file=sys.stderr)
        errors += 1
        errors += check_headers(site)
        return 2 if errors else 0

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"[verify] OK   manifest found: {manifest_path}")
    except Exception as exc:
        print(f"[verify] FAIL manifest is invalid JSON: {exc}", file=sys.stderr)
        return 1

    def ok(message: str) -> None:
        print(f"[verify] OK   {message}")

    def bad(message: str) -> None:
        nonlocal errors
        errors += 1
        print(f"[verify] FAIL {message}", file=sys.stderr)

    if manifest.get("threadedSearch") is True:
        ok("threaded KataGo search build is declared")
    else:
        bad("manifest does not declare threadedSearch=true")
    source_commit = str(manifest.get("upstreamCommit", ""))
    if len(source_commit) == 40 and all(c in "0123456789abcdef" for c in source_commit.lower()):
        ok(f"upstream source commit is pinned: {source_commit}")
    else:
        bad(f"manifest does not contain a full immutable upstream commit: {source_commit!r}")
    emscripten_version = str(manifest.get("emscriptenVersion", ""))
    if emscripten_version and emscripten_version.split(".")[0].isdigit() and int(emscripten_version.split(".")[0]) >= 6:
        ok(f"Emscripten compiler version recorded: {emscripten_version}")
    else:
        bad(f"manifest lacks a supported Emscripten version: {emscripten_version!r}")
    if manifest.get("rulesApiVersion") == "japanese-chinese-aga-v2":
        ok("Japanese, Chinese and both AGA rules C API is declared")
    else:
        bad(f"manifest lacks the four-ruleset API (got {manifest.get('rulesApiVersion')!r}); rebuild with this release patcher")
    if manifest.get("areaOfInterestApiVersion") == "one-ply-root-allow-moves-v1":
        ok("KataGo one-ply root area-of-interest restriction API is declared")
    else:
        bad(f"manifest lacks the native area-of-interest API (got {manifest.get('areaOfInterestApiVersion')!r}); rebuild with this release patcher")
    budget = manifest.get("threadPoolBudget", {})
    if (manifest.get("pthreadPoolSize") == 14 and manifest.get("searchThreadsMax") == 8
            and budget.get("minimumRequiredWorkers") == 12 and budget.get("poolSize") == 14):
        ok("dual-evaluator pthread pool: 14 workers (12 required + 2 reserved; up to 8 search threads)")
    else:
        bad(f"thread-pool manifest must declare 14 workers, 8 search threads and a 12-worker minimum budget; got {manifest.get('pthreadPoolSize')!r}/{manifest.get('searchThreadsMax')!r}/{budget!r}")
    if manifest.get("pthreadWorkerBootstrap") == "module-url-v1":
        ok("pthread workers launch the actual kataeval-mt.js module")
    else:
        bad("manifest lacks pthreadWorkerBootstrap=module-url-v1; rebuild to fix recursive wrapper-worker spawning")
    if manifest.get("standardModelLoader") == "suffix-aware-v1":
        ok("standard KataGo loader distinguishes binary-gzip and text-gzip model suffixes")
    else:
        bad("manifest lacks standardModelLoader=suffix-aware-v1; TF3 binary networks could be sent to the text-float parser")
    if manifest.get("modelId") == EXPECTED_MODEL:
        ok(f"model identity: {EXPECTED_MODEL}")
    else:
        bad(f"unexpected model identity: {manifest.get('modelId')}")
    if manifest.get("model") != EXPECTED_MODEL_FILE:
        bad(f"standard model must be named {EXPECTED_MODEL_FILE} to preserve KataGo text-float parsing; got {manifest.get('model')}")
    if manifest.get("modelFormat") != EXPECTED_MODEL_FORMAT:
        bad(f"standard model format marker must be {EXPECTED_MODEL_FORMAT}; got {manifest.get('modelFormat')}")
    for source_key in ("modelSourceUsed", "humanModelSourceUsed"):
        if not isinstance(manifest.get(source_key), str) or not manifest.get(source_key).strip():
            bad(f"manifest lacks the actual verified download source field {source_key}")
    hashes = manifest.get("sha256", {})
    for key in ("worker", "module", "wasm", "model", "humanModel"):
        name = manifest.get(key)
        if not name:
            bad(f"manifest lacks {key} filename")
            continue
        path = engine / name
        if not path.is_file() or path.stat().st_size == 0:
            bad(f"missing/empty engine file: {path}")
            continue
        actual = sha(path)
        if actual != hashes.get(key):
            bad(f"{key} SHA-256 mismatch: {actual}")
        else:
            ok(f"{key}: {path.name} ({path.stat().st_size:,} bytes; SHA-256 OK)")
        if key == "module":
            module_text = path.read_text(encoding="utf-8", errors="replace")
            if 'Module["pthreadMainScriptUrlOrBlob"]||_scriptName' in module_text:
                ok("generated Emscripten pthread allocator honors the explicit module URL")
            else:
                bad("generated Emscripten module still launches pthreads from _scriptName; patch the module after MT=1 build")
        if key == "worker":
            worker_text = path.read_text(encoding="utf-8", errors="replace")
            if "pthreadMainScriptUrlOrBlob: pthreadMainScriptUrl" in worker_text and "new URL('kataeval-mt.js', self.location.href).href" in worker_text:
                ok("worker passes the sibling kataeval-mt.js URL to Emscripten")
            else:
                bad("kata-worker.js does not provide the real pthread module URL")
            if all(token in worker_text for token in (
                    "function standardModelPath(netFile, netFormat)",
                    "katago-binary-gzip", "katago-text-gzip",
                    "M.FS.writeFile(modelPath", "[modelPath, N]")):
                ok("worker writes each standard network using its matching KataGo model suffix")
            else:
                bad("kata-worker.js does not pass a format-correct binary/text model path to kgeLoad")
        if key == "model" and actual != EXPECTED_MODEL_SHA:
            bad(f"model hash is not the approved g170 network hash: {actual}")
        if key == "humanModel":
            if manifest.get("humanModelId") != EXPECTED_HUMAN_MODEL:
                bad(f"unexpected Human SL model identity: {manifest.get('humanModelId')}")
            if path.stat().st_size != EXPECTED_HUMAN_BYTES:
                bad(f"Human SL model size is not {EXPECTED_HUMAN_BYTES:,} bytes")
            if actual != EXPECTED_HUMAN_SHA:
                bad(f"Human SL model hash is not the approved network hash: {actual}")
            if manifest.get("humanModelBytes") != EXPECTED_HUMAN_BYTES:
                bad("manifest Human SL model byte count is incorrect")
            if "not CC0" not in str(manifest.get("humanModelLicense", "")):
                bad("Human SL model's separate non-CC0 licence is not identified")
        if key in ("model", "humanModel"):
            try:
                with gzip.open(path, "rb") as stream:
                    while stream.read(1024 * 1024):
                        pass
                ok(f"{key} gzip stream/CRC is valid")
            except Exception as exc:
                bad(f"{key} gzip integrity check failed: {exc}")

    for filename in ("SOURCE-COMMIT.txt", "UPSTREAM-LICENSE.txt", "NETWORK-LICENSE-CC0.txt", "HUMAN-SL-NETWORK-LICENSE.txt"):
        if (engine / filename).is_file():
            ok(f"license/provenance file present: {filename}")
        else:
            bad(f"missing license/provenance file: {filename}")
    errors += check_headers(site)
    if errors:
        print(f"[verify] FAILED: {errors} issue(s).", file=sys.stderr)
        return 1
    print("[verify] PASS: Browser KataGo asset set and deployment headers are internally consistent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
