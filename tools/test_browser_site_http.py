#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""HTTP smoke-test the deployable site, COOP/COEP headers and every engine asset."""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "tools" / "serve_browser_site.py"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def fetch(base: str, path: str) -> tuple[bytes, object]:
    request = Request(f"{base}/{path.lstrip('/')}", headers={"Cache-Control": "no-cache"})
    with urlopen(request, timeout=10) as response:
        return response.read(), response.headers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=ROOT / "site-browser",
                        help="static website directory to serve (default: site-browser)")
    args = parser.parse_args()
    site = args.site.resolve()
    manifest_path = site / "engine" / "engine-assets.json"
    if not (site / "index.html").is_file():
        print(f"[http-smoke] FAIL missing site index: {site / 'index.html'}", file=sys.stderr)
        return 2
    if not manifest_path.is_file():
        print(f"[http-smoke] FAIL missing engine manifest: {manifest_path}; build KataGo first", file=sys.stderr)
        return 2
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[http-smoke] FAIL invalid engine manifest: {exc}", file=sys.stderr)
        return 2

    port = free_port()
    process = subprocess.Popen(
        [sys.executable, str(SERVER), "--bind", "127.0.0.1", "--port", str(port), "--site", str(site)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    base = f"http://127.0.0.1:{port}"
    output: list[str] = []
    try:
        ready = False
        for _ in range(80):
            if process.poll() is not None:
                raise RuntimeError("static server exited early: " + "".join(output))
            try:
                body, headers = fetch(base, "/index.html")
                if body and headers.get("Cross-Origin-Opener-Policy") == "same-origin" and headers.get("Cross-Origin-Embedder-Policy") == "require-corp":
                    ready = True
                    print(f"[http-smoke] OK site index served ({len(body):,} bytes)")
                    break
            except (URLError, TimeoutError, ConnectionError):
                time.sleep(0.125)
        if not ready:
            raise RuntimeError("server did not become ready with required COOP/COEP headers")

        required_headers = {
            "Cross-Origin-Opener-Policy": "same-origin",
            "Cross-Origin-Embedder-Policy": "require-corp",
            "Cross-Origin-Resource-Policy": "same-origin",
            "X-Content-Type-Options": "nosniff",
        }
        paths = ["engine/engine-assets.json"]
        for key in ("worker", "module", "wasm", "model", "humanModel"):
            filename = manifest.get(key)
            if not isinstance(filename, str) or not filename or Path(filename).name != filename:
                raise RuntimeError(f"manifest has unsafe or missing {key} filename: {filename!r}")
            paths.append(f"engine/{filename}")

        for path in paths:
            data, headers = fetch(base, path)
            if not data:
                raise RuntimeError(f"empty HTTP response for {path}")
            for header, expected in required_headers.items():
                actual = headers.get(header)
                if actual != expected:
                    raise RuntimeError(f"{path}: {header} expected {expected!r}, got {actual!r}")
            if path != "engine/engine-assets.json":
                key = next(k for k in ("worker", "module", "wasm", "model", "humanModel") if path == f"engine/{manifest[k]}")
                content_type = headers.get_content_type()
                if key == "wasm" and content_type != "application/wasm":
                    raise RuntimeError(f"WASM must be served as application/wasm, got {content_type!r}")
                if key in ("worker", "module") and content_type not in ("text/javascript", "application/javascript"):
                    raise RuntimeError(f"JavaScript asset has unexpected Content-Type {content_type!r}")
                if key == "humanModel" and content_type not in ("application/gzip", "application/x-gzip", "application/octet-stream"):
                    raise RuntimeError(f"Human SL model has unexpected Content-Type {content_type!r}")
                digest = hashlib.sha256(data).hexdigest()
                if digest != manifest.get("sha256", {}).get(key):
                    raise RuntimeError(f"HTTP-served {key} asset differs from manifest SHA-256: {digest}")
                print(f"[http-smoke] OK {key:6s} HTTP {len(data):>12,} bytes; SHA-256 and headers verified")
            else:
                print(f"[http-smoke] OK manifest HTTP {len(data):,} bytes; headers verified")
        print("[http-smoke] PASS: static URLs, response headers and served asset bytes are deployment-ready.")
        return 0
    except Exception as exc:
        print(f"[http-smoke] FAIL: {exc}", file=sys.stderr)
        return 1
    finally:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
        if process.stdout:
            tail = process.stdout.read()
            if tail:
                for line in tail.splitlines()[-12:]:
                    print(f"[http-smoke] [server] {line}")


if __name__ == "__main__":
    raise SystemExit(main())
