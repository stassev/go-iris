#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Serve site-browser locally with the COOP/COEP headers required by threaded WASM."""
from __future__ import annotations
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "site-browser"

class Handler(SimpleHTTPRequestHandler):
    server_version = "GoBoardFellowDev/2.0.11"
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()
    def log_message(self, fmt, *args):
        print(f"[http] {self.address_string()} - {fmt % args}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bind", default="127.0.0.1", help="bind address (default: loopback only)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--site", type=Path, default=ROOT, help="site directory (default: site-browser)")
    args = ap.parse_args()
    site = args.site.resolve()
    if not (site / "index.html").is_file():
        raise SystemExit(f"site directory is missing index.html: {site}")
    server = ThreadingHTTPServer((args.bind, args.port), partial(Handler, directory=str(site)))
    print(f"[http] Serving {site}")
    print(f"[http] URL: http://{args.bind}:{args.port}/")
    print(f"[http] COOP: same-origin")
    print(f"[http] COEP: require-corp")
    print(f"[http] Smoke test: http://{args.bind}:{args.port}/katago-smoke.html")
    print("[http] Press Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[http] Stopping.")
    finally:
        server.server_close()

if __name__ == "__main__":
    main()
