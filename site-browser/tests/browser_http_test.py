# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Serve unmodified browser ES modules through a mocked static HTTPS origin."""
from __future__ import annotations
import mimetypes
from pathlib import Path
from urllib.parse import unquote, urlparse
TEST_ORIGIN = "https://gobnn.test"

def install_static_module_routes(page, root: Path, origin: str = TEST_ORIGIN) -> None:
    root = Path(root).resolve()
    def serve(route):
        parsed = urlparse(route.request.url)
        target = (root / unquote(parsed.path).lstrip("/")).resolve()
        try: target.relative_to(root)
        except ValueError:
            route.fulfill(status=403, body="forbidden"); return
        if not target.is_file():
            route.fulfill(status=404, body="not found"); return
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if target.suffix in {".mjs", ".js"}: content_type = "text/javascript; charset=utf-8"
        route.fulfill(status=200, body=target.read_bytes(), headers={
            "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
            "Access-Control-Allow-Headers": "*", "Cache-Control": "no-store", "Content-Type": content_type,
        })
    page.route(f"{origin}/**", serve)

def module_url(path: Path, root: Path, origin: str = TEST_ORIGIN) -> str:
    return f"{origin}/{Path(path).resolve().relative_to(Path(root).resolve()).as_posix()}"
