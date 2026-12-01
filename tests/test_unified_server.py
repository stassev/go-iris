# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_unified_server_serves_main_and_photo_sites_same_origin_with_isolation_headers():
    with tempfile.TemporaryDirectory() as td:
        project = Path(td)
        play = project / "site-play"
        photo = project / "site-browser"
        (play / "engine").mkdir(parents=True)
        photo.mkdir()
        (play / "index.html").write_text("main-go-board", encoding="utf-8")
        (play / "engine" / "engine-assets.json").write_text("{}", encoding="utf-8")
        (photo / "index.html").write_text("photo-recognizer", encoding="utf-8")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "tools" / "serve_play_site.py"), "--site", str(project), "--port", str(port)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            main_response = None
            for _ in range(60):
                try:
                    main_response = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1)
                    break
                except Exception:
                    time.sleep(0.1)
            assert main_response is not None, "unified server did not start"
            assert main_response.geturl().endswith("/site-play/")
            assert main_response.read().decode() == "main-go-board"
            for header, expected in [
                ("Cross-Origin-Opener-Policy", "same-origin"),
                ("Cross-Origin-Embedder-Policy", "require-corp"),
                ("Cross-Origin-Resource-Policy", "same-origin"),
            ]:
                assert main_response.headers.get(header) == expected
            photo_response = urllib.request.urlopen(f"http://127.0.0.1:{port}/site-browser/index.html", timeout=2)
            assert photo_response.read().decode() == "photo-recognizer"
            assert photo_response.headers.get("Cross-Origin-Embedder-Policy") == "require-corp"
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
