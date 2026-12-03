# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import gzip
import hashlib
import json
import random
import socket
import threading
import time
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from tools import serve_play_site


class FakeUpstream:
    def __init__(self, body: bytes, declared: int | None = None):
        self.body = body
        self.offset = 0
        self.headers = {"Content-Length": str(len(body) if declared is None else declared)}
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = len(self.body)
        result = self.body[self.offset:self.offset + size]
        self.offset += len(result)
        return result

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def start_server(tmp_path: Path):
    (tmp_path / "site-play").mkdir(exist_ok=True)
    (tmp_path / "site-play" / "index.html").write_text("test", encoding="utf-8")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(serve_play_site.Handler, directory=str(tmp_path)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def patch_tiny_model(monkeypatch, body: bytes):
    monkeypatch.setattr(serve_play_site, "MODEL_DOWNLOADS", {
        "humanSL": {
            "bytes": len(body),
            "sha256": "f" * 64,
            "sources": (("official", "https://official.invalid/model.gz"),
                        ("pinned-mirror", "https://mirror.invalid/model.gz")),
        }
    })


def test_model_relay_streams_pinned_official_source_same_origin(tmp_path, monkeypatch):
    body = b"fake-gzip-model" * 8192
    patch_tiny_model(monkeypatch, body)
    upstream = FakeUpstream(body)
    calls = []

    def fake_urlopen(request, timeout):
        calls.append((request.full_url, timeout, request.get_header("User-agent")))
        return upstream

    monkeypatch.setattr(serve_play_site, "urlopen", fake_urlopen)
    server, base = start_server(tmp_path)
    try:
        with urlopen(base + "/__model-download__/humanSL", timeout=3) as response:
            received = response.read()
            assert response.status == 200
            assert response.headers["Content-Type"] == "application/gzip"
            assert response.headers["X-Model-Source"] == "official"
            assert response.headers["X-Model-SHA256"] == "f" * 64
            assert response.headers["Content-Length"] == str(len(body))
            assert "no-store" in response.headers["Cache-Control"]
        assert received == body
        assert len(calls) == 1
        assert calls[0][0] == "https://official.invalid/model.gz"
        assert calls[0][1] >= 120
        assert "Go-Board-Fellow-NN" in calls[0][2]
    finally:
        server.shutdown()
        server.server_close()


def test_model_relay_uses_only_pinned_mirror_when_official_open_fails(tmp_path, monkeypatch):
    body = b"fallback-model-bytes"
    patch_tiny_model(monkeypatch, body)
    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        if len(calls) == 1:
            raise OSError("simulated official source connection failure")
        return FakeUpstream(body)

    monkeypatch.setattr(serve_play_site, "urlopen", fake_urlopen)
    server, base = start_server(tmp_path)
    try:
        with urlopen(base + "/__model-download__/humanSL", timeout=3) as response:
            assert response.read() == body
            assert response.headers["X-Model-Source"] == "pinned-mirror"
        assert calls == ["https://official.invalid/model.gz", "https://mirror.invalid/model.gz"]
    finally:
        server.shutdown()
        server.server_close()


def test_model_relay_rejects_unknown_model_and_does_not_fetch_arbitrary_urls(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(serve_play_site, "urlopen", lambda *_args, **_kwargs: calls.append("called"))
    server, base = start_server(tmp_path)
    try:
        with pytest.raises(HTTPError) as exc:
            urlopen(base + "/__model-download__/https%3A%2F%2Fevil.invalid%2Fpayload", timeout=3)
        assert exc.value.code == 404
        assert calls == []
    finally:
        server.shutdown()
        server.server_close()


def test_model_relay_rejects_upstream_with_wrong_pinned_length(tmp_path, monkeypatch):
    expected = b"right-size"
    patch_tiny_model(monkeypatch, expected)
    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        return FakeUpstream(b"wrong-size-long", declared=len(expected) + 5)

    monkeypatch.setattr(serve_play_site, "urlopen", fake_urlopen)
    server, base = start_server(tmp_path)
    try:
        # Both fixed sources fail length validation; the local app gets a useful 502.
        with pytest.raises(HTTPError) as exc:
            urlopen(base + "/__model-download__/humanSL", timeout=3)
        assert exc.value.code == 502
        assert len(calls) == 2
        assert "expected" in exc.value.read().decode("utf-8").lower()
    finally:
        server.shutdown()
        server.server_close()


def test_python_relay_pins_match_the_play_site_catalog():
    app = (Path(__file__).resolve().parents[2] / "site-play" / "app.mjs").read_text(encoding="utf-8")
    assert set(serve_play_site.MODEL_DOWNLOADS) == {
        "b6c96", "b10c128", "humanSL", "tf3b11c768", "b18c384nbt", "b20c256", "b28c512nbt", "b40c768nbt",
    }
    for model_id in ("b6c96", "b10c128", "humanSL"):
        spec = serve_play_site.MODEL_DOWNLOADS[model_id]
        assert f"{model_id}: {{" in app
        block = app.split(f"{model_id}: {{", 1)[1].split("  },", 1)[0]
        assert spec["sha256"] in block, f"{model_id} SHA-256 differs between server and browser"
        assert str(spec["bytes"]) in block.replace("_", ""), f"{model_id} size differs between server and browser"
        assert len(spec["sources"]) == 2
        assert spec["sources"][0][0] == "official"
        assert spec["sources"][1][0] == "pinned-mirror"
        assert all(source_url.startswith("https://") for _name, source_url in spec["sources"])

    tf3 = serve_play_site.MODEL_DOWNLOADS["tf3b11c768"]
    assert tf3["dynamic_integrity"] is True
    assert tf3["min_decompressed_bytes"] >= 200_000_000
    assert tf3["max_bytes"] >= 250_000_000
    assert tf3["sources"] == (("official", "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-tf3-b11c768-s12382M-d6533M.bin.gz"),)
    assert "dynamicIntegrity: true" in app
    for model_id, filename, url, maximum in (
        ("b18c384nbt", "kata1-b18c384nbt-s9996604416-d4316597426.bin.gz", "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz", 400_000_000),
        ("b20c256", "kata1-b20c256x2-s5303129600-d1228401921.bin.gz", "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b20c256x2-s5303129600-d1228401921.bin.gz", 260_000_000),
        ("b28c512nbt", "kata1-zhizi-b28c512nbt-muonfd2.bin.gz", "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-zhizi-b28c512nbt-muonfd2.bin.gz", 650_000_000),
        ("b40c768nbt", "kata1-zhizi-b40c768nbt-s11272M-d5935M.bin.gz", "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-zhizi-b40c768nbt-s11272M-d5935M.bin.gz", 1_500_000_000),
    ):
        spec = serve_play_site.MODEL_DOWNLOADS[model_id]
        assert spec["dynamic_integrity"] is True
        assert spec["filename"] == filename
        assert spec["max_bytes"] == maximum
        assert spec["sources"] == (("official", url),)
        assert f"{model_id}: {{" in app
        assert "dynamicIntegrity: true" in app

    assert not any(host in app for host in ("media.katagotraining.org", "github.com/lightvector/KataGo/releases", "huggingface.co/salty-flower")), \
        "the browser app must not contain directly fetchable upstream model URLs"


def patch_tiny_dynamic_model(monkeypatch, body: bytes):
    monkeypatch.setattr(serve_play_site, "MODEL_DOWNLOADS", {
        "tf3b11c768": {
            "dynamic_integrity": True,
            "max_bytes": 1_000_000,
            "min_decompressed_bytes": 1000,
            "max_decompressed_bytes": 50_000,
            "sources": (("official", "https://official.invalid/tf3.bin.gz"),),
        }
    })


def test_tf3_relay_reports_upstream_progress_then_serves_verified_file(tmp_path, monkeypatch):
    model = random.Random(42).randbytes(8192)
    body = gzip.compress(model, mtime=0)
    patch_tiny_dynamic_model(monkeypatch, body)
    class SlowFakeUpstream(FakeUpstream):
        def read(self, size: int = -1) -> bytes:
            time.sleep(0.05)
            return super().read(size)
    upstream = SlowFakeUpstream(body)
    calls = []

    def fake_urlopen(request, timeout):
        calls.append((request.full_url, timeout))
        return upstream

    monkeypatch.setattr(serve_play_site, "urlopen", fake_urlopen)
    server, base = start_server(tmp_path)
    try:
        with urlopen(base + "/__model-download__/tf3b11c768", timeout=3) as response:
            assert response.status == 202
            started = json.loads(response.read().decode("utf-8"))
        job_id = started["jobId"]
        assert started["status"] == "connecting"

        deadline = time.monotonic() + 3
        snapshots = []
        while time.monotonic() < deadline:
            with urlopen(base + f"/__model-download-progress__/{job_id}", timeout=3) as response:
                snapshot = json.loads(response.read().decode("utf-8"))
            snapshots.append(snapshot)
            if snapshot["status"] in ("complete", "error"):
                break
            time.sleep(0.005)
        assert snapshot["status"] == "complete", snapshot
        assert any(item["status"] == "downloading" for item in snapshots), snapshots
        assert snapshot["bytes"] == len(body)
        assert snapshot["sha256"] == hashlib.sha256(body).hexdigest()
        assert snapshot["format"] == "katago-binary-gzip"
        assert snapshot["source"] == "official"
        assert snapshot["decompressedBytes"] == len(model)

        with urlopen(base + f"/__model-download-file__/{job_id}", timeout=3) as response:
            received = response.read()
            assert response.status == 200
            assert response.headers["Content-Type"] == "application/gzip"
            assert response.headers["X-Model-Format"] == "katago-binary-gzip"
            assert response.headers["X-Model-Source"] == "official"
            assert response.headers["X-Model-SHA256"] == hashlib.sha256(body).hexdigest()
            assert response.headers["X-Model-Bytes"] == str(len(body))
            assert int(response.headers["X-Model-Decompressed-Bytes"]) == len(model)
            assert response.headers["Content-Length"] == str(len(body))
        assert received == body
        assert calls == [("https://official.invalid/tf3.bin.gz", 15)]
        assert upstream.closed
        with pytest.raises(HTTPError):
            urlopen(base + f"/__model-download-progress__/{job_id}", timeout=3)
    finally:
        server.shutdown()
        server.server_close()


def test_tf3_relay_reports_invalid_or_truncated_gzip_as_failed_job(tmp_path, monkeypatch):
    body = b"not-a-gzip-file" * 256
    patch_tiny_dynamic_model(monkeypatch, body)
    upstream = FakeUpstream(body)
    monkeypatch.setattr(serve_play_site, "urlopen", lambda *_args, **_kwargs: upstream)
    server, base = start_server(tmp_path)
    try:
        with urlopen(base + "/__model-download__/tf3b11c768", timeout=3) as response:
            job_id = json.loads(response.read().decode("utf-8"))["jobId"]
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            with urlopen(base + f"/__model-download-progress__/{job_id}", timeout=3) as response:
                status = json.loads(response.read().decode("utf-8"))
            if status["status"] == "error":
                break
            time.sleep(0.005)
        assert status["status"] == "error"
        assert "complete valid gzip model" in status["error"].lower()
        assert upstream.closed
        with pytest.raises(HTTPError) as exc:
            urlopen(base + f"/__model-download-file__/{job_id}", timeout=3)
        assert exc.value.code == 409
    finally:
        server.shutdown()
        server.server_close()


def test_dynamic_model_download_cleanup_cancels_and_closes_upstream(tmp_path, monkeypatch):
    model = random.Random(73).randbytes(4096)
    body = gzip.compress(model, mtime=0)
    patch_tiny_dynamic_model(monkeypatch, body)

    class BlockingUpstream(FakeUpstream):
        def __init__(self, payload):
            super().__init__(payload)
            self.release = threading.Event()

        def read(self, size: int = -1) -> bytes:
            self.release.wait(2)
            if self.closed:
                return b""
            return super().read(size)

        def close(self):
            super().close()
            self.release.set()

    upstream = BlockingUpstream(body)
    monkeypatch.setattr(serve_play_site, "urlopen", lambda *_args, **_kwargs: upstream)
    server, base = start_server(tmp_path)
    try:
        with urlopen(base + "/__model-download__/tf3b11c768", timeout=3) as response:
            job_id = json.loads(response.read().decode("utf-8"))["jobId"]
        deadline = time.monotonic() + 3
        status = None
        while time.monotonic() < deadline:
            with urlopen(base + f"/__model-download-progress__/{job_id}", timeout=3) as response:
                status = json.loads(response.read().decode("utf-8"))
            if status["status"] == "downloading":
                break
            time.sleep(0.005)
        assert status and status["status"] == "downloading", status

        with urlopen(base + f"/__model-download-cleanup__/{job_id}", timeout=3) as response:
            assert json.loads(response.read().decode("utf-8"))["cleaned"] is True
        assert upstream.closed, "Cancel closes the active upstream response"

        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                with urlopen(base + f"/__model-download-progress__/{job_id}", timeout=3) as response:
                    status = json.loads(response.read().decode("utf-8"))
            except HTTPError:
                status = None
                break
            if status["status"] == "cancelled":
                break
            time.sleep(0.005)
        assert status and status["status"] == "cancelled", status
        assert status["error"] == "Download cancelled by user."
        with pytest.raises(HTTPError) as exc:
            urlopen(base + f"/__model-download-file__/{job_id}", timeout=3)
        assert exc.value.code == 409
    finally:
        server.shutdown()
        server.server_close()
