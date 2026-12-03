# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Offline protocol tests for timeout-safe, resumable model downloads."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error

MODULE_PATH = Path(__file__).resolve().parents[1] / "resumable_model_download.py"
import importlib.util
spec = importlib.util.spec_from_file_location("resumable_model_download", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(module)


class FakeResponse(io.BytesIO):
    def __init__(self, payload: bytes, *, status: int = 200, headers: dict[str, str] | None = None):
        super().__init__(payload)
        self.status = status
        self.headers = headers or {"Content-Length": str(len(payload))}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class TimeoutAfterBytes(FakeResponse):
    def __init__(self, payload: bytes, fail_after: int, *, etag: str = '"v1"'):
        super().__init__(payload, headers={"Content-Length": str(len(payload)), "ETag": etag})
        self.fail_after = fail_after

    def read(self, size: int = -1) -> bytes:
        if self.tell() >= self.fail_after:
            raise TimeoutError("simulated socket read timeout")
        remaining = self.fail_after - self.tell()
        return super().read(min(size, remaining) if size >= 0 else remaining)


def ranged_response(payload: bytes, start: int, etag: str = '"v1"') -> FakeResponse:
    tail = payload[start:]
    return FakeResponse(
        tail,
        status=206,
        headers={
            "Content-Length": str(len(tail)),
            "Content-Range": f"bytes {start}-{len(payload)-1}/{len(payload)}",
            "ETag": etag,
        },
    )


class ResumableDownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.payload = bytes((i * 31 + 7) % 251 for i in range(12000))
        self.url = "https://models.example.invalid/network.gz"
        self.target = self.root / "network.gz"
        self.part = self.root / ".network.gz.part"
        self.state = self.root / ".network.gz.part.json"

    def test_timeout_resumes_with_http_range_and_installs_exact_bytes(self):
        cutoff = 4096
        first = TimeoutAfterBytes(self.payload, cutoff)
        calls = []

        def open_url(request, timeout):
            calls.append(dict(request.header_items()))
            if len(calls) == 1:
                return first
            self.assertEqual(request.get_header("Range"), f"bytes={cutoff}-")
            self.assertEqual(request.get_header("If-range"), '"v1"')
            return ranged_response(self.payload, cutoff)

        with patch.object(module.urllib.request, "urlopen", side_effect=open_url):
            module.download_verified(
                [self.url], self.target, len(self.payload),
                lambda p: (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()),
                retries=3, retry_delay=0, chunk_size=4096,
            )
        self.assertEqual(self.target.read_bytes(), self.payload)
        self.assertEqual(len(calls), 2)
        self.assertFalse(self.part.exists())
        self.assertFalse(self.state.exists())

    def test_partial_is_preserved_across_process_invocations(self):
        cutoff = 2048
        self.part.write_bytes(self.payload[:cutoff])
        self.state.write_text(json.dumps({"url": self.url, "etag": '"v1"'}))
        with patch.object(module.urllib.request, "urlopen", return_value=ranged_response(self.payload, cutoff)) as opener:
            module.download_verified(
                [self.url], self.target, len(self.payload),
                lambda p: hashlib.sha256(p.read_bytes()).hexdigest(),
                retries=1, retry_delay=0,
            )
        self.assertEqual(opener.call_args.args[0].get_header("Range"), f"bytes={cutoff}-")
        self.assertEqual(self.target.read_bytes(), self.payload)

    def test_server_ignoring_range_restarts_instead_of_appending(self):
        cutoff = 4096
        self.part.write_bytes(b"x" * cutoff)
        self.state.write_text(json.dumps({"url": self.url, "etag": '"v1"'}))
        response = FakeResponse(self.payload, status=200, headers={"Content-Length": str(len(self.payload)), "ETag": '"v1"'})
        with patch.object(module.urllib.request, "urlopen", return_value=response) as opener:
            module.download_verified(
                [self.url], self.target, len(self.payload),
                lambda p: p.read_bytes(), retries=1, retry_delay=0,
            )
        self.assertEqual(opener.call_args.args[0].get_header("Range"), f"bytes={cutoff}-")
        self.assertEqual(self.target.read_bytes(), self.payload)

    def test_changed_etag_discards_old_prefix_and_restarts(self):
        cutoff = 2048
        self.part.write_bytes(self.payload[:cutoff])
        self.state.write_text(json.dumps({"url": self.url, "etag": '"old"'}))
        calls = []

        def open_url(request, timeout):
            calls.append(request.get_header("Range"))
            if len(calls) == 1:
                return ranged_response(self.payload, cutoff, etag='"new"')
            self.assertIsNone(request.get_header("Range"))
            return FakeResponse(self.payload, headers={"Content-Length": str(len(self.payload)), "ETag": '"new"'})

        with patch.object(module.urllib.request, "urlopen", side_effect=open_url):
            module.download_verified([self.url], self.target, len(self.payload), lambda p: p.read_bytes(), retries=2, retry_delay=0)
        self.assertEqual(calls, [f"bytes={cutoff}-", None])
        self.assertEqual(self.target.read_bytes(), self.payload)

    def test_fallback_source_is_used_after_primary_404(self):
        mirror = "https://mirror.example.invalid/network.gz"

        def open_url(request, timeout):
            if request.full_url == self.url:
                raise urllib.error.HTTPError(self.url, 404, "missing", {}, None)
            return FakeResponse(self.payload)

        with patch.object(module.urllib.request, "urlopen", side_effect=open_url):
            module.download_verified([self.url, mirror], self.target, len(self.payload), lambda p: p.read_bytes(), retries=2, retry_delay=0)
        self.assertEqual(self.target.read_bytes(), self.payload)

    def test_exhausted_timeouts_leave_partial_and_resume_metadata(self):
        cutoff = 1024
        response = TimeoutAfterBytes(self.payload, cutoff)
        with patch.object(module.urllib.request, "urlopen", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "[Rr]esumable partial retained"):
                module.download_verified([self.url], self.target, len(self.payload), lambda p: p.read_bytes(), retries=1, retry_delay=0, chunk_size=1024)
        self.assertEqual(self.part.read_bytes(), self.payload[:cutoff])
        self.assertEqual(json.loads(self.state.read_text())["url"], self.url)
        with patch.object(module.urllib.request, "urlopen", return_value=ranged_response(self.payload, cutoff)):
            module.download_verified([self.url], self.target, len(self.payload), lambda p: p.read_bytes(), retries=1, retry_delay=0)
        self.assertEqual(self.target.read_bytes(), self.payload)

    def test_invalid_range_is_rejected(self):
        cutoff = 1024
        self.part.write_bytes(self.payload[:cutoff])
        self.state.write_text(json.dumps({"url": self.url, "etag": '"v1"'}))
        bad = FakeResponse(self.payload[cutoff:], status=206, headers={
            "Content-Length": str(len(self.payload) - cutoff),
            "Content-Range": f"bytes {cutoff+1}-{len(self.payload)-1}/{len(self.payload)}",
        })
        with patch.object(module.urllib.request, "urlopen", return_value=bad):
            with self.assertRaisesRegex(RuntimeError, "unexpected Content-Range"):
                module.download_verified([self.url], self.target, len(self.payload), lambda p: p.read_bytes(), retries=1, retry_delay=0)
        self.assertFalse(self.target.exists())
        self.assertFalse(self.part.exists())
        self.assertFalse(self.state.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
