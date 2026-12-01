#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Offline regression tests for the model downloader's atomic/verified behavior."""
from __future__ import annotations
import gzip
import hashlib
import importlib.util
import io
import pathlib
import tempfile
import unittest
from unittest.mock import patch

MODULE_PATH = pathlib.Path(__file__).resolve().parents[1] / "download_katago_model.py"
spec = importlib.util.spec_from_file_location("download_katago_model", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(module)

class FakeResponse(io.BytesIO):
    status = 200
    def __init__(self, payload: bytes):
        super().__init__(payload)
        self.headers = {"Content-Length": str(len(payload))}
    def __enter__(self): return self
    def __exit__(self, *args): self.close()

class DownloadModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.payload = (b"katago text network fixture\n" * 70000)
        self.compressed = gzip.compress(self.payload, mtime=0)
        self.sha = hashlib.sha256(self.compressed).hexdigest()

    def test_download_verifies_and_atomically_installs(self):
        out = self.root / "model.txt.gz"
        with patch.object(module, "MODEL_BYTES", len(self.compressed)), \
             patch.object(module, "MODEL_SHA256", self.sha), \
             patch.object(module.urllib.request, "urlopen", return_value=FakeResponse(self.compressed)):
            size, sha = module.download("https://example.invalid/model.txt.gz", out)
        self.assertEqual(size, len(self.compressed))
        self.assertEqual(sha, self.sha)
        self.assertEqual(out.read_bytes(), self.compressed)
        self.assertEqual(__import__("json").loads(out.with_name(out.name + ".source.json").read_text())["source_url"], "https://example.invalid/model.txt.gz")
        self.assertFalse(list(self.root.glob("*.part")))

    def test_corrupt_download_is_not_installed(self):
        out = self.root / "model.txt.gz"
        broken = self.compressed[:-8]
        with patch.object(module, "MODEL_BYTES", len(broken)), \
             patch.object(module, "MODEL_SHA256", hashlib.sha256(broken).hexdigest()), \
             patch.object(module.urllib.request, "urlopen", return_value=FakeResponse(broken)):
            with self.assertRaisesRegex(RuntimeError, r"all 1 model source\(s\) failed"):
                module.download("https://example.invalid/model.txt.gz", out)
        self.assertFalse(out.exists())
        self.assertFalse(list(self.root.glob("*.part")))

    def test_wrong_digest_rejected(self):
        out = self.root / "model.txt.gz"
        out.write_bytes(self.compressed)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            module.validate(out, len(self.compressed), "0" * 64)


    def test_download_uses_fallback_mirror_after_primary_failure(self):
        out = self.root / "model.txt.gz"
        mirror = "https://mirror.example.invalid/model.txt.gz"
        def open_url(request, timeout):
            import urllib.error
            if request.full_url == "https://example.invalid/model.txt.gz":
                raise urllib.error.HTTPError(request.full_url, 503, "unavailable", {}, None)
            return FakeResponse(self.compressed)
        with patch.object(module, "MODEL_BYTES", len(self.compressed)), \
             patch.object(module, "MODEL_SHA256", self.sha), \
             patch.object(module.urllib.request, "urlopen", side_effect=open_url):
            module.download("https://example.invalid/model.txt.gz", out, retries=1, retry_delay=0, fallback_urls=[mirror])
        self.assertEqual(out.read_bytes(), self.compressed)
        note = __import__("json").loads(out.with_name(out.name + ".source.json").read_text())
        self.assertEqual(note["source_url"], mirror)

    def test_default_build_prefers_official_then_can_fall_back_to_immutable_mirror(self):
        out = self.root / "model.txt.gz"
        seen = []
        def open_url(request, timeout):
            seen.append(request.full_url)
            if request.full_url == module.MODEL_URL:
                raise __import__("urllib.error", fromlist=["HTTPError"]).HTTPError(request.full_url, 503, "official host unavailable", {}, None)
            return FakeResponse(self.compressed)
        with patch.object(module, "MODEL_BYTES", len(self.compressed)), \
             patch.object(module, "MODEL_SHA256", self.sha), \
             patch.object(module.urllib.request, "urlopen", side_effect=open_url):
            module.download(module.MODEL_URL, out, retries=1, retry_delay=0, fallback_urls=[module.MODEL_MIRROR_URL])
        self.assertEqual(seen, [module.MODEL_URL, module.MODEL_MIRROR_URL])
        self.assertEqual(out.read_bytes(), self.compressed)

    def test_binary_output_suffix_is_rejected(self):
        out = self.root / "model.bin.gz"
        with self.assertRaisesRegex(ValueError, r"must retain a \.txt\.gz suffix"):
            module.download("https://example.invalid/model.txt.gz", out)

if __name__ == "__main__":
    unittest.main(verbosity=2)
