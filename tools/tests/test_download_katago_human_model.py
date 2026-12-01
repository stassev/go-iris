# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Offline regression tests for the optional Human SL model installer."""
from __future__ import annotations
import gzip
import hashlib
import importlib.util
import io
import pathlib
import tempfile
import unittest
from unittest.mock import patch

MODULE_PATH = pathlib.Path(__file__).resolve().parents[1] / "download_katago_human_model.py"
spec = importlib.util.spec_from_file_location("download_katago_human_model", MODULE_PATH)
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

class HumanModelDownloaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.payload = (b"human-policy-network-fixture\n" * 18000)
        self.compressed = gzip.compress(self.payload, mtime=0)
        self.sha = hashlib.sha256(self.compressed).hexdigest()

    def test_download_verifies_and_atomically_installs(self):
        out = self.root / "b18c384nbt-humanv0.bin.gz"
        with patch.object(module, "EXPECTED_BYTES", len(self.compressed)), \
             patch.object(module, "EXPECTED_SHA256", self.sha), \
             patch.object(module.urllib.request, "urlopen", return_value=FakeResponse(self.compressed)):
            module.download("https://example.invalid/human.bin.gz", out, retry_delay=0)
            module.verify(out, len(self.compressed), self.sha)
        self.assertEqual(out.stat().st_size, len(self.compressed))
        self.assertEqual(__import__("json").loads(out.with_name(out.name + ".source.json").read_text())["source_url"], "https://example.invalid/human.bin.gz")
        self.assertFalse(list(self.root.glob("*.part")))

    def test_existing_verified_model_is_reused_without_network(self):
        out = self.root / "b18c384nbt-humanv0.bin.gz"
        out.write_bytes(self.compressed)
        with patch.object(module, "EXPECTED_BYTES", len(self.compressed)), \
             patch.object(module, "EXPECTED_SHA256", self.sha), \
             patch.object(module.urllib.request, "urlopen", side_effect=AssertionError("must not download again")):
            module.download("https://example.invalid/human.bin.gz", out)
        self.assertEqual(out.read_bytes(), self.compressed)
        note = __import__("json").loads(out.with_name(out.name + ".source.json").read_text())
        self.assertIn("pre-existing verified", note["source_url"])

    def test_wrong_digest_is_rejected(self):
        path = self.root / "bad.bin.gz"
        path.write_bytes(self.compressed)
        with self.assertRaisesRegex(ValueError, "Human SL SHA-256 mismatch"):
            module.verify(path, len(self.compressed), "0" * 64)

    def test_truncated_gzip_is_rejected_even_with_matching_size_and_hash(self):
        path = self.root / "truncated.bin.gz"
        broken = self.compressed[:-8]
        path.write_bytes(broken)
        sha = hashlib.sha256(broken).hexdigest()
        with self.assertRaises((EOFError, OSError)):
            module.verify(path, len(broken), sha)

if __name__ == "__main__":
    unittest.main(verbosity=2)
