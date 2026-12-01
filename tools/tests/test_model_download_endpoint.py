# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
PHP_ENDPOINT = ROOT / "site-play" / "model-download.php"
APP_SOURCE = ROOT / "site-play" / "app.mjs"
EXPECTED_IDS = {
    "b6c96", "b10c128", "humanSL", "tf3b11c768",
    "b18c384nbt", "b20c256", "b28c512nbt", "b40c768nbt",
}


@unittest.skipUnless(shutil.which("php"), "PHP CLI is needed to validate the hosted download endpoint")
class HostedModelEndpointTests(unittest.TestCase):
    def catalog(self) -> dict:
        result = subprocess.run(
            ["php", "-r", f'require {json.dumps(str(PHP_ENDPOINT))}; echo json_encode(gobf_model_download_catalog());'],
            check=True, text=True, capture_output=True, timeout=10,
        )
        return json.loads(result.stdout)

    def test_php_endpoint_parses_and_catalog_covers_every_builtin_network(self) -> None:
        result = subprocess.run(["php", "-l", str(PHP_ENDPOINT)], text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        catalog = self.catalog()
        self.assertEqual(set(catalog), EXPECTED_IDS)
        app = APP_SOURCE.read_text(encoding="utf-8")
        for model_id in EXPECTED_IDS:
            self.assertIn(f"{model_id}:", app, f"{model_id} must also exist in the browser catalog")

    def test_sources_are_fixed_https_urls_and_limits_are_present(self) -> None:
        catalog = self.catalog()
        allowed_hosts = {"media.katagotraining.org", "huggingface.co", "github.com"}
        for model_id, spec in catalog.items():
            self.assertTrue(spec["sources"], model_id)
            self.assertGreater(spec["max_bytes"], 0, model_id)
            self.assertTrue(spec["filename"].endswith(".gz"), model_id)
            for source in spec["sources"]:
                self.assertTrue(source["url"].startswith("https://"), (model_id, source))
                host = source["url"].split("/", 3)[2].split(":", 1)[0]
                self.assertIn(host, allowed_hosts, (model_id, host))
        for model_id in EXPECTED_IDS - {"b6c96", "b10c128", "humanSL", "b18c384nbt"}:
            self.assertGreater(catalog[model_id]["min_decompressed_bytes"], 0, model_id)
            self.assertGreater(catalog[model_id]["max_decompressed_bytes"], 0, model_id)

    def test_pinned_network_fingerprints_match_the_browser_catalog(self) -> None:
        catalog = self.catalog()
        app = APP_SOURCE.read_text(encoding="utf-8")
        pinned = {
            "b6c96": ("4_967_720", "48d6754de3c4754f95bf6a5ca40957a49e5e915aaaeede133a17b9ccf8fa5fcb"),
            "b10c128": ("14_466_254", "3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4"),
            "humanSL": ("99_066_230", "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5"),
            "b18c384nbt": ("97_898_094", "9d7a6afed8ff5b74894727e156f04f0cd36060a24824892008fbb6e0cba51f1d"),
        }
        for model_id, (bytes_literal, sha) in pinned.items():
            self.assertEqual(catalog[model_id]["sha256"], sha)
            self.assertEqual(catalog[model_id]["bytes"], int(bytes_literal.replace("_", "")))
            self.assertIn(sha, app)


if __name__ == "__main__":
    unittest.main()
