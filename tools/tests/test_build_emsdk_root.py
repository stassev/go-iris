# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""The main builder must retain the SDK path after emsdk_env.sh clears caller-defined root variables."""
from __future__ import annotations
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
BUILDER = ROOT / "tools" / "build_browser_katago.sh"


class BuildEmsdkRootTests(unittest.TestCase):
    def test_builder_reports_stable_custom_path_after_env_clears_both_root_variables(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sdk = Path(td) / "emsdk-custom"
            sdk.mkdir()
            (sdk / "emsdk_env.sh").write_text(
                "unset EMSDK_INSTALL_ROOT\nunset EMSDK_DIR\nPATH=/nonexistent\nexport PATH\n", encoding="utf-8"
            )
            env = os.environ.copy()
            env["EMSDK_INSTALL_ROOT"] = str(sdk)
            env["EMSDK_DIR"] = str(Path(td) / "wrong-legacy-path")
            result = subprocess.run(
                ["bash", str(BUILDER)], cwd=ROOT, env=env, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=20,
            )
            self.assertEqual(result.returncode, 2, result.stdout)
            self.assertIn(f"emcc unavailable after sourcing {sdk}/emsdk_env.sh", result.stdout)
            self.assertNotIn("unbound variable", result.stdout)


if __name__ == "__main__":
    unittest.main()
