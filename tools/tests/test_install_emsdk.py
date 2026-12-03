# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Regression test for emsdk_env.sh clearing caller-defined SDK path variables under Bash nounset."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

INSTALLER = Path(__file__).resolve().parents[1] / "install_emsdk.sh"


class InstallEmsdkTests(unittest.TestCase):
    def test_installer_survives_emsdk_env_clearing_both_root_variables(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sdk = root / "custom-emsdk"
            bindir = root / "bin"
            sdk.mkdir()
            bindir.mkdir()
            (sdk / "emsdk").write_text(
                "#!/usr/bin/env bash\ncase \"$1\" in install|activate) exit 0;; *) exit 3;; esac\n",
                encoding="utf-8",
            )
            (sdk / "emsdk_env.sh").write_text(
                "unset EMSDK_INSTALL_ROOT\nunset EMSDK_DIR\n"
                f"export PATH=\"{bindir}:$PATH\"\n",
                encoding="utf-8",
            )
            (bindir / "emcc").write_text(
                "#!/usr/bin/env bash\necho 'emcc (Emscripten gcc/clang-like replacement + linker emulating GNU ld) 6.0.13 (fixture)'\n",
                encoding="utf-8",
            )
            git = bindir / "git"
            git.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            for f in (sdk / "emsdk", bindir / "emcc", git):
                f.chmod(0o755)

            env = os.environ.copy()
            env["PATH"] = f"{bindir}:{env['PATH']}"
            env["EMSDK_DIR"] = str(sdk)
            env.pop("EMSDK_INSTALL_ROOT", None)
            result = subprocess.run(
                ["bash", str(INSTALLER)], env=env, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("[emsdk] Installing SDK version: 6.0.13", result.stdout)
            self.assertIn("[emsdk] Ready: emcc", result.stdout)
            self.assertIn(f"source '{sdk}/emsdk_env.sh'", result.stdout)
            self.assertNotIn("unbound variable", result.stdout)
            self.assertNotIn("Clearing existing environment variable", result.stdout)

    def test_explicit_stable_root_takes_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sdk = root / "sdk-stable"
            bindir = root / "bin"
            sdk.mkdir(); bindir.mkdir()
            (sdk / "emsdk").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            (sdk / "emsdk_env.sh").write_text("unset EMSDK_INSTALL_ROOT\nunset EMSDK_DIR\n", encoding="utf-8")
            (bindir / "emcc").write_text(
                "#!/usr/bin/env bash\necho 'emcc (Emscripten) 6.0.13 (fixture)'\n", encoding="utf-8"
            )
            (bindir / "git").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            for f in (sdk / "emsdk", bindir / "emcc", bindir / "git"):
                f.chmod(0o755)
            env = os.environ.copy()
            env["PATH"] = f"{bindir}:{env['PATH']}"
            env["EMSDK_DIR"] = str(root / "wrong")
            env["EMSDK_INSTALL_ROOT"] = str(sdk)
            result = subprocess.run(
                ["bash", str(INSTALLER)], env=env, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn(f"source '{sdk}/emsdk_env.sh'", result.stdout)


if __name__ == "__main__":
    unittest.main()
