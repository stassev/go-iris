# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1].parent / "tools" / "setup_browser_katago.sh"


class SetupLauncherTests(unittest.TestCase):
    def make_project(self, temp: Path, *, installer_rc: int = 0, builder_rc: int = 0,
                     omit_output: str | None = None, emcc_version: str = "6.0.13") -> tuple[Path, Path]:
        root = temp / "project"
        tools = root / "tools"
        tools.mkdir(parents=True)
        shutil.copy2(SOURCE, tools / "setup_browser_katago.sh")
        helper = SOURCE.with_name("preserve_site_browser_weights_licence.sh")
        shutil.copy2(helper, tools / helper.name)
        (root / "site-browser" / "engine").mkdir(parents=True)
        (tools / "install_emsdk.sh").write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "mkdir -p \"$EMSDK_DIR/bin\"\n"
            "cat > \"$EMSDK_DIR/emsdk_env.sh\" <<'ENV'\n"
            f"unset EMSDK_INSTALL_ROOT\nunset EMSDK_DIR\nunset EMSDK_VERSION\nexport PATH=\"{root / 'fake-emsdk' / 'bin'}:$PATH\"\n"
            "ENV\n"
            "cat > \"$EMSDK_DIR/bin/emcc\" <<'EMCC'\n"
            "#!/usr/bin/env bash\n"
            f"echo 'emcc (Emscripten) {emcc_version} (test fixture)'\n"
            "EMCC\n"
            "chmod +x \"$EMSDK_DIR/bin/emcc\"\n"
            f"exit {installer_rc}\n",
            encoding="utf-8",
        )
        (tools / "build_browser_katago.sh").write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "printf '%s\\n' \"$*\" > \"$PROJECT_ROOT/builder-args.txt\"\n"
            "printf '%s\\n' \"${EMSDK_INSTALL_ROOT:-missing}\" > \"$PROJECT_ROOT/builder-emsdk-root.txt\"\n"
            "printf '%s\\n' \"${EMSDK_VERSION:-missing}\" > \"$PROJECT_ROOT/builder-emsdk-version.txt\"\n"
            "mkdir -p \"$PROJECT_ROOT/site-browser/engine\"\n"
            "for f in engine-assets.json kata-worker.js kataeval-mt.js kataeval-mt.wasm model-b10c128.txt.gz b18c384nbt-humanv0.bin.gz SOURCE-COMMIT.txt UPSTREAM-LICENSE.txt NETWORK-LICENSE-CC0.txt HUMAN-SL-NETWORK-LICENSE.txt; do\n"
            f"  [[ \"$f\" == \"{omit_output or '__none__'}\" ]] && continue\n"
            "  printf 'fixture\\n' > \"$PROJECT_ROOT/site-browser/engine/$f\"\n"
            "done\n"
            "mkdir -p \"$PROJECT_ROOT/site-play/engine\"\n"
            "cp \"$PROJECT_ROOT/site-browser/engine/engine-assets.json\" \"$PROJECT_ROOT/site-play/engine/engine-assets.json\"\n"
            f"exit {builder_rc}\n",
            encoding="utf-8",
        )
        os.chmod(tools / "install_emsdk.sh", 0o755)
        os.chmod(tools / "build_browser_katago.sh", 0o755)
        return root, tools / "setup_browser_katago.sh"

    def run_setup(self, root: Path, script: Path, *args: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["EMSDK_DIR"] = str(root / "fake-emsdk")
        env["PROJECT_ROOT"] = str(root)
        env.update(extra_env or {})
        return subprocess.run(
            ["bash", str(script), *args], cwd=root, env=env,
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=20,
        )

    def test_successful_setup_runs_builder_and_checks_all_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root, script = self.make_project(Path(td))
            result = self.run_setup(root, script, "--fixture-arg")
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("[setup] 2/4: handing off to full KataGo builder", result.stdout)
            self.assertIn("[setup] 4/4: complete", result.stdout)
            self.assertEqual((root / "builder-args.txt").read_text().strip(), "--fixture-arg")
            self.assertEqual((root / "builder-emsdk-root.txt").read_text().strip(), str(root / "fake-emsdk"))
            self.assertEqual((root / "builder-emsdk-version.txt").read_text().strip(), "6.0.13")
            self.assertTrue((root / "site-browser/engine/engine-assets.json").is_file())

    def test_builder_failure_is_not_reported_as_emsdk_success(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root, script = self.make_project(Path(td), builder_rc=17)
            result = self.run_setup(root, script)
            self.assertEqual(result.returncode, 17, result.stdout)
            self.assertIn("stage 'building and testing Browser KataGo' failed", result.stdout)
            self.assertNotIn("complete. Browser KataGo assets are installed", result.stdout)

    def test_installer_failure_prevents_builder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root, script = self.make_project(Path(td), installer_rc=19)
            result = self.run_setup(root, script)
            self.assertEqual(result.returncode, 19, result.stdout)
            self.assertIn("stage 'installing Emscripten SDK' failed", result.stdout)
            self.assertFalse((root / "builder-args.txt").exists())

    def test_missing_generated_output_is_fatal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root, script = self.make_project(Path(td), omit_output="kataeval-mt.wasm")
            result = self.run_setup(root, script)
            self.assertEqual(result.returncode, 2, result.stdout)
            self.assertIn("builder returned but required output is missing/empty", result.stdout)
            self.assertNotIn("complete. Browser KataGo assets are installed", result.stdout)

    def test_setup_rejects_sdk_version_mismatch_before_build(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root, script = self.make_project(Path(td))
            result = self.run_setup(root, script, extra_env={"EMSDK_VERSION": "6.0.14"})
            self.assertEqual(result.returncode, 2, result.stdout)
            self.assertIn("validated with Emscripten 6.0.14", result.stdout)
            self.assertFalse((root / "builder-args.txt").exists())

    def test_explicit_sdk_version_override_survives_environment_activation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root, script = self.make_project(Path(td), emcc_version="6.0.14")
            result = self.run_setup(root, script, extra_env={"EMSDK_VERSION": "6.0.14"})
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertEqual((root / "builder-emsdk-version.txt").read_text().strip(), "6.0.14")

    def test_default_source_and_sdk_revisions_are_immutable_pins(self) -> None:
        project = Path(__file__).resolve().parents[1].parent
        builder = (project / "tools" / "build_browser_katago.sh").read_text(encoding="utf-8")
        installer = (project / "tools" / "install_emsdk.sh").read_text(encoding="utf-8")
        self.assertIn("KATAGO_WEBGPU_REF:-d5ad1c0423dba989c60a2f06b1848e7eec2b5941", builder)
        self.assertIn('EMSDK_VERSION="${EMSDK_VERSION:-6.0.13}"', installer)


if __name__ == "__main__":
    unittest.main()
