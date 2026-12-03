# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations
import os
import shutil
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "vendor_onnxruntime_web.sh"
REQUIRED = (
    "ort.min.js",
    "ort-wasm-simd-threaded.jsep.mjs",
    "ort-wasm-simd-threaded.jsep.wasm",
)

def make_fixture(tmp_path: Path, missing: str | None = None):
    root = tmp_path / "project"
    (root / "tools").mkdir(parents=True)
    (root / "site-browser").mkdir()
    shutil.copy2(SCRIPT, root / "tools" / SCRIPT.name)
    (root / "tools" / SCRIPT.name).chmod(0o755)
    (root / "site-browser" / "config.js").write_text(
        'window.GO_BOARD_BROWSER_CONFIG = {\\n'
        '  onnxRuntimeVersion: "1.31.1",\\n'
        '  ortScriptUrl: "",\\n'
        '  wasmBaseUrl: "",\\n'
        '  ogsClientId: "preserve-me",\\n'
        '};\\n', encoding="utf-8"
    )
    old_vendor = root / "site-browser" / "vendor" / "onnxruntime-web"
    old_vendor.mkdir(parents=True)
    (old_vendor / "stale.bundle.js.map").write_text("old source map", encoding="utf-8")
    (old_vendor / "ort.webgpu.mjs").write_text("unused backend", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    npm = bin_dir / "npm"
    npm.write_text(
        "#!/usr/bin/env bash\\nset -euo pipefail\\n"
        "mkdir -p package/dist\\n"
        + "".join(
            f"printf '%s' 'fixture' > package/dist/{name}\\n"
            for name in REQUIRED if name != missing
        )
        + "printf '%s' 'MIT License fixture' > package/LICENSE\\n"
        "printf '%s' 'unused source map' > package/dist/ort.min.js.map\\n"
        "printf '%s' 'unused backend' > package/dist/ort.webgpu.mjs\\n"
        "tar -czf onnxruntime-web-1.31.1.tgz package\\n",
        encoding="utf-8",
    )
    npm.chmod(0o755)
    return root, bin_dir

def test_vendor_script_copies_assets_and_configures_local_urls(tmp_path):
    root, bin_dir = make_fixture(tmp_path)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")
    result = subprocess.run([str(root / "tools" / SCRIPT.name)], cwd=root, env=env,
                            text=True, capture_output=True, check=True, timeout=20)
    config = (root / "site-browser" / "config.js").read_text(encoding="utf-8")
    for name in REQUIRED:
        assert (root / "site-browser" / "vendor" / "onnxruntime-web" / name).is_file()
    assert (root / "site-browser" / "vendor" / "onnxruntime-web" / "LICENSE").is_file()
    vendor_dir = root / "site-browser" / "vendor" / "onnxruntime-web"
    assert sorted(path.name for path in vendor_dir.iterdir()) == sorted((*REQUIRED, "LICENSE"))
    assert not (vendor_dir / "stale.bundle.js.map").exists()
    assert not (vendor_dir / "ort.webgpu.mjs").exists()
    assert 'ortScriptUrl: "vendor/onnxruntime-web/ort.min.js"' in config
    assert 'wasmBaseUrl: "vendor/onnxruntime-web/"' in config
    assert 'ogsClientId: "preserve-me"' in config
    assert "Configured site-browser/config.js" in result.stdout

def test_vendor_script_fails_closed_if_jsep_assets_missing(tmp_path):
    root, bin_dir = make_fixture(tmp_path, missing="ort-wasm-simd-threaded.jsep.mjs")
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")
    result = subprocess.run([str(root / "tools" / SCRIPT.name)], cwd=root, env=env,
                            text=True, capture_output=True, timeout=20)
    assert result.returncode != 0
    assert "missing required asset: ort-wasm-simd-threaded.jsep.mjs" in result.stderr
    config = (root / "site-browser" / "config.js").read_text(encoding="utf-8")
    assert 'ortScriptUrl: ""' in config
    assert 'wasmBaseUrl: ""' in config
    old_vendor = root / "site-browser" / "vendor" / "onnxruntime-web"
    assert (old_vendor / "stale.bundle.js.map").read_text(encoding="utf-8") == "old source map"
    assert (old_vendor / "ort.webgpu.mjs").read_text(encoding="utf-8") == "unused backend"
