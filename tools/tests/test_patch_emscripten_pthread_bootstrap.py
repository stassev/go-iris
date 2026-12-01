# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
PATCHER = ROOT / "tools" / "patch_emscripten_pthread_bootstrap.py"
OLD = 'var pthreadMainJs=_scriptName;worker=new Worker(pthreadMainJs,{workerData:"em-pthread",name:"em-pthread"});'
NEW = 'var pthreadMainJs=Module["pthreadMainScriptUrlOrBlob"]||_scriptName;worker=new Worker(pthreadMainJs,{workerData:"em-pthread",name:"em-pthread"});'


def test_generated_emscripten_allocator_uses_explicit_module_url(tmp_path: pathlib.Path) -> None:
    module = tmp_path / "kataeval-mt.js"
    module.write_text(f"prefix;{OLD};suffix", encoding="utf-8")
    subprocess.run([sys.executable, str(PATCHER), str(module)], check=True, capture_output=True, text=True)
    patched = module.read_text(encoding="utf-8")
    assert patched == f"prefix;{NEW};suffix"
    # Build tooling may be re-entered after an interrupted packaging step.
    subprocess.run([sys.executable, str(PATCHER), str(module)], check=True, capture_output=True, text=True)
    assert module.read_text(encoding="utf-8") == f"prefix;{NEW};suffix"


def test_generated_emscripten_allocator_drift_fails_closed(tmp_path: pathlib.Path) -> None:
    module = tmp_path / "kataeval-mt.js"
    module.write_text("var pthreadMainJs=someOtherValue;", encoding="utf-8")
    result = subprocess.run([sys.executable, str(PATCHER), str(module)], capture_output=True, text=True)
    assert result.returncode != 0
    assert "generated Emscripten runtime changed" in result.stderr


def test_patcher_requires_one_allocator_anchor(tmp_path: pathlib.Path) -> None:
    module = tmp_path / "kataeval-mt.js"
    module.write_text(OLD + OLD, encoding="utf-8")
    result = subprocess.run([sys.executable, str(PATCHER), str(module)], capture_output=True, text=True)
    assert result.returncode != 0
    assert "found old=2" in result.stderr
