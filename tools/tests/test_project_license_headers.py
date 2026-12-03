# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Enforce per-file licensing for all comment-capable original project files."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OWNER = "Copyright (C) 2026 Svetlin Tassev"
SPDX = "SPDX-License-Identifier: GPL-3.0-or-later"
COMMENTABLE_SUFFIXES = {".md", ".py", ".mjs", ".js", ".sh", ".html", ".css", ".txt", ".svg"}
THIRD_PARTY_VENDOR_ROOTS = {"site-browser/vendor/onnxruntime-web"}
THIRD_PARTY_LICENSE_TEXTS = {
    "site-browser/models/HUMAN-SL-NETWORK-LICENSE.txt",
    "site-play/TF3-NETWORK-LICENSE.txt",
    "site-play/ZHIZI-NETWORK-LICENSE.txt",
}
COMMENTABLE_CONFIGS = {
    ".env.example",
    ".gitignore",
    "requirements.txt",
    "requirements-browser-export.txt",
    "requirements-browser-tests.txt",
    "_headers",
    "site-browser/_headers",
    "site-play/_headers",
}


def test_every_commentable_project_file_has_author_and_gpl_or_later_header() -> None:
    checked: list[str] = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or any(part in {"build-logs", "__pycache__", ".pytest_cache", ".venv", "node_modules", ".git"} for part in path.parts):
            continue
        relative = path.relative_to(ROOT).as_posix()
        if relative in THIRD_PARTY_LICENSE_TEXTS or any(
            relative.startswith(f"{root}/") for root in THIRD_PARTY_VENDOR_ROOTS
        ):
            continue
        if path.suffix.lower() not in COMMENTABLE_SUFFIXES and relative not in COMMENTABLE_CONFIGS:
            continue
        lines = path.read_text(encoding="utf-8").splitlines()[:12]
        header = "\n".join(lines)
        assert OWNER in header, f"missing project copyright header: {relative}"
        assert SPDX in header, f"missing GPL-3.0-or-later SPDX header: {relative}"
        checked.append(relative)
    assert len(checked) >= 245, f"license audit unexpectedly covered only {len(checked)} project files"


def test_non_commentable_project_assets_have_adjacent_license_coverage() -> None:
    copyright_scope = (ROOT / "COPYRIGHT.md").read_text(encoding="utf-8")
    audio_license = (ROOT / "site-play/audio/LICENSE.txt").read_text(encoding="utf-8")
    assert SPDX in copyright_scope
    assert "binary audio" in copyright_scope
    assert SPDX in audio_license
    assert OWNER in audio_license
    assert "GPL-3.0-or-later" in audio_license


def test_third_party_license_files_remain_separate_from_project_relicensing() -> None:
    notices = (ROOT / "THIRD-PARTY-NOTICES.md").read_text(encoding="utf-8")
    assert "not replaced by the project's GPL license" in notices
    assert "ONNX Runtime Web" in notices and "MIT" in notices
    assert (ROOT / "site-browser/models/HUMAN-SL-NETWORK-LICENSE.txt").is_file()
    assert (ROOT / "site-play/TF3-NETWORK-LICENSE.txt").is_file()
    assert (ROOT / "site-play/ZHIZI-NETWORK-LICENSE.txt").is_file()
    assert (ROOT / "site-browser/LICENSE").is_file()
    onnx_license = ROOT / "site-browser/vendor/onnxruntime-web/LICENSE"
    assert onnx_license.is_file()
    onnx_license_text = onnx_license.read_text(encoding="utf-8")
    assert "MIT License" in onnx_license_text
    assert "Copyright (c) Microsoft Corporation" in onnx_license_text
    for relative in THIRD_PARTY_LICENSE_TEXTS:
        third_party_text = (ROOT / relative).read_text(encoding="utf-8")
        assert SPDX not in third_party_text.splitlines()[:12], f"project GPL header must not be imposed on third-party license: {relative}"
