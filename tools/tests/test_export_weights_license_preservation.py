# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from export_checkpoints_onnx import ensure_weights_license_document  # noqa: E402


def test_export_preserves_existing_american_spelling_notice(tmp_path: Path) -> None:
    notice = tmp_path / "WEIGHTS-LICENSE.md"
    original = "# Author-maintained license notice\n\nKeep this exact text.\n"
    notice.write_text(original, encoding="utf-8")

    result = ensure_weights_license_document(tmp_path)

    assert result == notice
    assert notice.read_text(encoding="utf-8") == original
    assert not (tmp_path / "WEIGHTS-LICENCE.md").exists()


def test_export_preserves_existing_british_spelling_notice(tmp_path: Path) -> None:
    notice = tmp_path / "WEIGHTS-LICENCE.md"
    original = "# WEIGHTS-LICENCE: custom project terms\n\nDo not regenerate.\n"
    notice.write_text(original, encoding="utf-8")

    result = ensure_weights_license_document(tmp_path)

    assert result == notice
    assert notice.read_text(encoding="utf-8") == original
    # A British-spelled user notice is sufficient; don't create a conflicting
    # American-spelled default beside it.
    assert not (tmp_path / "WEIGHTS-LICENSE.md").exists()


def test_export_creates_default_notice_only_when_missing(tmp_path: Path) -> None:
    result = ensure_weights_license_document(tmp_path)

    assert result.name == "WEIGHTS-LICENSE.md"
    content = result.read_text(encoding="utf-8")
    assert "GPL-3.0-or-later" in content
    assert "Copyright (C) 2026 Svetlin Tassev" in content


def test_repeated_export_does_not_replace_default_or_custom_notice(tmp_path: Path) -> None:
    first = ensure_weights_license_document(tmp_path)
    first.write_text("# Locally edited after first export\n", encoding="utf-8")

    second = ensure_weights_license_document(tmp_path)

    assert second == first
    assert first.read_text(encoding="utf-8") == "# Locally edited after first export\n"
