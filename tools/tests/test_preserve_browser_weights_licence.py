# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "tools" / "preserve_site_browser_weights_licence.sh"


def run_shell(root: Path, body: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["ROOT"] = str(root)
    return subprocess.run(
        ["bash", "-c", f'source "{HELPER}"\n{body}'],
        env=env,
        text=True,
        capture_output=True,
        check=check,
    )


def test_existing_british_and_american_notices_are_restored(tmp_path: Path) -> None:
    model_dir = tmp_path / "site-browser" / "models"
    model_dir.mkdir(parents=True)
    british = model_dir / "WEIGHTS-LICENCE.md"
    american = model_dir / "WEIGHTS-LICENSE.md"
    british.write_bytes(b"author's exact British-spelled notice\r\n")
    american.write_bytes(b"author's exact American-spelled notice\n")

    run_shell(
        tmp_path,
        'printf "replacement" > "$ROOT/site-browser/models/WEIGHTS-LICENCE.md"\n'
        'printf "replacement" > "$ROOT/site-browser/models/WEIGHTS-LICENSE.md"\n'
        'rm -f "$ROOT/site-browser/models/WEIGHTS-LICENSE.md"\n',
    )

    assert british.read_bytes() == b"author's exact British-spelled notice\r\n"
    assert american.read_bytes() == b"author's exact American-spelled notice\n"


def test_symlinked_notice_and_its_target_are_preserved(tmp_path: Path) -> None:
    model_dir = tmp_path / "site-browser" / "models"
    model_dir.mkdir(parents=True)
    custom_target = tmp_path / "models" / "project-weights-licence.md"
    custom_target.parent.mkdir(parents=True)
    custom_target.write_text("original symlink target\n", encoding="utf-8")
    notice = model_dir / "WEIGHTS-LICENCE.md"
    notice.symlink_to("../../models/project-weights-licence.md")

    run_shell(
        tmp_path,
        'printf "overwritten through symlink" > "$ROOT/site-browser/models/WEIGHTS-LICENCE.md"\n'
        'rm -f "$ROOT/site-browser/models/WEIGHTS-LICENCE.md"\n'
        'printf "replacement regular file" > "$ROOT/site-browser/models/WEIGHTS-LICENCE.md"\n',
    )

    assert notice.is_symlink()
    assert notice.readlink().as_posix() == "../../models/project-weights-licence.md"
    assert custom_target.read_text(encoding="utf-8") == "original symlink target\n"


def test_default_notice_is_not_removed_when_no_notice_existed(tmp_path: Path) -> None:
    model_dir = tmp_path / "site-browser" / "models"
    model_dir.mkdir(parents=True)
    run_shell(
        tmp_path,
        'printf "generated default" > "$ROOT/site-browser/models/WEIGHTS-LICENSE.md"\n',
    )
    assert (model_dir / "WEIGHTS-LICENSE.md").read_text(encoding="utf-8") == "generated default"


def test_build_and_setup_scripts_source_the_preservation_guard() -> None:
    for relative in (
        "tools/build_browser_models.sh",
        "tools/setup_browser_katago.sh",
        "tools/build_browser_katago.sh",
    ):
        source = (ROOT / relative).read_text(encoding="utf-8")
        assert 'source "$ROOT/tools/preserve_site_browser_weights_licence.sh"' in source


def test_checkpoint_installer_does_not_replace_existing_notice(tmp_path: Path) -> None:
    # Install a tiny isolated project layout so this tests the shipped installer,
    # not merely a string match in the script.
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir()
    shutil.copy2(ROOT / "tools" / "install_checkpoints.sh", tools_dir / "install_checkpoints.sh")
    (tmp_path / "LICENSE").write_text("license\n", encoding="utf-8")
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    notice = models_dir / "WEIGHTS-LICENSE.md"
    notice.write_text("user-maintained notice\n", encoding="utf-8")
    checkpoints = []
    for index in range(4):
        checkpoint = tmp_path / f"checkpoint-{index}.pt"
        checkpoint.write_bytes(f"checkpoint-{index}".encode())
        checkpoints.append(str(checkpoint))

    subprocess.run(["bash", str(tools_dir / "install_checkpoints.sh"), *checkpoints], check=True, capture_output=True, text=True)
    assert notice.read_text(encoding="utf-8") == "user-maintained notice\n"


def test_notice_is_restored_when_build_exits_with_failure(tmp_path: Path) -> None:
    model_dir = tmp_path / "site-browser" / "models"
    model_dir.mkdir(parents=True)
    notice = model_dir / "WEIGHTS-LICENCE.md"
    notice.write_bytes(b"keep this exact text\n")
    result = run_shell(
        tmp_path,
        'printf "replacement" > "$ROOT/site-browser/models/WEIGHTS-LICENCE.md"\n'
        'exit 23\n',
        check=False,
    )
    assert result.returncode == 23
    assert notice.read_bytes() == b"keep this exact text\n"


def test_notice_is_restored_after_emsdk_clears_path(tmp_path: Path) -> None:
    model_dir = tmp_path / "site-browser" / "models"
    model_dir.mkdir(parents=True)
    notice = model_dir / "WEIGHTS-LICENCE.md"
    notice.write_text("custom before emsdk\n", encoding="utf-8")
    result = run_shell(
        tmp_path,
        'PATH=/nonexistent\n'
        'printf "changed while PATH is empty" > "$ROOT/site-browser/models/WEIGHTS-LICENCE.md"\n',
        check=True,
    )
    assert result.returncode == 0
    assert notice.read_text(encoding="utf-8") == "custom before emsdk\n"
