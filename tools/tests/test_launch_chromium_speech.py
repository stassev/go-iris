# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Verify the optional Linux Chromium SODA workaround launcher."""
from pathlib import Path
import os
import stat
import subprocess

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "launch_chromium_speech.sh"


def test_launcher_is_executable():
    assert SCRIPT.stat().st_mode & stat.S_IXUSR


def test_launcher_uses_dedicated_profile_and_disables_on_device_web_speech(tmp_path):
    fake = tmp_path / "chromium-fake"
    capture = tmp_path / "captured-args.txt"
    fake.write_text(
        "#!/bin/sh\n"
        "printf '%s\\n' \"$@\" > \"$CAPTURE_ARGS\"\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    profile = tmp_path / "profile"
    env = os.environ.copy()
    env.update({
        "CHROMIUM_BIN": str(fake),
        "GBF_CHROMIUM_PROFILE": str(profile),
        "CAPTURE_ARGS": str(capture),
    })
    result = subprocess.run(
        ["bash", str(SCRIPT), "https://example.invalid/go/"],
        env=env, text=True, capture_output=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    args = capture.read_text(encoding="utf-8").splitlines()
    assert "--disable-features=OnDeviceWebSpeech" in args
    assert f"--user-data-dir={profile}" in args
    assert "https://example.invalid/go/" in args
    assert profile.is_dir()
    assert profile.stat().st_mode & 0o777 == 0o700, "the dedicated browser profile is private to the user"


def test_launcher_rejects_non_http_url(tmp_path):
    fake = tmp_path / "chromium-fake"
    fake.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake.chmod(0o755)
    env = os.environ.copy()
    env["CHROMIUM_BIN"] = str(fake)
    result = subprocess.run(
        ["bash", str(SCRIPT), "file:///tmp/index.html"],
        env=env, text=True, capture_output=True, check=False,
    )
    assert result.returncode == 2
    assert "URL must start with http:// or https://" in result.stderr
