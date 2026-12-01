# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_training_cli_exposes_only_19343():
    result = subprocess.run(
        [sys.executable, str(ROOT / "run_all_training.py"), "--help"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert "19.34.3" in result.stdout
    assert "19.35.4" not in result.stdout
    assert "23.0.1" not in result.stdout
    assert "--phase-loss-weight" not in result.stdout


def test_trainer_does_not_offer_phase_loss_toggle():
    result = subprocess.run(
        [sys.executable, str(ROOT / "train_grid_detector.py"), "--help"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert "--phase-loss-weight" not in result.stdout


def test_19_34_3_launcher_locks_pipeline_label():
    launcher = (ROOT / "run_19_34_3.sh").read_text(encoding="utf-8")
    assert "--pipeline-label 19.34.3" in launcher
    assert "--phase-loss-weight" not in launcher



def test_new_roi_cache_view_contains_only_training_inputs(tmp_path):
    script = r"""
import sys
from pathlib import Path
import cv2
import numpy as np
from grid_vision_19_34_3.roi_training_cache import get_or_create_roi_view

root = Path(sys.argv[1])
image = np.full((512, 512, 3), 185, dtype=np.uint8)
xs = np.linspace(82, 430, 9)
ys = np.linspace(82, 430, 9)
for x in xs:
    cv2.line(image, (int(x), 80), (int(x), 432), (80, 65, 45), 2)
for y in ys:
    cv2.line(image, (80, int(y)), (432, int(y)), (80, 65, 45), 2)
image_path = root / "board.png"
assert cv2.imwrite(str(image_path), image)
points = np.stack(np.meshgrid(xs, ys), axis=-1).astype(np.float32)
view, hit = get_or_create_roi_view(image_path, points, 9, "asymmetric", root / "cache")
assert hit is False
assert view["canvas"].shape == (512, 512, 3)
assert view["points_model"].shape == (9, 9, 2)
assert not any(k.startswith("phase_") or k.startswith("camera_phase") for k in view)
reused, hit = get_or_create_roi_view(image_path, points, 9, "asymmetric", root / "cache")
assert hit is True
np.testing.assert_array_equal(reused["canvas"], view["canvas"])
np.testing.assert_array_equal(reused["points_model"], view["points_model"])
"""
    training_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=training_root, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
