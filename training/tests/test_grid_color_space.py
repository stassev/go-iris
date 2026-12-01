# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

TRAINING = Path(__file__).resolve().parents[1]
PROJECT = TRAINING.parent
sys.path.insert(0, str(TRAINING))

from go_vision.color import convert_input_color  # noqa: E402
from grid_vision_19_34_3.data import GridDataset  # noqa: E402
import grid_vision_19_34_3.data as grid_data  # noqa: E402
from train_grid_detector import parse_args, validate_checkpoint_color_space  # noqa: E402


def _make_dataset_root(root: Path) -> np.ndarray:
    split = root / "size-9" / "train"
    (split / "grid_images").mkdir(parents=True)
    (split / "meta").mkdir(parents=True)
    yy, xx = np.mgrid[0:512, 0:512]
    rgb = np.stack(((xx % 256), (yy % 256), ((xx + yy) % 256)), axis=-1).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(split / "grid_images" / "board_000000.png")
    axis = np.linspace(40, 472, 9, dtype=np.float32)
    points = np.stack(np.meshgrid(axis, axis), axis=-1)
    meta = {
        "board_size": 9,
        "grid_points_distorted_px": points.tolist(),
        "grid_roi_mode": "full-frame",
        "grid_image_has_outside_roi_blur": False,
        "grid_image_has_preapplied_roi": False,
        "grid_image_is_full_frame_source": True,
    }
    (split / "meta" / "board_000000.json").write_text(json.dumps(meta), encoding="utf-8")
    return rgb


def test_grid_dataset_defaults_to_unchanged_rgb(tmp_path):
    raw = _make_dataset_root(tmp_path / "prepared")
    ds = GridDataset(tmp_path / "prepared", "train", augment=False)
    image, *_ = ds[0]
    expected = torch.from_numpy(raw.astype(np.float32) / 255.0).permute(2, 0, 1)
    torch.testing.assert_close(image, expected, rtol=0, atol=0)


def test_grid_dataset_lab_matches_shared_cielab_converter_and_preserves_targets(tmp_path):
    raw = _make_dataset_root(tmp_path / "prepared")
    rgb_ds = GridDataset(tmp_path / "prepared", "train", augment=False, color_space="rgb")
    lab_ds = GridDataset(tmp_path / "prepared", "train", augment=False, color_space="lab")
    rgb_item = rgb_ds[0]
    lab_item = lab_ds[0]

    rgb = torch.from_numpy(raw.astype(np.float32) / 255.0).permute(2, 0, 1)
    expected_lab = convert_input_color(rgb, "lab")
    torch.testing.assert_close(lab_item[0], expected_lab, rtol=1e-6, atol=1e-6)
    for index in range(1, 7):
        if isinstance(rgb_item[index], torch.Tensor):
            torch.testing.assert_close(lab_item[index], rgb_item[index], rtol=0, atol=0)
        else:
            assert lab_item[index] == rgb_item[index]
    assert lab_item[0].shape == rgb_item[0].shape == (3, 512, 512)
    assert not torch.allclose(lab_item[0], rgb_item[0])



def test_lab_training_reuses_rgb_roi_cache_without_color_specific_views(tmp_path, monkeypatch):
    raw = _make_dataset_root(tmp_path / "prepared")
    cache_root = tmp_path / "shared-roi-cache"
    calls = []

    def fake_get_or_create(image_path, points, board_size, scenario, cache_dir):
        calls.append((Path(cache_dir), scenario))
        return {
            "canvas": raw.copy(),
            "points_model": np.asarray(points, dtype=np.float32),
            "scenario": np.asarray(scenario),
        }, True

    monkeypatch.setattr(grid_data, "get_or_create_roi_view", fake_get_or_create)
    ds = GridDataset(
        tmp_path / "prepared", "train", augment=False, production_roi=True,
        roi_probability=1.0, fixed_roi_scenario="expand_03",
        roi_cache_dir=cache_root, color_space="lab",
    )
    image, *_ = ds[0]
    rgb = torch.from_numpy(raw.astype(np.float32) / 255.0).permute(2, 0, 1)
    torch.testing.assert_close(image, convert_input_color(rgb, "lab"), rtol=1e-6, atol=1e-6)
    assert len(calls) == 2  # once during prewarm, once for the sample read
    assert all(path == cache_root for path, _scenario in calls)
    assert all(scenario == "expand_03" for _path, scenario in calls)


def test_grid_dataset_rejects_unknown_color_space(tmp_path):
    _make_dataset_root(tmp_path / "prepared")
    with pytest.raises(ValueError, match="choose 'rgb' or 'lab'"):
        GridDataset(tmp_path / "prepared", "train", augment=False, color_space="hsv")


def test_checkpoint_color_space_guard_treats_legacy_checkpoints_as_rgb(tmp_path):
    validate_checkpoint_color_space({"epoch": 4}, "rgb", tmp_path / "legacy.pt")
    with pytest.raises(ValueError, match="is 'rgb'.*requests 'lab'"):
        validate_checkpoint_color_space({"epoch": 4}, "lab", tmp_path / "legacy.pt")
    validate_checkpoint_color_space({"input_color_space": "lab"}, "lab", tmp_path / "lab.pt")
    with pytest.raises(ValueError, match="is 'lab'.*requests 'rgb'"):
        validate_checkpoint_color_space({"input_color_space": "lab"}, "rgb", tmp_path / "lab.pt")


def test_grid_training_cli_exposes_color_space_without_changing_default(monkeypatch):
    result = subprocess.run(
        [sys.executable, str(TRAINING / "train_grid_detector.py"), "--help"],
        cwd=PROJECT, capture_output=True, text=True, check=True,
    )
    assert "--color-space {rgb,lab}" in result.stdout
    assert "Training/evaluation input representation" in result.stdout
    monkeypatch.setattr(sys, "argv", [str(TRAINING / "train_grid_detector.py")])
    assert parse_args().color_space == "rgb"
