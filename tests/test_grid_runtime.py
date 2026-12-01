# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import importlib


def test_production_grid_inference_imports_without_training_modules():
    module = importlib.import_module("grid_vision_19_34_3.inference")
    assert module.SIZE_OPTIONS == (9, 13, 19)
    assert module.RECTIFIED_SIZE == 512


def test_prediction_cli_exposes_only_the_19343_grid_pipeline():
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "predict_image.py"), "--help"],
        cwd=root, capture_output=True, text=True, check=True,
    )
    assert "--grid-pipeline {19.34.3}" in result.stdout
    assert "--white-balance-temperature" in result.stdout
    assert "default 5500" in result.stdout
    assert "0 disables correction" in result.stdout


def test_grid_input_tensor_converts_rgb_to_training_lab_without_mutating_preview():
    import numpy as np
    import torch
    from go_vision.color import convert_input_color
    from grid_vision_19_34_3.inference import grid_input_tensor_from_rgb

    rgb = np.asarray([
        [[0, 0, 0], [255, 255, 255], [255, 0, 0]],
        [[0, 255, 0], [0, 0, 255], [128, 96, 64]],
    ], dtype=np.uint8)
    original = rgb.copy()
    rgb_tensor = grid_input_tensor_from_rgb(rgb, "rgb")
    lab_tensor = grid_input_tensor_from_rgb(rgb, "lab")
    expected = convert_input_color(
        torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0), "lab")
    torch.testing.assert_close(lab_tensor, expected, rtol=0, atol=1e-7)
    assert rgb_tensor.shape == lab_tensor.shape == (1, 3, 2, 3)
    assert not torch.allclose(rgb_tensor, lab_tensor)
    np.testing.assert_array_equal(rgb, original)  # preview source stays RGB


def test_grid_checkpoint_color_space_defaults_legacy_to_rgb_and_rejects_unknown():
    import pytest
    from grid_vision_19_34_3.inference import checkpoint_grid_color_space

    assert checkpoint_grid_color_space({}) == "rgb"
    assert checkpoint_grid_color_space({"input_color_space": "lab"}) == "lab"
    with pytest.raises(ValueError, match="Unsupported grid checkpoint"):
        checkpoint_grid_color_space({"input_color_space": "hsv"})


def test_predict_candidates_feeds_lab_tensor_but_returns_rgb_canvases(monkeypatch):
    import numpy as np
    import torch
    import grid_vision_19_34_3.inference as inference

    captured = {}

    class CaptureModel:
        def eval(self):
            return self

        def __call__(self, tensor):
            captured["tensor"] = tensor.detach().clone()
            return (
                torch.zeros((1, 1, 256, 256), dtype=torch.float32),
                torch.zeros((1, 1, 256, 256), dtype=torch.float32),
                torch.zeros((1, 1, 256, 256), dtype=torch.float32),
                torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32),
            )

    monkeypatch.setattr(
        inference, "_extract_heatmap_peaks",
        lambda *args, **kwargs: (np.zeros((0, 2), np.float32), np.zeros((0,), np.float32), {}),
    )
    monkeypatch.setattr(inference, "decode_heatmap_global_lattice", lambda *args, **kwargs: ([], {}))
    rgb = np.zeros((40, 60, 3), dtype=np.uint8)
    rgb[..., 0] = np.arange(60, dtype=np.uint8)[None, :] * 4
    rgb[..., 1] = np.arange(40, dtype=np.uint8)[:, None] * 5
    original = rgb.copy()
    result = inference._predict_candidates(rgb, CaptureModel(), input_color_space="lab")
    model_canvas = result[-1]
    expected = inference.grid_input_tensor_from_rgb(model_canvas, "lab")
    torch.testing.assert_close(captured["tensor"], expected, rtol=0, atol=0)
    assert model_canvas.dtype == np.uint8 and model_canvas.shape == (512, 512, 3)
    np.testing.assert_array_equal(rgb, original)
    assert result[1]["model_input_color_space"] == "lab"


def test_grid_diagnostic_reports_lab_model_input_but_returns_rgb_preview(monkeypatch):
    import numpy as np
    import grid_vision_19_34_3.inference as inference

    captured = {}
    rgb = np.zeros((512, 512, 3), dtype=np.uint8)
    rgb[..., 0] = 90
    rgb[..., 1] = 130
    rgb[..., 2] = 170
    model = object()
    monkeypatch.setattr(inference, "load_grid_checkpoint", lambda *a, **k: (model, {"input_color_space": "lab", "epoch": 87}))

    def fake_predict(image, received_model, **kwargs):
        captured.update(kwargs)
        assert received_model is model
        assert image is rgb
        transform = {"candidate_diagnostics": {}, "roi_polygon_canvas_xy": None}
        return rgb.copy(), transform, [], 9, 9, np.asarray([1.0, 0.0, 0.0]), np.zeros((256, 256), np.float32), rgb.copy()

    monkeypatch.setattr(inference, "_predict_candidates", fake_predict)
    overlay, heatmap, report = inference.diagnose_grid_rgb(rgb, "lab-checkpoint.pt")
    assert captured["input_color_space"] == "lab"
    np.testing.assert_array_equal(overlay, rgb)
    assert overlay.dtype == np.uint8 and overlay.shape == rgb.shape
    assert heatmap.shape == (256, 256, 3)
    assert report["grid_input_color_space"] == "lab"
    assert report["grid_input_preprocessing"].startswith("CIELAB D65/2")
