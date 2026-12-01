# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
import json
from pathlib import Path

import numpy as np
import pytest

from predict_image import (
    _load_manual_grid_anchors,
    _manual_grid_layout,
    manual_grid_calibration,
    _calibrate_with_optional_roi,
)
from grid_vision_19_34_3 import inference


def _synthetic_anchors(board_size=19):
    params = np.asarray([
        18.0, 2.5, 88.0,
        1.5, 18.5, 76.0,
        0.004, 0.003,
        0.035, -0.008, 0.0015, -0.001,
    ], dtype=np.float64)
    layout = _manual_grid_layout(board_size)
    xy = inference._distorted_project(
        params, np.asarray([[p["col"], p["row"]] for p in layout], dtype=np.float64))
    return [{**spec, "x": float(point[0]), "y": float(point[1])}
            for spec, point in zip(layout, xy)]


def test_manual_grid_fit_uses_twenty_controls_and_production_camera_model():
    anchors = _synthetic_anchors(19)
    image = np.full((512, 512, 3), 180, dtype=np.uint8)
    rectified, overlay, report = manual_grid_calibration(image, 19, anchors)
    assert rectified.shape == (512, 512, 3)
    assert overlay.shape == (512, 512, 3)
    assert report["calibration_mode"] == "manual-20-control"
    assert report["grid_fit_diagnostics"]["anchors_used"] == 20
    assert report["grid_fit_diagnostics"]["reprojection_rmse_px"] < 0.1
    assert np.asarray(report["fitted_grid_points_canvas_xy"]).shape == (19, 19, 2)
    assert abs(report["brown_conrady_distortion"]["k1"] - 0.035) < 0.01


def test_manual_grid_anchor_file_validates_count_and_bounds(tmp_path):
    anchors = _synthetic_anchors(9)
    path = tmp_path / "anchors.json"
    path.write_text(json.dumps([[p["x"], p["y"]] for p in anchors]))
    loaded = _load_manual_grid_anchors(path, 9, (512, 512, 3))
    assert len(loaded) == 20
    assert loaded[0]["id"] == "corner-tl"
    assert loaded[-1]["id"] == "edge-left-4"

    path.write_text(json.dumps([[1, 2]] * 19))
    with pytest.raises(ValueError, match="exactly 20"):
        _load_manual_grid_anchors(path, 9, (512, 512, 3))

    path.write_text(json.dumps([[600, 2]] + [[1, 2]] * 19))
    with pytest.raises(ValueError, match="inside"):
        _load_manual_grid_anchors(path, 9, (512, 512, 3))


def test_explicit_roi_failure_does_not_accept_unconstrained_full_frame(monkeypatch, tmp_path):
    """Match the v1.1-v1.3 contract: a selected ROI is authoritative."""
    rgb = np.full((100, 120, 3), 90, dtype=np.uint8)
    detector = np.full_like(rgb, 30)
    roi = (10, 10, 80, 80)
    calls = []
    diagnostics = []

    class FakeInference:
        @staticmethod
        def auto_rectify_rgb(source, checkpoint, **kwargs):
            calls.append(kwargs)
            raise RuntimeError("ambiguous_competing_grid_hypotheses")

    monkeypatch.setattr("predict_image._grid_inference_module", lambda _name: FakeInference)
    monkeypatch.setattr("predict_image._save_failure_diagnostics", lambda *a, **k: diagnostics.append((a, k)))
    with pytest.raises(RuntimeError, match="roi-constrained-crop: ambiguous_competing_grid_hypotheses"):
        _calibrate_with_optional_roi(
            rgb, detector, "unused.pt", 19, 0.035, roi, tmp_path / "out",
            roi_polygon=np.asarray([[10, 10], [90, 10], [90, 90], [10, 90]], dtype=np.float32))

    assert len(calls) == 1, "must not try an unbounded full-frame lattice after an explicit ROI was declined"
    assert calls[0]["roi"] == roi and calls[0]["detection_rgb"] is detector
    assert calls[0]["roi_polygon"] is not None
    assert len(diagnostics) == 1


def test_no_roi_uses_one_full_frame_attempt(monkeypatch, tmp_path):
    rgb = np.full((100, 120, 3), 90, dtype=np.uint8)
    calls = []

    class FakeInference:
        @staticmethod
        def auto_rectify_rgb(source, checkpoint, **kwargs):
            calls.append(kwargs)
            return source.copy(), source.copy(), {
                "detected_intersections": 361,
                "candidate_diagnostics": {"grid_support_fraction": 0.91, "matched_intersections": 361},
                "brown_conrady_distortion": {"reprojection_rmse_px": 0.7},
            }

    monkeypatch.setattr("predict_image._grid_inference_module", lambda _name: FakeInference)
    monkeypatch.setattr("predict_image._save_failure_diagnostics", lambda *a, **k: "diagnostics")
    rect, overlay, report = _calibrate_with_optional_roi(
        rgb, rgb, "unused.pt", 19, 0.035, None, tmp_path / "out")
    assert len(calls) == 1
    assert calls[0]["roi"] is None and calls[0]["detection_rgb"] is rgb
    assert report["roi_calibration_attempts"]["selection_rule"] == "full-frame fit because no ROI was supplied"
    assert np.array_equal(rect, rgb) and np.array_equal(overlay, rgb)
