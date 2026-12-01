# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from tools.export_checkpoints_onnx import grid_checkpoint_input_spec


def test_grid_onnx_manifest_contract_preserves_legacy_rgb_default():
    spec = grid_checkpoint_input_spec({})
    assert spec["name"] == "image_rgb_0_1"
    assert spec["color_space"] == "rgb"
    assert spec["channel_order"] == ["R", "G", "B"]


def test_grid_onnx_manifest_contract_declares_lab_input_exactly():
    spec = grid_checkpoint_input_spec({"input_color_space": "lab"})
    assert spec["name"] == "image_lab_normalized"
    assert spec["color_space"] == "lab"
    assert spec["channel_order"] == ["L_star", "a_star", "b_star"]
    assert spec["value_ranges"] == [[0.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]]


def test_onnx_manifest_verifier_rejects_mismatched_lab_preprocessing_fields():
    import pytest
    from tools.export_checkpoints_onnx import grid_checkpoint_input_spec
    from tools.verify_onnx_browser_exports import validate_grid_manifest_input

    expected = grid_checkpoint_input_spec({"input_color_space": "lab"})
    manifest = {**expected, "shape": [1, 3, 512, 512], "dtype": "float32"}
    assert validate_grid_manifest_input(manifest, {"input_color_space": "lab"}) == expected

    wrong_order = {**manifest, "channel_order": ["a_star", "L_star", "b_star"]}
    with pytest.raises(RuntimeError, match="channel_order"):
        validate_grid_manifest_input(wrong_order, {"input_color_space": "lab"})

    wrong_ranges = {**manifest, "value_ranges": [[0.0, 1.0]] * 3}
    with pytest.raises(RuntimeError, match="value_ranges"):
        validate_grid_manifest_input(wrong_ranges, {"input_color_space": "lab"})
