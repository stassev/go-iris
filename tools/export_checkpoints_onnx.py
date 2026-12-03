#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Export the neural-network portions of the 19.34.3 checkpoints to ONNX.

This exports the grid and state neural networks for the static site-browser
application. The browser runs a plain-JavaScript implementation of the 19.34.3
ROI/heatmap-to-lattice decoder, distortion-aware rectification, and camera-aware
state geometry. This exporter only converts the learned networks and weights;
it does not export the Python/OpenCV/SciPy code. The browser implementation
reproduces the production stages and scoring policy but is not guaranteed to be
numerically bit-identical to the Python implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from go_vision.model import model_from_checkpoint  # noqa: E402
from grid_vision_19_34_3.model import load_grid_checkpoint  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_weights_license_document(out_dir: Path) -> Path:
    """Create the standard weights-license notice only when neither spelling exists.

    Users may maintain a project-specific WEIGHTS-LICENSE.md or the British-spelled
    WEIGHTS-LICENCE.md in the browser model directory. Model export must never
    overwrite either document: those files may contain author-approved notices,
    provenance, or additional terms. The default is created with exclusive mode
    so even concurrent exporters cannot replace an existing document.
    """
    candidates = (
        out_dir / "WEIGHTS-LICENCE.md",
        out_dir / "WEIGHTS-LICENSE.md",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    default_path = out_dir / "WEIGHTS-LICENSE.md"
    default_text = (
        "# ONNX model weights license\n\n"
        "The exported Go-Board-Fellow-NN model weights are Copyright (C) 2026 Svetlin Tassev "
        "and distributed under GNU GPL version 3 or any later version (GPL-3.0-or-later). See LICENSE. "
        "Third-party runtimes and dependencies retain their own licenses.\n"
    )
    try:
        with default_path.open("x", encoding="utf-8") as stream:
            stream.write(default_text)
    except FileExistsError:
        # Another process created the file after our existence check. Preserve it.
        pass
    return default_path


def require_onnx_packages() -> None:
    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "ONNX export requires the optional package. Install with: "
            "python -m pip install onnx"
        ) from exc


def grid_checkpoint_input_spec(payload: dict[str, Any]) -> dict[str, Any]:
    """Resolve the grid checkpoint's external tensor preprocessing contract."""
    color_space = str(payload.get("input_color_space", "rgb")).strip().lower()
    if color_space not in ("rgb", "lab"):
        raise ValueError(f"Unsupported grid checkpoint input_color_space={color_space!r}; expected 'rgb' or 'lab'")
    if color_space == "lab":
        return {
            "name": "image_lab_normalized",
            "color_space": "lab",
            "preprocessing": "CIELAB D65/2-degree; channels L*/100, a*/128, b*/128; conversion from RGB after image geometry and ROI processing",
            "channel_order": ["L_star", "a_star", "b_star"],
            "value_ranges": [[0.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]],
        }
    return {
        "name": "image_rgb_0_1",
        "color_space": "rgb",
        "preprocessing": "sRGB RGB channel order, uint8 RGB converted to float32 and divided by 255",
        "channel_order": ["R", "G", "B"],
        "value_ranges": [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
    }


def export_grid(checkpoint: Path, out_dir: Path, opset: int) -> dict[str, Any]:
    model, payload = load_grid_checkpoint(checkpoint, map_location="cpu")
    model.eval()
    input_spec = grid_checkpoint_input_spec(payload)
    output = out_dir / "grid-19.34.3.onnx"
    sample = torch.zeros((1, 3, 512, 512), dtype=torch.float32)
    torch.onnx.export(
        model, (sample,), str(output),
        input_names=[input_spec["name"]],
        output_names=["heatmap_logits", "row_map", "col_map", "size_logits"],
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    return {
        "file": output.name,
        "sha256": sha256(output),
        "source_checkpoint_name": checkpoint.name,
        "source_sha256": sha256(checkpoint),
        "license": "GPL-3.0-or-later",
        "copyright": "Copyright (C) 2026 Svetlin Tassev",
        "input": {**input_spec, "shape": [1, 3, 512, 512], "dtype": "float32"},
        "outputs": ["heatmap_logits", "row_map", "col_map", "size_logits"],
        "model_config": payload.get("model_config", {}),
        "board_size_classes": [9, 13, 19],
    }


def export_state(size: int, checkpoint: Path, out_dir: Path, opset: int) -> dict[str, Any]:
    model, payload = model_from_checkpoint(checkpoint, map_location="cpu")
    if int(model.board_size) != size:
        raise ValueError(f"State checkpoint {checkpoint} configures {model.board_size}×{model.board_size}, expected {size}×{size}")
    model.eval()
    input_spec = dict(payload.get("input_spec", {}))
    model_config = dict(payload.get("model_config", {}))
    color_space = str(input_spec.get("color_space", "rgb")).lower()
    if color_space not in ("rgb", "lab"):
        raise ValueError(f"Browser site supports RGB or Lab state inputs, not {color_space!r}")
    expected_channels = 6 if bool(input_spec.get("blurred_view", int(model.channels) == 6)) else 3
    if int(model.channels) != expected_channels:
        raise ValueError(
            f"State-{size} checkpoint has {model.channels} channels but input_spec requires "
            f"{expected_channels}; cannot reproduce Python inference preprocessing in the browser")
    output = out_dir / f"state-{size}.onnx"
    x = torch.zeros((1, int(model.channels), 512, 512), dtype=torch.float32)
    geometry_channels = int(model.geometry_channels)
    if geometry_channels:
        geometry = torch.zeros((1, geometry_channels, size, size), dtype=torch.float32)
        args = (x, geometry)
        input_names = ["rectified_rgb_or_rgb_blur_0_1", "projection_geometry"]
        input_shapes = [[1, int(model.channels), 512, 512], [1, geometry_channels, size, size]]
    else:
        args = (x,)
        input_names = ["rectified_rgb_or_rgb_blur_0_1"]
        input_shapes = [[1, int(model.channels), 512, 512]]
    torch.onnx.export(
        model, args, str(output),
        input_names=input_names,
        output_names=["state_logits", "occlusion_logits"],
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    # Include resolved runtime attributes as well as the saved constructor
    # config. The browser uses these for rectification and tensor assembly.
    for key in (
        "board_size", "channels", "patch_size", "patch_stride", "grid_first",
        "grid_last", "embedding_dim", "grid_channels", "geometry_channels",
        "position_channels", "encoder_width", "geometry_schema_version",
        "patch_span_cells", "patch_sampling_mode", "patch_displacement_enabled",
        "patch_input_mode", "rectified_size", "rectified_border_cells",
    ):
        if hasattr(model, key):
            model_config.setdefault(key, getattr(model, key))
    return {
        "file": output.name,
        "sha256": sha256(output),
        "source_checkpoint_name": checkpoint.name,
        "source_sha256": sha256(checkpoint),
        "license": "GPL-3.0-or-later",
        "copyright": "Copyright (C) 2026 Svetlin Tassev",
        "input_names": input_names,
        "input_shapes": input_shapes,
        "outputs": ["state_logits", "occlusion_logits"],
        "board_size": size,
        "model_config": model_config,
        "input_spec": input_spec,
        "geometry_schema_version": int(getattr(model, "geometry_schema_version", 1)),
        "browser_runtime": {
            "rectified_size": int(model.rectified_size),
            "grid_first": float(model.grid_first),
            "grid_last": float(model.grid_last),
            "blur_sigma_px": 0.65,
            "occlusion_threshold": 0.55,
            "min_state_confidence": 0.55,
        },
        "patch_displacement_enabled": bool(getattr(model, "patch_displacement_enabled", False)),
        "patch_input_mode": str(getattr(model, "patch_input_mode", "single")),
        "note": "The browser applies a JavaScript 19.34.3-style distortion-aware fitted grid and computes camera-aware state features. Compare with Python on real photos; JS image sampling and numerical optimization are not guaranteed bit-identical.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-checkpoint", type=Path, required=True)
    parser.add_argument("--state-9", type=Path, required=True)
    parser.add_argument("--state-13", type=Path, required=True)
    parser.add_argument("--state-19", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "site-browser/models")
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()
    for path in (args.grid_checkpoint, args.state_9, args.state_13, args.state_19):
        if not path.is_file():
            parser.error(f"checkpoint not found: {path}")
    if args.opset < 16:
        parser.error("opset 16 or newer is required for the state's grid-sampling operator")
    require_onnx_packages()
    args.out.mkdir(parents=True, exist_ok=True)
    exports = {
        "grid_detector": export_grid(args.grid_checkpoint, args.out, args.opset),
        "state_classifiers": {
            "9": export_state(9, args.state_9, args.out, args.opset),
            "13": export_state(13, args.state_13, args.out, args.opset),
            "19": export_state(19, args.state_19, args.out, args.opset),
        },
    }
    import onnx
    for item in [exports["grid_detector"], *exports["state_classifiers"].values()]:
        model_path = args.out / item["file"]
        proto = onnx.load(str(model_path), load_external_data=True)
        onnx.checker.check_model(proto)
        del proto
    manifest = {
        "format": "ONNX",
        "schema_version": 2,
        "opset": args.opset,
        "runtime": {
            "name": "onnxruntime-web",
            "version": "1.31.1",
            "execution_provider": "wasm",
            "browser_inference": True,
        },
        "exported_with_torch": torch.__version__,
        "pipeline": "19.34.3",
        "weights_license": "GPL-3.0-or-later",
        "weights_copyright": "Copyright (C) 2026 Svetlin Tassev",
        "files": exports,
        "browser_parity_status": "python_camera_geometry_fixtures_exact; synthetic_full_lattice_decoder_tested_9_13_19; actual_checkpoint_real_image_parity_pending",
        "browser_workflow": "automatic_roi_global_lattice_brown_conrady_origin_pitch_ambiguity",
        "warning": (
            "The browser site executes the exported grid and state neural networks locally with ONNX Runtime Web/WASM "
            "and implements the 19.34.3 ROI, heatmap peak, global-lattice, one-to-one matching, robust homography plus "
            "Brown-Conrady fit, residual reseeding, integer-origin/pitch search, D4 deduplication and ambiguity rules "
            "in JavaScript. The neural weights are unchanged, but JavaScript optimization, hull simplification, canvas "
            "blur and image resampling are independent implementations and are not guaranteed bit-identical to "
            "OpenCV/SciPy. Python-reference geometry and synthetic 9x9/13x13/19x19 decoder tests are included; "
            "real-photo parity with the user's trained checkpoints still requires local validation."
        ),
    }
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    license_source = ROOT / "LICENSE"
    if license_source.is_file():
        (args.out / "LICENSE").write_bytes(license_source.read_bytes())
    preserved_notice = ensure_weights_license_document(args.out)
    print(f"Preserving existing model-weight license notice: {preserved_notice.name}")
    print(f"ONNX exports and manifest written to {args.out}")
    print("NOTE: graph export is complete; compare browser and Python predictions on the same real photographs before production use.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
