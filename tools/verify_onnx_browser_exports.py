#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Numerically compare exported browser ONNX graphs with their PyTorch models.

This checks the neural-network graph conversion only. It does not validate the
JavaScript ROI preprocessing, browser pixel interpolation, distortion-aware
camera fitting or complete automatic 19.34.3 lattice decoder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from go_vision.model import model_from_checkpoint  # noqa: E402
from grid_vision_19_34_3.model import load_grid_checkpoint  # noqa: E402
from tools.export_checkpoints_onnx import grid_checkpoint_input_spec  # noqa: E402


def compare(name: str, expected: np.ndarray, actual: np.ndarray,
            atol: float, rtol: float) -> None:
    if expected.shape != actual.shape:
        raise RuntimeError(f"{name}: shape mismatch {expected.shape} vs {actual.shape}")
    diff = np.abs(expected.astype(np.float64) - actual.astype(np.float64))
    max_abs = float(diff.max(initial=0.0))
    mean_abs = float(diff.mean()) if diff.size else 0.0
    if not np.allclose(expected, actual, atol=atol, rtol=rtol):
        raise RuntimeError(
            f"{name}: numerical mismatch (max_abs={max_abs:.6g}, "
            f"mean_abs={mean_abs:.6g}, atol={atol}, rtol={rtol})")
    print(f"[ok] {name}: shape={actual.shape}, max_abs={max_abs:.3g}, mean_abs={mean_abs:.3g}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_grid_manifest_input(manifest_input: dict, checkpoint_payload: dict) -> dict:
    """Require the complete manifest preprocessing contract to match a checkpoint."""
    expected = grid_checkpoint_input_spec(checkpoint_payload)
    for field, expected_value in expected.items():
        if manifest_input.get(field) != expected_value:
            raise RuntimeError(
                f"Grid ONNX manifest input {field!r}={manifest_input.get(field)!r} "
                f"does not match checkpoint contract {expected_value!r}")
    if list(manifest_input.get("shape", [])) != [1, 3, 512, 512]:
        raise RuntimeError(f"Unexpected grid ONNX input shape: {manifest_input.get('shape')!r}")
    if manifest_input.get("dtype") != "float32":
        raise RuntimeError(f"Unexpected grid ONNX input dtype: {manifest_input.get('dtype')!r}")
    return expected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "site-browser/models/manifest.json")
    parser.add_argument("--grid-checkpoint", type=Path, required=True)
    parser.add_argument("--state-9", type=Path, required=True)
    parser.add_argument("--state-13", type=Path, required=True)
    parser.add_argument("--state-19", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=5e-4)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit("Install requirements-browser-export.txt to run ONNX verification.") from exc
    if not args.manifest.is_file():
        parser.error(f"manifest not found: {args.manifest}")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    base = args.manifest.parent
    torch.set_num_threads(max(1, args.threads))
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, args.threads)
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    grid_entry = manifest["files"]["grid_detector"]
    grid_path = base / grid_entry["file"]
    grid_checkpoint = args.grid_checkpoint
    if file_sha256(grid_checkpoint) != grid_entry["source_sha256"]:
        raise RuntimeError("The supplied grid checkpoint does not match the ONNX manifest source SHA-256")
    grid_model, grid_payload = load_grid_checkpoint(grid_checkpoint, map_location="cpu")
    grid_model.eval()
    manifest_input = dict(grid_entry.get("input", {}))
    expected_input_spec = validate_grid_manifest_input(manifest_input, grid_payload)
    manifest_color_space = expected_input_spec["color_space"]
    # Feed a deterministic non-constant input in the declared tensor domain;
    # preprocessing itself is covered by Python/JavaScript color-parity tests.
    grid_x = torch.zeros((1, 3, 512, 512), dtype=torch.float32)
    grid_x[:, 0] = torch.linspace(0.0, 1.0, 512).view(1, 1, 512).expand(1, 512, 512)
    grid_x[:, 1] = torch.linspace(-0.75, 0.75, 512).view(1, 1, 512).expand(1, 512, 512)
    grid_x[:, 2] = torch.linspace(0.65, -0.65, 512).view(1, 1, 512).expand(1, 512, 512)
    if manifest_color_space == "rgb":
        grid_x.clamp_(0.0, 1.0)
    with torch.inference_mode():
        grid_expected = [v.detach().cpu().numpy() for v in grid_model(grid_x)]
    grid_session = ort.InferenceSession(str(grid_path), sess_options=options, providers=["CPUExecutionProvider"])
    graph_inputs = grid_session.get_inputs()
    if len(graph_inputs) != 1 or graph_inputs[0].name != expected_input_spec["name"]:
        raise RuntimeError(f"Grid ONNX graph input does not match its manifest: {[x.name for x in graph_inputs]}")
    grid_actual_map = grid_session.run(None, {expected_input_spec["name"]: grid_x.numpy()})
    for i, output_name in enumerate(grid_entry["outputs"]):
        actual = grid_actual_map[i]
        compare(f"grid/{output_name}", grid_expected[i], actual, args.atol, args.rtol)

    state_checkpoints = {9: args.state_9, 13: args.state_13, 19: args.state_19}
    for size in (9, 13, 19):
        entry = manifest["files"]["state_classifiers"][str(size)]
        state_path = base / entry["file"]
        state_checkpoint = state_checkpoints[size]
        if file_sha256(state_checkpoint) != entry["source_sha256"]:
            raise RuntimeError(f"The supplied state-{size} checkpoint does not match the ONNX manifest source SHA-256")
        model, _ = model_from_checkpoint(state_checkpoint, map_location="cpu")
        model.eval()
        image = torch.zeros((1, int(model.channels), 512, 512), dtype=torch.float32)
        feeds = {entry["input_names"][0]: image.numpy()}
        args_torch = [image]
        if int(model.geometry_channels):
            geometry = torch.zeros((1, int(model.geometry_channels), size, size), dtype=torch.float32)
            feeds[entry["input_names"][1]] = geometry.numpy()
            args_torch.append(geometry)
        with torch.inference_mode():
            expected = [v.detach().cpu().numpy() for v in model(*args_torch)]
        session = ort.InferenceSession(str(state_path), sess_options=options, providers=["CPUExecutionProvider"])
        actual_list = session.run(None, feeds)
        for i, output_name in enumerate(entry["outputs"]):
            compare(f"state-{size}/{output_name}", expected[i], actual_list[i], args.atol, args.rtol)

    print(f"[ok] Grid ONNX input contract: {manifest_color_space} ({expected_input_spec['name']}); preprocessing is outside the ONNX graph.")
    print("[ok] All four exported ONNX graphs match their PyTorch models on deterministic tensor smoke tests.")
    print("     This is graph-level verification, not real-image end-to-end browser parity.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
