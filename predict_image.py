#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Predict a Go state using automatic or manually calibrated 19.34.3 grid geometry."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from image_utils import warp_perspective_rgb_no_reflection
from go_vision.geometry import (GEOMETRY_FEATURE_NAMES_BY_SCHEMA,
                                projection_geometry_features)
from go_vision.color import convert_input_color
from go_vision.white_balance import adaptive_white_balance_rgb
from go_vision.model import model_from_checkpoint
from roi_blur import blur_outside_polygon_rgb, order_quad_points
from roi_selector import polygon_bbox, select_roi_interactive
from grid_peak_policy import parse_grid_peak_multipliers
from grid_vision_19_34_3.data import letterbox_rgb, map_points_to_canvas



def _sha256_file(path: Path) -> str:
    """Return a stable checkpoint identity for reproducible photo diagnostics."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def _grid_inference_module(grid_pipeline: str):
    """Resolve the exact detector implementation selected by the CLI."""
    import importlib
    if grid_pipeline != "19.34.3":
        raise ValueError(f"This release supports only grid pipeline 19.34.3, got: {grid_pipeline}")
    return importlib.import_module("grid_vision_19_34_3.inference")


def default_grid_checkpoint(grid_pipeline: str) -> Path:
    """Prefer the established 19.34.3 training checkpoint, then an installed copy."""
    if grid_pipeline != "19.34.3":
        raise ValueError(f"This release supports only grid pipeline 19.34.3, got: {grid_pipeline}")
    from training.pipeline_paths import SHARED_GRID_CHECKPOINT
    installed = Path("models/grid-19.34.3/best.pt")
    if SHARED_GRID_CHECKPOINT.is_file():
        return SHARED_GRID_CHECKPOINT
    if installed.is_file():
        return installed
    # Return the canonical training output so a clear missing-file error points
    # to the same location run_all_training.py will populate.
    return SHARED_GRID_CHECKPOINT


def _manual_grid_layout(board_size: int) -> list[dict]:
    """Canonical twenty controls: four corners and four observations per edge."""
    n = int(board_size)
    if n not in (9, 13, 19):
        raise ValueError("Manual grid board size must be 9, 13, or 19")
    last = n - 1
    slots = sorted({int(np.floor(last * i / 5.0 + 0.5)) for i in range(1, 5)})
    points = [
        {"id": "corner-tl", "col": 0, "row": 0},
        {"id": "corner-tr", "col": last, "row": 0},
        {"id": "corner-br", "col": last, "row": last},
        {"id": "corner-bl", "col": 0, "row": last},
    ]
    points.extend({"id": f"edge-top-{i+1}", "col": col, "row": 0} for i, col in enumerate(slots))
    points.extend({"id": f"edge-right-{i+1}", "col": last, "row": row} for i, row in enumerate(slots))
    points.extend({"id": f"edge-bottom-{i+1}", "col": col, "row": last} for i, col in enumerate(reversed(slots)))
    points.extend({"id": f"edge-left-{i+1}", "col": 0, "row": row} for i, row in enumerate(reversed(slots)))
    if len(points) != 20:
        raise RuntimeError(f"Internal manual-grid layout has {len(points)} rather than 20 controls")
    return points


def _load_manual_grid_anchors(path: Path, board_size: int, image_shape: tuple[int, ...]) -> list[dict]:
    """Load twenty original-image [x,y] anchors and attach canonical grid indices."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Could not read manual grid anchors from {path}: {exc}") from exc
    if isinstance(payload, dict):
        payload = payload.get("anchors")
    if not isinstance(payload, list) or len(payload) != 20:
        raise ValueError("Manual grid calibration requires exactly 20 controls (four corners and sixteen edge controls)")
    h, w = image_shape[:2]
    layout = _manual_grid_layout(board_size)
    points = []
    for i, (item, spec) in enumerate(zip(payload, layout)):
        try:
            if isinstance(item, dict):
                x, y = float(item["x"]), float(item["y"])
            else:
                x, y = float(item[0]), float(item[1])
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"Manual grid control {spec['id']} must provide finite x and y coordinates") from exc
        if not np.isfinite([x, y]).all() or not (0 <= x < w and 0 <= y < h):
            raise ValueError(f"Manual grid control {spec['id']} must lie inside the {w}×{h} source image")
        points.append({**spec, "x": x, "y": y, "confidence": 1.0})
    return points


def manual_grid_calibration(rgb: np.ndarray, board_size: int, anchors: list[dict],
                            rectified_first: float = 68.0, rectified_last: float = 444.0):
    """Rectify from user-aligned controls using the production camera model.

    The 20 source-image observations are mapped to the same 512px letterbox used
    by the 19.34.3 detector. The production robust projective + Brown–Conrady
    fitter is then applied; only the neural heatmap/lattice decoder is bypassed.
    """
    inference = _grid_inference_module("19.34.3")
    canvas, transform = letterbox_rgb(np.asarray(rgb))
    source_xy = np.asarray([[p["x"], p["y"]] for p in anchors], dtype=np.float32)
    canvas_xy = map_points_to_canvas(source_xy, transform).astype(np.float64)
    fit_points = [{**p, "x": float(xy[0]), "y": float(xy[1])}
                  for p, xy in zip(anchors, canvas_xy)]
    homography, distortion = inference.fit_distortion_aware_grid(fit_points)
    if not np.isfinite(distortion["reprojection_rmse_px"]) or distortion["reprojection_rmse_px"] > 10.0:
        raise ValueError(
            f"Manual grid controls do not yet fit consistently (anchor RMSE {distortion['reprojection_rmse_px']:.1f}px). "
            "Adjust the yellow corners and cyan edge handles until the fit is at most 10px.")
    rectified, _map_x, _map_y = inference.rectify_with_fitted_grid(
        canvas, int(board_size), homography, distortion,
        rectified_first=float(rectified_first), rectified_last=float(rectified_last))
    overlay = inference._draw_fitted_grid_overlay(
        canvas, int(board_size), homography, distortion, fit_points,
        float(distortion.get("inlier_threshold_px", 5.0)))
    params = inference._homography_params_from_matrix(homography)
    params[8:12] = [distortion[k] for k in ("k1", "k2", "p1", "p2")]
    fitted = inference._distorted_project(params, inference._grid_coordinates(int(board_size)))
    report_distortion = {k: v for k, v in distortion.items()
                         if k not in ("point_inlier_mask", "point_reprojection_errors_px")}
    report = {
        "calibration_mode": "manual-20-control",
        "board_size_used": int(board_size),
        "board_size_classifier_prediction": int(board_size),
        "letterbox_transform": transform,
        "detected_intersections": 20,
        "manual_anchors_source_px": [{"id": p["id"], "col": p["col"], "row": p["row"],
                                       "x": p["x"], "y": p["y"]} for p in anchors],
        "manual_anchors_canvas_px": fit_points,
        "grid_fit_diagnostics": {**report_distortion, "mode": "manual-20-control", "anchors_used": 20},
        "homography_undistorted_grid_to_image_canvas": homography.tolist(),
        "brown_conrady_distortion": report_distortion,
        "fitted_grid_points_canvas_xy": fitted.reshape(int(board_size), int(board_size), 2).tolist(),
        "rectification": {"size": 512, "first_grid_center": float(rectified_first),
                          "last_grid_center": float(rectified_last),
                          "grid_stride": (float(rectified_last) - float(rectified_first)) / float(board_size - 1),
                          "normalization": "same state-checkpoint rectified coordinate system as automatic 19.34.3 calibration"},
    }
    return rectified, overlay, report


def _base_path(out: Path) -> Path:
    base = out.with_suffix("") if out.suffix else out
    base.parent.mkdir(parents=True, exist_ok=True)
    return base


def _save_roi_visuals(rgb: np.ndarray, detector_rgb: np.ndarray, roi_polygon, base: Path,
                      blur_info: dict | None) -> None:
    """Save the selected outer sharp-region boundary and blurred detector input."""
    selected = order_quad_points(np.asarray(roi_polygon, dtype=np.float32).reshape(4, 2))
    marked = rgb.copy()
    # One visible polygon: this is the actual outer boundary where the outward
    # feather begins. There is no second hidden polygon or automatic padding.
    cv2.polylines(marked, [np.round(selected).astype(np.int32)], True, (255, 210, 40), 3, cv2.LINE_AA)
    for i, (x, y) in enumerate(selected):
        center = (int(round(x)), int(round(y)))
        cv2.circle(marked, center, 6, (30, 35, 255), -1, cv2.LINE_AA)
        cv2.putText(marked, str(i + 1), (center[0] + 7, center[1] - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(marked, "Gold: outer ROI boundary; feather/blur outside", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 210, 40), 2, cv2.LINE_AA)
    cv2.imwrite(str(base.with_name(base.name + "_roi-selected.png")),
                cv2.cvtColor(marked, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(base.with_name(base.name + "_grid-input-blurred-outside-roi.png")),
                cv2.cvtColor(detector_rgb, cv2.COLOR_RGB2BGR))
    if blur_info is not None:
        base.with_name(base.name + "_roi.json").write_text(json.dumps(blur_info, indent=2), encoding="utf-8")

def _save_failure_diagnostics(rgb: np.ndarray, detection_rgb: np.ndarray, checkpoint,
                              expected_size: int, threshold: float, roi, base: Path,
                              suffix: str, roi_polygon=None, grid_pipeline: str = "19.34.3",
                              candidate_budget_multipliers=None) -> str:
    """Write candidate, heatmap, and JSON diagnostics even when calibration raises."""
    prefix = base.with_name(base.name + f"_debug-{suffix}")
    try:
        inference = _grid_inference_module(grid_pipeline)
        candidates, heatmap, report = inference.diagnose_grid_rgb(
            rgb, checkpoint, expected_size=expected_size, threshold=threshold,
            roi=roi, detection_rgb=detection_rgb, roi_polygon=roi_polygon,
            candidate_budget_multipliers=candidate_budget_multipliers)
        cv2.imwrite(str(prefix.with_name(prefix.name + "-candidates.png")),
                    cv2.cvtColor(candidates, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(prefix.with_name(prefix.name + "-heatmap.png")),
                    cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR))
        report["calibration_attempt"] = suffix
        prefix.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return (f"{prefix.name}-candidates.png, {prefix.name}-heatmap.png, "
                f"and {prefix.with_suffix('.json')}")
    except Exception as debug_exc:
        prefix.with_suffix(".json").write_text(json.dumps({
            "calibration_attempt": suffix,
            "diagnostic_generation_error": repr(debug_exc),
            "checkpoint": str(checkpoint),
            "expected_board_size": int(expected_size),
            "roi": list(roi) if roi is not None else None,
        }, indent=2), encoding="utf-8")
        return f"{prefix.with_suffix('.json')} (heatmap generation itself failed: {debug_exc})"


def _calibrate_with_optional_roi(rgb: np.ndarray, detector_rgb: np.ndarray, checkpoint,
                                board_size: int, threshold: float, roi, base: Path,
                                roi_polygon=None, rectified_first: float = 68.0,
                                rectified_last: float = 444.0, grid_pipeline: str = "19.34.3",
                                candidate_budget_multipliers=None):
    """Calibrate within an explicit ROI, or use the full frame when no ROI exists.

    This intentionally preserves the v1.1-v1.3 behavior: an explicitly selected
    ROI remains authoritative. If its detector fit is ambiguous, do not silently
    accept an unrelated full-frame lattice that may rectify the wrong board or a
    competing pattern. The caller can then use the manual 20-control calibration,
    or cancel/clear the ROI and explicitly retry on the full photograph.
    """
    inference = _grid_inference_module(grid_pipeline)
    if roi is None:
        attempts = [("full-frame", None, rgb, None)]
    else:
        attempts = [("roi-constrained-crop", roi, detector_rgb, roi_polygon)]
    successes = []
    failures = []
    for label, detector_roi, attempt_detection_rgb, attempt_polygon in attempts:
        try:
            rectified, overlay, report = inference.auto_rectify_rgb(
                rgb, checkpoint, expected_size=board_size, threshold=threshold,
                roi=detector_roi, detection_rgb=attempt_detection_rgb,
                roi_polygon=attempt_polygon,
                rectified_first=rectified_first, rectified_last=rectified_last,
                candidate_budget_multipliers=candidate_budget_multipliers)
            diag = report.get("candidate_diagnostics", {})
            support = float(diag.get("grid_support_fraction", 0.0))
            matched = int(diag.get("matched_intersections", report.get("detected_intersections", 0)))
            rmse = float(report.get("brown_conrady_distortion", {}).get("reprojection_rmse_px", 1e6))
            report["roi_attempt_label"] = label
            report["roi_attempt_support_fraction"] = support
            report["roi_attempt_matched_intersections"] = matched
            report["roi_attempt_rmse_px"] = rmse
            successes.append((support, matched, -rmse, rectified, overlay, report))
        except Exception as exc:
            failures.append({"attempt": label, "roi": list(detector_roi) if detector_roi is not None else None,
                             "error": str(exc)})
            _save_failure_diagnostics(rgb, attempt_detection_rgb, checkpoint, board_size, threshold,
                                      detector_roi, base, label,
                                      roi_polygon=attempt_polygon,
                                      grid_pipeline=grid_pipeline,
                                      candidate_budget_multipliers=candidate_budget_multipliers)
    if not successes:
        err_text = "; ".join(f"{f['attempt']}: {f['error']}" for f in failures)
        raise RuntimeError(err_text or "No calibration attempt completed")
    # Highest unique grid support wins; then matched count, then lower robust RMSE.
    support, matched, neg_rmse, rectified, overlay, report = max(successes, key=lambda x: x[:3])
    report["roi_calibration_attempts"] = {
        "selected": report.get("roi_attempt_label"),
        "successful": [{"attempt": item[5].get("roi_attempt_label"),
                        "support_fraction": item[0], "matched_intersections": item[1],
                        "reprojection_rmse_px": -item[2]} for item in successes],
        "failed": failures,
        "selection_rule": ("user-selected ROI-constrained fit only; ambiguous results are declined" if roi is not None else
                           "full-frame fit because no ROI was supplied"),
    }
    return rectified, overlay, report



def _draw_state_prediction_overlay(sharp: np.ndarray, pred: np.ndarray,
                                   grid_first: float, grid_last: float,
                                   occlusion_uncertain: np.ndarray,
                                   low_state_confidence: np.ndarray,
                                   geometry: np.ndarray | None = None,
                                   displace: bool = False) -> np.ndarray:
    """Overlay smaller predicted stones with colored, visible state outlines.

    Arrays and colors use RGB order. Black stones get a saturated blue outline;
    white stones get a saturated red outline. Radius 6 is 25% smaller in diameter
    than the former radius-8 circles (approximately the requested 30% reduction).
    """
    overlay = np.asarray(sharp).copy()
    states = np.asarray(pred, dtype=np.uint8)
    occ = np.asarray(occlusion_uncertain, dtype=bool)
    low = np.asarray(low_state_confidence, dtype=bool)
    if overlay.ndim != 3 or overlay.shape[2] != 3:
        raise ValueError("sharp must be an HxWx3 RGB image")
    if states.ndim != 2 or states.shape[0] != states.shape[1] or states.shape[0] not in (9, 13, 19):
        raise ValueError("pred must be a square 9x9, 13x13, or 19x19 state array")
    if occ.shape != states.shape or low.shape != states.shape:
        raise ValueError("uncertainty arrays must match pred shape")

    n = states.shape[0]
    pitch = (float(grid_last) - float(grid_first)) / (n - 1)
    stone_radius = max(3, int(round(8 * 0.70)))
    black_fill_rgb = (24, 24, 24)
    white_fill_rgb = (245, 245, 245)
    black_outline_rgb = (35, 105, 255)   # vivid blue, visible over physical black stones
    white_outline_rgb = (255, 40, 40)    # vivid red, visible over physical white stones
    for r in range(n):
        for c in range(n):
            dx = float(geometry[4, r, c]) * pitch if displace and geometry is not None and geometry.shape[0] >= 6 else 0.0
            dy = float(geometry[5, r, c]) * pitch if displace and geometry is not None and geometry.shape[0] >= 6 else 0.0
            x = int(round(float(grid_first) + pitch * c + dx))
            y = int(round(float(grid_first) + pitch * r + dy))
            state = int(states[r, c])
            if state != 0:
                fill = black_fill_rgb if state == 1 else white_fill_rgb
                outline = black_outline_rgb if state == 1 else white_outline_rgb
                cv2.circle(overlay, (x, y), stone_radius, fill, thickness=-1, lineType=cv2.LINE_AA)
                cv2.circle(overlay, (x, y), stone_radius, outline, thickness=2, lineType=cv2.LINE_AA)
            if occ[r, c]:
                cv2.circle(overlay, (x, y), 11, (230, 35, 190), thickness=2, lineType=cv2.LINE_AA)
            elif low[r, c]:
                cv2.circle(overlay, (x, y), 11, (255, 160, 15), thickness=2, lineType=cv2.LINE_AA)
    return overlay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/go-board-v1/best.pt"),
                   help="Stone-state model checkpoint for one board size")
    p.add_argument("--corners", nargs=8, type=float, default=None,
                   metavar=("X00", "Y00", "X0N", "Y0N", "XNN", "YNN", "XN0", "YN0"),
                   help="Legacy manual outer grid corners: row0-col0, row0-lastcol, lastrow-lastcol, lastrow-col0")
    p.add_argument("--grid-pipeline", choices=("19.34.3",),
                   default="19.34.3", help="Supported grid pipeline (this release: 19.34.3 only)")
    p.add_argument("--grid-checkpoint", type=Path, default=None,
                   help="Trained grid detector; automatic calibration and state prediction are run in sequence")
    p.add_argument("--manual-grid-anchors", type=Path, default=None,
                   help="JSON file containing 20 manually aligned source-image controls; bypasses only the neural grid detector and uses the production camera fit + stone classifier")
    p.add_argument("--grid-threshold", type=float, default=0.035,
                   help="Automatic grid heatmap threshold; decoder lowers it adaptively if needed")
    p.add_argument("--grid-candidate-budget-multipliers", default=None,
                   help="Optional per-size override, e.g. '9:1.75,13:1.25,19:1.25'; default preserves max(2*N^2,162)")
    p.add_argument("--grid-roi", nargs=4, type=float, default=None, metavar=("X", "Y", "W", "H"),
                   help="Legacy axis-aligned ROI rectangle in original-image pixels; converted to a polygon")
    p.add_argument("--grid-quad", nargs=8, type=float, default=None,
                   metavar=("X1", "Y1", "X2", "Y2", "X3", "Y3", "X4", "Y4"),
                   help="Four approximate polygon corners around the sharp region, in original-image pixels and any order; not a physical board boundary")
    p.add_argument("--select-roi", action="store_true",
                   help="Interactively click four approximate corners around the region to keep sharp; margins need not be equal")
    p.add_argument("--roi-blur-sigma", type=float, default=None,
                   help="Gaussian sigma outside the selected outer ROI polygon (default: 6.5%% of shorter image dimension, matching generator range midpoint)")
    p.add_argument("--blur-sigma", type=float, default=0.65,
                   help="Gaussian blur sigma in rectified source pixels for state-model line suppression")
    p.add_argument("--white-balance-temperature", type=int, default=5500,
                   help="Conservative board-surface WB target K (3500–7000; default 5500; 0 disables correction); protects red wood and deep shadows")
    p.add_argument("--occlusion-threshold", type=float, default=0.55,
                   help="Mark a point uncertain when predicted empty-point occlusion probability exceeds this")
    p.add_argument("--min-state-confidence", type=float, default=0.55,
                   help="Also mark points uncertain when maximum state probability is below this")
    p.add_argument("--out", type=Path, default=Path("prediction"))
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    try:
        candidate_budget_multipliers = parse_grid_peak_multipliers(args.grid_candidate_budget_multipliers)
    except ValueError as exc:
        raise SystemExit(f"Invalid --grid-candidate-budget-multipliers: {exc}") from exc
    if args.grid_checkpoint is None and args.manual_grid_anchors is None and args.corners is None:
        # Resolve the detector only for automatic mode. Manual controls and the
        # legacy four-corner path must not accidentally fall back into auto mode.
        args.grid_checkpoint = default_grid_checkpoint(args.grid_pipeline)
    roi_option_count = int(args.select_roi) + int(args.grid_roi is not None) + int(args.grid_quad is not None)
    if args.manual_grid_anchors is not None and roi_option_count:
        raise SystemExit("Manual grid anchors cannot be combined with ROI-selection CLI options")
    if args.manual_grid_anchors is not None and args.corners is not None:
        raise SystemExit("Use either --manual-grid-anchors or --corners, not both")
    if roi_option_count > 1:
        raise SystemExit("Use only one of --select-roi, --grid-roi, or --grid-quad")
    if roi_option_count and args.grid_checkpoint is None:
        raise SystemExit("ROI selection requires --grid-checkpoint")
    if not 0.0 <= args.occlusion_threshold <= 1.0:
        raise SystemExit("--occlusion-threshold must be in [0,1]")
    if not 0.0 <= args.min_state_confidence <= 1.0:
        raise SystemExit("--min-state-confidence must be in [0,1]")
    if args.roi_blur_sigma is not None and args.roi_blur_sigma <= 0:
        raise SystemExit("--roi-blur-sigma must be positive")
    if args.white_balance_temperature != 0 and not 3500 <= args.white_balance_temperature <= 7000:
        raise SystemExit("--white-balance-temperature must be 0 (disabled) or between 3500 and 7000 K")
    torch.set_num_threads(max(1, args.threads))
    if not args.checkpoint.is_file():
        raise SystemExit(f"State checkpoint not found: {args.checkpoint}")
    state_sha256 = _sha256_file(args.checkpoint)
    print(f"[checkpoint] state: {args.checkpoint.resolve()} · SHA256 {state_sha256}", flush=True)
    if args.grid_checkpoint is not None:
        if not args.grid_checkpoint.is_file():
            raise SystemExit(f"Grid checkpoint not found: {args.grid_checkpoint}")
        grid_sha256 = _sha256_file(args.grid_checkpoint)
        budget_note = args.grid_candidate_budget_multipliers or "default max(2*N^2,162)"
        print(f"[checkpoint] grid {args.grid_pipeline}: {args.grid_checkpoint.resolve()} · SHA256 {grid_sha256}", flush=True)
        print(f"[grid-runtime] threshold={args.grid_threshold:g}; candidate budgets={budget_note}; explicit ROI is authoritative", flush=True)
    else:
        grid_sha256 = None
    bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"Could not read {args.image}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    base = _base_path(args.out)
    model, _payload = model_from_checkpoint(args.checkpoint)
    input_spec = _payload.get("input_spec", {})
    color_space = str(input_spec.get("color_space", "rgb")).lower()
    # Older checkpoints always used six channels: sharp RGB followed by blurred RGB.
    use_blurred_view = bool(input_spec.get("blurred_view", int(model.channels) == 6))
    expected_channels = 6 if use_blurred_view else 3
    if int(model.channels) != expected_channels:
        raise SystemExit(
            f"Checkpoint input config is inconsistent: model has {model.channels} channels but "
            f"input_spec requests blurred_view={use_blurred_view}")
    board_size = int(model.board_size)
    auto_calibration = None
    grid_overlay = None
    if args.manual_grid_anchors is not None:
        try:
            manual_anchors = _load_manual_grid_anchors(args.manual_grid_anchors, board_size, rgb.shape)
            sharp, grid_overlay, auto_calibration = manual_grid_calibration(
                rgb, board_size, manual_anchors,
                rectified_first=float(model.grid_first), rectified_last=float(model.grid_last))
        except Exception as exc:
            raise SystemExit(f"Manual grid calibration failed: {exc}") from exc
        blurred = cv2.GaussianBlur(sharp, (0, 0), sigmaX=args.blur_sigma, sigmaY=args.blur_sigma) if args.blur_sigma > 0 else sharp.copy()
    elif args.grid_checkpoint is not None:
        roi_polygon = None
        if args.select_roi:
            roi_polygon = select_roi_interactive(rgb)
            if roi_polygon is None:
                raise SystemExit("ROI selection cancelled; no prediction was run")
        elif args.grid_quad is not None:
            try:
                roi_polygon = order_quad_points(np.asarray(args.grid_quad, dtype=np.float32).reshape(4, 2))
            except ValueError as exc:
                raise SystemExit(f"Invalid --grid-quad: {exc}") from exc
        elif args.grid_roi is not None:
            x, y, rw, rh = [float(v) for v in args.grid_roi]
            roi_polygon = np.asarray([[x, y], [x + rw - 1, y],
                                      [x + rw - 1, y + rh - 1], [x, y + rh - 1]], dtype=np.float32)

        detection_rgb = rgb
        blur_info = None
        crop_roi = None
        if roi_polygon is not None:
            h, w = rgb.shape[:2]
            if not np.isfinite(roi_polygon).all() or (roi_polygon[:, 0] < 0).any() or (roi_polygon[:, 0] >= w).any() or (roi_polygon[:, 1] < 0).any() or (roi_polygon[:, 1] >= h).any():
                raise SystemExit(f"ROI polygon points must lie inside the source image ({w}x{h})")
            try:
                detection_rgb, blur_info = blur_outside_polygon_rgb(
                    rgb, roi_polygon, sigma=args.roi_blur_sigma, padding_fraction=0.0)
                # The selected quadrilateral is already the desired outer ROI;
                # only add a little rectangular crop context, not another 24% pad.
                outer_polygon = np.asarray(blur_info["roi_corners_px"], dtype=np.float32)
                crop_roi = polygon_bbox(outer_polygon, rgb.shape)
            except ValueError as exc:
                raise SystemExit(f"Invalid ROI polygon: {exc}") from exc
            _save_roi_visuals(rgb, detection_rgb, roi_polygon, base, blur_info)
        try:
            sharp, grid_overlay, auto_calibration = _calibrate_with_optional_roi(
                rgb, detection_rgb, args.grid_checkpoint, board_size, args.grid_threshold,
                crop_roi, base, roi_polygon=roi_polygon,
                rectified_first=float(model.grid_first), rectified_last=float(model.grid_last),
                grid_pipeline=args.grid_pipeline,
                candidate_budget_multipliers=candidate_budget_multipliers)
            input_space = str(auto_calibration.get("grid_input_color_space", "rgb")).lower()
            preprocessing = auto_calibration.get("grid_input_preprocessing", "sRGB RGB / 255")
            print(f"[grid-runtime] model input={input_space}; preprocessing={preprocessing}; previews/debug artifacts remain RGB", flush=True)
            auto_calibration["grid_checkpoint"] = {
                "path": str(args.grid_checkpoint.expanduser().resolve()),
                "sha256": grid_sha256,
                "pipeline": args.grid_pipeline,
                "threshold": float(args.grid_threshold),
                "candidate_budget_multipliers": args.grid_candidate_budget_multipliers,
            }
            auto_calibration["state_checkpoint"] = {
                "path": str(args.checkpoint.expanduser().resolve()), "sha256": state_sha256,
            }
            if blur_info is not None:
                auto_calibration["user_roi_polygon_px"] = np.asarray(roi_polygon).tolist()
                auto_calibration["roi_blur"] = blur_info
                auto_calibration["roi_selection_semantics"] = (
                    "approximate boundary of the region kept fully sharp; not a physical board edge or grid boundary")
        except Exception as exc:
            if crop_roi is None:
                path_note = _save_failure_diagnostics(rgb, detection_rgb, args.grid_checkpoint,
                                                      board_size, args.grid_threshold, None, base, "calibration",
                                                      grid_pipeline=args.grid_pipeline,
                                                      candidate_budget_multipliers=candidate_budget_multipliers)
            else:
                path_note = (f"ROI-constrained diagnostics: {base.name}_debug-roi-constrained-crop-*; "
                             f"polygon/blur preview: {base.name}_roi-selected.png, "
                             f"{base.name}_grid-input-blurred-outside-roi.png and {base.name}_roi.json")
            raise SystemExit(f"Automatic calibration failed: {exc}. Diagnostics saved: {path_note}") from exc
        blurred = cv2.GaussianBlur(sharp, (0, 0), sigmaX=args.blur_sigma, sigmaY=args.blur_sigma) if args.blur_sigma > 0 else sharp.copy()
    else:
        if args.corners is None:
            raise SystemExit("Provide --grid-checkpoint PATH (automatic) or --corners X00 Y00 X0N Y0N XNN YNN XN0 YN0")
        corners = np.asarray(args.corners, dtype=np.float32).reshape(4, 2)
        if not np.isfinite(corners).all():
            raise SystemExit("Corner coordinates must be finite")
        grid_first, grid_last = model.grid_first, model.grid_last
        dst = np.float32([[grid_first, grid_first], [grid_last, grid_first],
                          [grid_last, grid_last], [grid_first, grid_last]])
        matrix = cv2.getPerspectiveTransform(corners, dst)
        sharp = warp_perspective_rgb_no_reflection(rgb, matrix, (512, 512), interpolation=cv2.INTER_LINEAR)
        blurred = cv2.GaussianBlur(sharp, (0, 0), sigmaX=args.blur_sigma, sigmaY=args.blur_sigma) if args.blur_sigma > 0 else sharp.copy()
    # White balance is deliberately applied only after the state rectification.
    # The grid detector, ROI selection and fitted camera geometry therefore see
    # the original source pixels. The model receives the corrected RGB image
    # before the checkpoint's RGB/LAB conversion.
    sharp_unadjusted = sharp.copy()
    try:
        sharp, white_balance_info = adaptive_white_balance_rgb(
            sharp_unadjusted, board_size, float(model.grid_first), float(model.grid_last),
            args.white_balance_temperature)
    except (ValueError, FloatingPointError) as exc:
        raise SystemExit(f"Adaptive white-balance preprocessing failed: {exc}") from exc
    if white_balance_info.get("enabled"):
        print(
            f"[white-balance] target={args.white_balance_temperature} K; "
            f"board median RGB={white_balance_info['estimate']['source_surface_median_encoded_rgb_0_255']}; "
            f"linear RGB gains={white_balance_info['linear_srgb_gains']}; "
            f"raw channel ratio={white_balance_info['estimated_channel_gain_ratio']:.3f}; "
            f"applied channel ratio={white_balance_info['applied_channel_gain_ratio']:.3f}/"
            f"{white_balance_info['maximum_channel_gain_ratio']:.2f}; "
            f"shadow protection=on",
            flush=True,
        )
    else:
        print("[white-balance] disabled; using unmodified Production-A rectification", flush=True)
    if use_blurred_view:
        # The blurred view, when required by an older checkpoint, must be
        # derived from the same white-balanced sharp view.
        blurred = (cv2.GaussianBlur(sharp, (0, 0), sigmaX=args.blur_sigma, sigmaY=args.blur_sigma)
                   if args.blur_sigma > 0 else sharp.copy())
    views = [sharp]
    if use_blurred_view:
        views.append(blurred)
    x = np.concatenate(views, axis=2).astype(np.float32) / 255.0
    tensor = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)
    try:
        tensor = convert_input_color(tensor, color_space)
    except ValueError as exc:
        raise SystemExit(f"Checkpoint requests unsupported image preprocessing: {exc}") from exc
    geometry_tensor = None
    if model.geometry_channels:
        geometry_schema = int(getattr(model, "geometry_schema_version", 1))
        if model.geometry_channels not in (8, 12):
            raise SystemExit(f"Unsupported checkpoint geometry feature count: {model.geometry_channels}")
        if geometry_schema in (2, 3) and model.geometry_channels != 8:
            raise SystemExit(f"Geometry schema v{geometry_schema} requires an eight-channel checkpoint")
        if auto_calibration is not None:
            # The fitted homography maps the ideal (undistorted) board grid to
            # the 512px canvas. Brown-Conrady terms describe the source lens warp.
            grid_xy = np.asarray(auto_calibration.get("fitted_grid_points_canvas_xy"), dtype=np.float64)
            if geometry_schema in (2, 3):
                h_ideal = np.asarray(auto_calibration.get(
                    "homography_undistorted_grid_to_image_canvas"), dtype=np.float64)
                lens = auto_calibration.get("brown_conrady_distortion", {})
                geometry = projection_geometry_features(
                    grid_xy, 512, 512, homography_undistorted=h_ideal,
                    distortion=lens, principal_point=(256.0, 256.0),
                    distortion_center=(256.0, 256.0), distortion_scale=256.0,
                    schema_version=geometry_schema)
            else:
                geometry = projection_geometry_features(
                    grid_xy, 512, 512, schema_version=geometry_schema)[:model.geometry_channels]
            geometry_source = "detected_fitted_grid_homography_and_lens_fit"
        else:
            # Manual four-corner calibration has no lens-distortion fit. Build
            # the source-image grid homography from the inverse warp and the
            # canonical regularly spaced grid coordinates.
            grid_axis = np.linspace(float(model.grid_first), float(model.grid_last), board_size)
            gy, gx = np.meshgrid(grid_axis, grid_axis, indexing="ij")
            canonical_xy = np.stack((gx, gy), axis=-1).astype(np.float64).reshape(1, -1, 2)
            source_xy = cv2.perspectiveTransform(canonical_xy, np.linalg.inv(matrix).astype(np.float64))
            grid_xy = source_xy.reshape(board_size, board_size, 2)
            if geometry_schema in (2, 3):
                grid_pitch = (float(model.grid_last) - float(model.grid_first)) / (board_size - 1)
                grid_to_canonical = np.asarray([[grid_pitch, 0.0, float(model.grid_first)],
                                                 [0.0, grid_pitch, float(model.grid_first)],
                                                 [0.0, 0.0, 1.0]], dtype=np.float64)
                h_ideal = np.linalg.inv(matrix.astype(np.float64)) @ grid_to_canonical
                geometry = projection_geometry_features(
                    grid_xy, rgb.shape[1], rgb.shape[0],
                    homography_undistorted=h_ideal, schema_version=geometry_schema)
            else:
                geometry = projection_geometry_features(
                    grid_xy, rgb.shape[1], rgb.shape[0], schema_version=geometry_schema)[:model.geometry_channels]
            geometry_source = "manual_four_corner_homography"
        geometry_tensor = torch.from_numpy(geometry).unsqueeze(0)
        if auto_calibration is not None:
            auto_calibration["state_model_projection_geometry"] = {
                "source": geometry_source,
                "schema_version": geometry_schema,
                "feature_names": list(
                    GEOMETRY_FEATURE_NAMES_BY_SCHEMA[geometry_schema][:model.geometry_channels]),
                "raised_center_displacement_cells": {
                    "col_min": float(np.min(geometry[4])),
                    "col_max": float(np.max(geometry[4])),
                    "row_min": float(np.min(geometry[5])),
                    "row_max": float(np.max(geometry[5])),
                    "magnitude_median": float(np.median(geometry[6])),
                    "magnitude_p95": float(np.percentile(geometry[6], 95)),
                    "magnitude_max": float(np.max(geometry[6])),
                } if geometry_schema in (2, 3) and model.geometry_channels >= 7 else None,
                "note": ("Schema v3 estimates intrinsics from orthogonal grid vanishing points and predicts signed raised-centre displacement components and magnitude in rectified grid-cell units for a stone centre 0.15 cell above the board. Ground and raised points are projected through the same decomposed camera pose before their relative rectified displacement is computed, preventing homography/pose residual from being mistaken for stone parallax. parallax_solution_valid indicates whether the grid-derived pinhole solution was computable under the documented assumptions; it is not a statistical confidence score. No Blender camera-pose metadata is used."
                         if geometry_schema == 3 else
                         "Schema v2 uses the same physical projection with unit displacement direction and soft-normalized magnitude."
                         if geometry_schema == 2 else
                         "Legacy schema v1 local grid-projection features."),
            }
    model.eval()
    with torch.inference_mode():
        if model.geometry_channels:
            state_logits, occlusion_logits = model(tensor, geometry_tensor)
        else:
            state_logits, occlusion_logits = model(tensor)
        probs = torch.softmax(state_logits, dim=1)[0].permute(1, 2, 0).cpu().numpy()
        occlusion_probs = torch.sigmoid(occlusion_logits)[0].cpu().numpy()
        pred = probs.argmax(axis=2).astype(np.uint8)
    symbols = {0: ".", 1: "X", 2: "O"}
    raw_rows = ["".join(symbols[int(v)] for v in row) for row in pred]
    state_conf = probs.max(axis=2)
    occlusion_uncertain = occlusion_probs >= args.occlusion_threshold
    low_state_confidence = state_conf < args.min_state_confidence
    uncertain = occlusion_uncertain | low_state_confidence
    safe_rows = ["".join("?" if uncertain[r, c] else symbols[int(pred[r, c])]
                         for c in range(board_size)) for r in range(board_size)]
    (base.with_suffix(".txt")).write_text("\n".join(safe_rows) + "\n", encoding="utf-8")
    (base.with_name(base.name + "_raw.txt")).write_text("\n".join(raw_rows) + "\n", encoding="utf-8")
    (base.with_name(base.name + "_occlusion.txt")).write_text(
        "\n".join("".join("!" if occlusion_uncertain[r, c] else "." for c in range(board_size)) for r in range(board_size)) + "\n",
        encoding="utf-8")
    cv2.imwrite(str(base.with_name(base.name + "_rectified.png")), cv2.cvtColor(sharp, cv2.COLOR_RGB2BGR))
    if white_balance_info.get("enabled"):
        cv2.imwrite(str(base.with_name(base.name + "_rectified_unadjusted.png")),
                    cv2.cvtColor(sharp_unadjusted, cv2.COLOR_RGB2BGR))
    white_balance_report = {
        "rectification": (
            "Production 19.34.3 fitted-grid 512px remap"
            if auto_calibration is not None
            else "Legacy four-corner 512px perspective remap"
        ),
        "model_color_space": color_space,
        "target_temperature_kelvin": int(args.white_balance_temperature),
        **white_balance_info,
    }
    base.with_name(base.name + "_white_balance.json").write_text(
        json.dumps(white_balance_report, indent=2), encoding="utf-8")
    if auto_calibration is not None:
        auto_calibration["state_white_balance"] = white_balance_report
    grid_inference = _grid_inference_module(args.grid_pipeline)
    rectified_with_grid = grid_inference.draw_rectified_grid_overlay(
        sharp, board_size, first=float(model.grid_first), last=float(model.grid_last))
    cv2.imwrite(str(base.with_name(base.name + "_rectified_with_grid.png")),
                cv2.cvtColor(rectified_with_grid, cv2.COLOR_RGB2BGR))
    if grid_overlay is not None:
        cv2.imwrite(str(base.with_name(base.name + "_grid-detections.png")), cv2.cvtColor(grid_overlay, cv2.COLOR_RGB2BGR))
    if auto_calibration is not None:
        base.with_name(base.name + "_calibration.json").write_text(json.dumps(auto_calibration, indent=2), encoding="utf-8")
    overlay = _draw_state_prediction_overlay(
        sharp, pred, float(model.grid_first), float(model.grid_last),
        occlusion_uncertain, low_state_confidence,
        geometry_tensor[0].cpu().numpy() if geometry_tensor is not None else None,
        bool(getattr(model, "patch_displacement_enabled", False)))
    cv2.imwrite(str(base.with_name(base.name + "_overlay.png")), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    occ_vis = np.clip(occlusion_probs * 255, 0, 255).astype(np.uint8)
    occ_vis = cv2.resize(occ_vis, (512, 512), interpolation=cv2.INTER_NEAREST)
    occ_vis = cv2.applyColorMap(occ_vis, cv2.COLORMAP_MAGMA)
    cv2.imwrite(str(base.with_name(base.name + "_occlusion.png")), occ_vis)
    conf = state_conf
    print("Predicted board (X=black, O=white, .=empty, ?=low confidence or occlusion risk):")
    print("\n".join(safe_rows))
    print(f"Mean per-intersection max state probability: {float(conf.mean()):.3f}")
    print(f"Board size: {board_size}x{board_size}")
    print(f"Adaptive white-balance target: {args.white_balance_temperature} K" if args.white_balance_temperature else "Adaptive white balance: disabled")
    print(f"Potentially occluded empty intersections: {int(occlusion_uncertain.sum())}/{board_size * board_size} (threshold={args.occlusion_threshold:.2f})")
    print(f"Low-confidence state predictions: {int(low_state_confidence.sum())}/{board_size * board_size} (threshold={args.min_state_confidence:.2f})")
    print(f"Files: {base.with_suffix('.txt')}, {base.name}_raw.txt, {base.name}_overlay.png, {base.name}_occlusion.png, {base.name}_rectified_with_grid.png, {base.name}_white_balance.json")
    if auto_calibration is not None:
        print(f"Automatic calibration: {base.name}_calibration.json; grid detections: {base.name}_grid-detections.png")


if __name__ == "__main__":
    main()
