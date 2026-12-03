#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Resumable production-path ROI emulator for 19.34.3 across five click scenarios.

For each ordinary and independent challenge held-out board, read the already
camera-degraded, unrectified prepared grid_image, simulate one of five four-click
ROIs using only the four-click convex-quad rules (no pre-existing sharp-region
containment constraint), apply the exact production outside-ROI blur and 2.5%
context crop, and call auto_rectify_rgb()
with the trained grid checkpoint and the existing size-specific state checkpoint
rectification limits. Each board/scenario is independently resumable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from grid_vision_19_34_3.data import letterbox_rgb, map_points_to_canvas
from grid_vision_19_34_3.inference import auto_rectify_rgb, diagnose_grid_rgb
from grid_vision_19_34_3.roi_simulation import ROI_SCENARIOS, production_roi_preprocess
from grid_vision_19_34_3.symmetry import d4_aligned_grid_error
from go_vision.model import model_from_checkpoint


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _write_json_atomic(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


CSV_NESTED_EXCLUDED_FIELDS = {
    "calibration_report", "camera_stone_crossfit", "replay", "roi_blur",
    "failure_diagnostics", "roi_polygon_source_px",
}


def _csv_export_row(row: dict, fields: list[str]) -> dict:
    return {k: json.dumps(v) if isinstance(v, (dict, list)) else v
            for k, v in row.items() if k in fields and k not in CSV_NESTED_EXCLUDED_FIELDS}


def _prepared_image(meta_path: Path) -> Path:
    path = meta_path.parent.parent / "grid_images" / f"{meta_path.stem}.png"
    if not path.is_file():
        raise FileNotFoundError(f"Prepared camera-degraded grid_image is missing: {path}")
    return path


def _read_prepared(meta: dict, meta_path: Path):
    if meta.get("grid_image_is_unrectified") is not True:
        raise ValueError(f"Prepared image must be unrectified: {meta_path}")
    image_path = _prepared_image(meta_path)
    with Image.open(image_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
    if rgb.shape[1] != int(meta.get("grid_image_width_px", rgb.shape[1])) or rgb.shape[0] != int(meta.get("grid_image_height_px", rgb.shape[0])):
        raise ValueError(f"Prepared grid_image dimensions disagree with metadata: {image_path}")
    if (meta.get("grid_roi_mode") != "full-frame"
            or meta.get("grid_image_has_outside_roi_blur") is not False
            or meta.get("grid_image_has_preapplied_roi") is not False
            or meta.get("grid_image_is_full_frame_source") is not True):
        raise ValueError(
            f"Emulator requires the shared full-frame camera-degraded ROI source, not legacy pre-blurred/cropped data: {meta_path}. "
            "Run prepare_roi_source_corpus.py first."
        )
    return image_path, rgb


def _metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    d4 = d4_aligned_grid_error(pred, gt)
    cell_errors = np.asarray(d4["cell_errors"], dtype=np.float64)
    return {
        "raw_indexing_rmse_px": float(d4["raw_rmse"]),
        "raw_indexing_rmse_cells": float(d4["raw_cell_rmse"]),
        "d4_aligned_rmse_px": float(d4["rmse"]),
        "d4_aligned_rmse_cells": float(d4["cell_rmse"]),
        "d4_aligned_median_cells": float(d4["cell_median"]),
        "d4_aligned_p90_cells": float(d4["cell_p90"]),
        "d4_transform": d4["transform"],
        "within_0_1_cell": float(np.mean(cell_errors <= .10)),
        "within_0_25_cell": float(np.mean(cell_errors <= .25)),
        "within_0_5_cell": float(np.mean(cell_errors <= .50)),
        "cell_error_method": "per-intersection inverse local Jacobian (column/row projected basis); perspective/aspect-aware",
    }


def _save_panel(original, detector, overlay, rectified, out_path):
    h, w = original.shape[:2]
    imgs = []
    for im in (original, detector, overlay, rectified):
        if im is None:
            im = np.zeros((h, w, 3), np.uint8)
        imgs.append(cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA))
    top = np.concatenate(imgs[:2], axis=1)
    bottom = np.concatenate(imgs[2:], axis=1)
    cv2.imwrite(str(out_path), cv2.cvtColor(np.concatenate((top, bottom), axis=0), cv2.COLOR_RGB2BGR))


def _seed(*parts: str) -> int:
    raw = "|".join(parts).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "little")


def _expansion(scenario: str):
    return {"expand_03": 0.03, "expand_05": 0.05, "expand_08": 0.08,
            "corner_perturbed": 0.05, "asymmetric": None}.get(scenario)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Ordinary prepared test root with size-N/test/meta")
    p.add_argument("--challenge-data", type=Path, default=None, help="Independent challenge prepared test root")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--state-runs-root", type=Path, required=True)
    p.add_argument("--split", default="test", choices=("test",))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=.035)
    p.add_argument("--max-images", type=int, default=0,
                   help="Smoke-test maximum board count (all five scenarios per board); no completion marker")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    import torch
    torch.set_num_threads(max(1, int(args.threads)))
    try:
        torch.set_num_interop_threads(max(1, min(4, int(args.threads))))
    except RuntimeError:
        pass

    data = args.data.resolve()
    challenge_data = args.challenge_data.resolve() if args.challenge_data else None
    checkpoint = args.checkpoint.resolve()
    state_root = args.state_runs_root.resolve()
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=True)
    progress = out / "progress.jsonl"
    marker = out / "emulator_complete.json"

    source_names = (
        "analysis/grid-detector-visual-audit-tools/emulate_production_roi.py",
        "grid_vision_19_34_3/inference.py", "grid_vision_19_34_3/model.py",
        "grid_vision_19_34_3/symmetry.py", "grid_vision_19_34_3/data.py", "grid_vision_19_34_3/roi_simulation.py",
        "go_vision/model.py", "go_vision/framing.py", "image_utils.py",
        "roi_blur.py", "roi_selector.py",
    )
    source_hashes = {name: _sha(ROOT / name) for name in source_names}
    bundle_sha = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    fingerprint = {
        "checkpoint_sha256": _sha(checkpoint), "data": str(data),
        "challenge_data": str(challenge_data) if challenge_data else None,
        "split": args.split, "prepared_input_policy": "shared-v1 camera-degraded full-frame source; no prior ROI blur/crop; apply ROI once",
        "threshold": args.threshold, "roi_scenarios": list(ROI_SCENARIOS),
        "state_checkpoints": {}, "inference_implementation_sha256": bundle_sha,
        "inference_implementation_files": source_hashes,
    }
    states = {}
    for n in (9, 13, 19):
        cp = state_root / f"state-{n}" / "best.pt"
        if not cp.is_file():
            raise FileNotFoundError(f"Required existing state checkpoint is missing: {cp}")
        state_model, _payload = model_from_checkpoint(cp, map_location="cpu")
        states[n] = (float(state_model.grid_first), float(state_model.grid_last))
        fingerprint["state_checkpoints"][str(n)] = _sha(cp)
        del state_model

    inv = hashlib.sha256(); image_inv = hashlib.sha256()
    partitions = [(data, args.split, "ordinary-test")]
    if challenge_data is not None:
        partitions.append((challenge_data, "test", "challenge-test"))
    board_entries = []
    for source_root, source_split, partition_name in partitions:
        for n in (9, 13, 19):
            meta_dir = source_root / f"size-{n}" / source_split / "meta"
            if not meta_dir.is_dir():
                raise FileNotFoundError(f"Missing {partition_name} metadata: {meta_dir}")
            for mp in sorted(meta_dir.glob("board_*.json")):
                st = mp.stat()
                inv.update(f"{partition_name}/{n}/{mp.name}:{st.st_size}:{st.st_mtime_ns}\n".encode())
                meta_row = json.loads(mp.read_text(encoding="utf-8"))
                image_path = _prepared_image(mp)
                image_st = image_path.stat()
                image_inv.update(f"{partition_name}/{n}/{image_path.name}:{image_st.st_size}:{image_st.st_mtime_ns}\n".encode())
                board_entries.append((source_root, source_split, partition_name, n, mp))
    fingerprint["metadata_inventory_sha256"] = inv.hexdigest()
    fingerprint["prepared_grid_image_inventory_sha256"] = image_inv.hexdigest()
    fp_hash = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    manifest_path = out / "emulator_manifest.json"
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("fingerprint") != fp_hash:
            raise RuntimeError(f"Emulator output belongs to different code/data/checkpoint/scenarios: {out}; use a new directory")
    else:
        _write_json_atomic({"fingerprint": fp_hash, "inputs": fingerprint}, manifest_path)
    if marker.is_file():
        old = json.loads(marker.read_text(encoding="utf-8"))
        if old.get("fingerprint") == fp_hash:
            print(f"[reuse] Complete 19.34.3 five-scenario production ROI audit: {out}", flush=True)
            return 0
        raise RuntimeError(f"Emulator completion marker does not match current inputs: {marker}")

    done = {}
    if progress.is_file():
        with progress.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    if row.get("status") in ("ok", "error"):
                        # A deterministic calibration rejection is a terminal
                        # evaluation result, not unfinished work. Retrying it on
                        # every run cannot change the result and prevents a
                        # complete failure-rate report from being written.
                        done[row["sample_id"]] = row
                except Exception:
                    continue

    processed_boards = 0
    for source_root, source_split, partition_name, n, meta_path in board_entries:
        stem = meta_path.stem
        board_id = f"{n}/{partition_name}/{stem}"
        scenario_ids = [f"{board_id}/{scenario}" for scenario in ROI_SCENARIOS]
        if all(sid in done for sid in scenario_ids):
            continue
        if args.max_images and processed_boards >= args.max_images:
            break
        processed_boards += 1
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        gt = np.asarray(meta.get("grid_points_distorted_px"), np.float32)
        try:
            if gt.shape != (n, n, 2) or not np.isfinite(gt).all():
                raise ValueError("invalid grid_points_distorted_px")
            prepared_path, prepared_rgb = _read_prepared(meta, meta_path)
        except Exception as exc:
            # Preserve one failure for each scenario so the completion inventory
            # remains explicit; a repeated deterministic source failure is kept
            # as a terminal scenario result rather than retried indefinitely.
            for scenario, sid in zip(ROI_SCENARIOS, scenario_ids):
                if sid in done:
                    continue
                row = {"sample_id": sid, "board_id": board_id, "board_size": n,
                       "evaluation_partition": partition_name, "profile": str(meta.get("difficulty_profile", "unknown")),
                       "roi_scenario": scenario, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
                with progress.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, sort_keys=True) + "\n"); f.flush(); os.fsync(f.fileno())
                done[sid] = row
            continue

        for scenario, sample_id in zip(ROI_SCENARIOS, scenario_ids):
            if sample_id in done:
                continue
            row = {
                "sample_id": sample_id, "board_id": board_id, "board_size": n,
                "evaluation_partition": partition_name,
                "profile": str(meta.get("difficulty_profile", meta.get("generation_profile", "unknown"))),
                "source_split": str(meta.get("source_split", "unknown")),
                "roi_scenario": scenario, "roi_expansion_fraction": _expansion(scenario),
                "status": "error",
            }
            detector_rgb = roi_poly = bbox = rectified = overlay = None
            try:
                rng = np.random.default_rng(_seed(board_id, scenario))
                detector_rgb, roi_poly, bbox, blur_diag = production_roi_preprocess(
                    prepared_rgb, gt, scenario, rng, prepared_sharp_roi=None)
                rect_first, rect_last = states[n]
                rectified, overlay, report = auto_rectify_rgb(
                    prepared_rgb, checkpoint, expected_size=n, threshold=args.threshold,
                    roi=bbox, detection_rgb=detector_rgb, roi_polygon=roi_poly,
                    rectified_first=rect_first, rectified_last=rect_last)
                _gt_canvas, letterbox_transform = letterbox_rgb(prepared_rgb)
                gt_canvas = map_points_to_canvas(gt.reshape(-1, 2), letterbox_transform).reshape(n, n, 2)
                pred_canvas = np.asarray(report["fitted_grid_points_canvas_xy"], np.float64).reshape(n, n, 2)
                metric = _metrics(pred_canvas, gt_canvas)
                cf = report.get("camera_stone_crossfit", {})
                row.update({"status": "ok", **metric,
                    "detected_intersections": report.get("detected_intersections"),
                    "calibration_rmse_px": report.get("brown_conrady_distortion", {}).get("reprojection_rmse_px"),
                    "crossfit_mode": cf.get("mode"), "crossfit_accepted": cf.get("accepted", False),
                    "crossfit_grid_observation_count": cf.get("grid_observation_count"),
                    "crossfit_stone_peak_count": cf.get("stone_peak_count"),
                    "crossfit_used_stone_matches": cf.get("used_stone_matches"),
                    "stone_height_cells": cf.get("stone_height_cells"),
                    "stone_height_constraint": cf.get("stone_height_constraint"),
                    "row_pitch_ratio_y_over_x": cf.get("row_pitch_ratio_y_over_x"),
                    "roi_polygon_source_px": np.asarray(roi_poly).tolist(),
                    "roi_bbox_source_px": list(map(float, bbox)),
                    "roi_blur": blur_diag,
                    "camera_stone_crossfit": cf, "calibration_report": report,
                    "prepared_grid_image": str(prepared_path),
                    "prepared_camera_effects_replayed": False})
                image_dir = out / "board_overlays"; image_dir.mkdir(exist_ok=True)
                overlay_path = image_dir / f"{partition_name}-{n}-{stem}-{scenario}-overlay.png"
                if not overlay_path.is_file():
                    cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                if len(done) < 3:
                    panel_path = out / f"panel-{partition_name}-{n}-{stem}-{scenario}.jpg"
                    if not panel_path.is_file():
                        _save_panel(prepared_rgb, detector_rgb, overlay, rectified, panel_path)
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                try:
                    if detector_rgb is not None:
                        diag_overlay, heat, diag = diagnose_grid_rgb(
                            prepared_rgb, checkpoint, expected_size=n, threshold=args.threshold,
                            roi=bbox, detection_rgb=detector_rgb, roi_polygon=roi_poly)
                        dbg = out / "failures"; dbg.mkdir(exist_ok=True)
                        candidate_path = dbg / f"{partition_name}-{n}-{stem}-{scenario}-candidates.png"
                        heatmap_path = dbg / f"{partition_name}-{n}-{stem}-{scenario}-heatmap.png"
                        if not candidate_path.is_file():
                            cv2.imwrite(str(candidate_path), cv2.cvtColor(diag_overlay, cv2.COLOR_RGB2BGR))
                        if not heatmap_path.is_file():
                            cv2.imwrite(str(heatmap_path), cv2.cvtColor(heat, cv2.COLOR_RGB2BGR))
                        row["failure_diagnostics"] = diag
                except Exception as diag_exc:
                    row["diagnostic_error"] = str(diag_exc)
            with progress.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n"); f.flush(); os.fsync(f.fileno())
                done[sample_id] = row
            print(f"[{row['status']}] {sample_id} {row.get('d4_aligned_rmse_cells', row.get('error', ''))}", flush=True)

    if args.max_images:
        print(f"Smoke-limited 19.34.3 emulator: {processed_boards} board(s), five scenarios each; no completion marker.", flush=True)
        return 0

    expected_ids = []
    for _source_root, _split, partition_name, n, meta_path in board_entries:
        board_id = f"{n}/{partition_name}/{meta_path.stem}"
        expected_ids.extend(f"{board_id}/{scenario}" for scenario in ROI_SCENARIOS)
    missing = set(expected_ids) - set(done)
    if missing:
        print(f"Partial 19.34.3 emulator: {len(done)}/{len(expected_ids)} scenario records written; rerun to process missing scenarios.", flush=True)
        return 0

    rows = [done[k] for k in expected_ids]
    _write_json_atomic({"fingerprint": fp_hash, "records": rows,
                        "summary": {"scenario_records": len(rows), "success": sum(r.get("status") == "ok" for r in rows),
                                    "errors": sum(r.get("status") != "ok" for r in rows)}}, out / "all_boards.json")
    fields = sorted({k for r in rows for k in r.keys()
                     if k not in CSV_NESTED_EXCLUDED_FIELDS})
    with (out / "all_boards.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for row in rows:
            writer.writerow(_csv_export_row(row, fields))

    def summarize(groups, keys):
        records = []
        for key, group in sorted(groups.items()):
            good = [x for x in group if x.get("status") == "ok"]
            item = {k: v for k, v in zip(keys, key)}
            item.update({"scenario_records": len(group), "success": len(good),
                         "success_rate": len(good) / max(1, len(group)),
                         "median_d4_rmse_cells": float(np.median([x["d4_aligned_rmse_cells"] for x in good])) if good else None,
                         "median_within_half_cell": float(np.median([x["within_0_5_cell"] for x in good])) if good else None,
                         "crossfit_accepted": sum(bool(x.get("crossfit_accepted")) for x in good),
                         "prior_constrained_height_count": sum("prior" in str(x.get("stone_height_constraint", "")).lower() for x in good)})
            records.append(item)
        return records

    by_size_scenario = {}
    by_profile_scenario = {}
    by_scenario = {}
    for row in rows:
        by_size_scenario.setdefault((row["board_size"], row["roi_scenario"]), []).append(row)
        by_profile_scenario.setdefault((row["board_size"], row["profile"], row["roi_scenario"]), []).append(row)
        by_scenario.setdefault((row["roi_scenario"],), []).append(row)
    metrics = {
        "by_size_and_roi_scenario": summarize(by_size_scenario, ("size", "roi_scenario")),
        "by_size_profile_and_roi_scenario": summarize(by_profile_scenario, ("size", "profile", "roi_scenario")),
        "by_roi_scenario": summarize(by_scenario, ("roi_scenario",)),
        "total_scenario_records": len(rows),
        "successful": sum(r.get("status") == "ok" for r in rows),
        "errors": sum(r.get("status") != "ok" for r in rows),
        "terminal_failures_are_counted_not_retried": True,
        "roi_scenarios": list(ROI_SCENARIOS),
        "metric_note": "D4-aligned physical grid localization; raw indexing RMSE separately retained per board/scenario",
        "emulator": "shared camera-degraded full-frame grid_image -> five four-click ROI scenarios -> production outside-ROI blur -> 2.5% context crop -> production auto_rectify_rgb -> existing state-checkpoint rectification extents; no camera replay",
    }
    _write_json_atomic(metrics, out / "metrics.json")
    _write_json_atomic({"fingerprint": fp_hash, "completed": True,
                        "scenario_records": len(rows), "completed_unix": time.time()}, marker)
    print(f"Completed 19.34.3 five-scenario production-style ROI emulator: {len(rows)} scenario records; {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
