#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Audit fresh raw curriculum images, metadata, labels, exposure, and board clipping.

The luminance/clipping audit samples a thumbnail of the physical board polygon; it
is diagnostic only and never rejects or deletes images.

Example:
  python audit_curriculum.py --raw-root data/go-board-v19.13/train-raw \
    --out data/go-board-v19.13/audits/train-raw-audit.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SIZES = (9, 13, 19)


def _summary(values):
    values = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if not values.size:
        return {"count": 0, "min": None, "p10": None, "median": None, "p90": None, "max": None, "mean": None}
    return {
        "count": int(values.size),
        "min": float(values.min()),
        "p10": float(np.percentile(values, 10)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }


def _board_photo_metrics(image_path: Path, meta: dict) -> dict:
    with Image.open(image_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    scale = min(1.0, 320.0 / max(h, w))
    if scale < 1.0:
        rgb = cv2.resize(rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                         interpolation=cv2.INTER_AREA)
    sh, sw = rgb.shape[:2]
    corners = meta.get("board_corners_px") or meta.get("grid_corners_px")
    mask = np.zeros((sh, sw), dtype=np.uint8)
    if corners is not None:
        pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= sw / float(w)
        pts[:, 1] *= sh / float(h)
        pts = np.round(pts).astype(np.int32)
        cv2.fillConvexPoly(mask, pts, 1)
    else:
        mask[:] = 1
    pixels = rgb[mask.astype(bool)]
    if not pixels.size:
        pixels = rgb.reshape(-1, 3)
    # Integer-weight luma approximation; values remain on the display 0..255 scale.
    luma = 0.2126 * pixels[:, 0] + 0.7152 * pixels[:, 1] + 0.0722 * pixels[:, 2]
    return {
        "board_luma_mean": float(luma.mean()),
        "board_luma_p05": float(np.percentile(luma, 5)),
        "board_luma_p50": float(np.percentile(luma, 50)),
        "board_luma_p95": float(np.percentile(luma, 95)),
        "near_white_rgb_fraction_ge_250": float(np.mean(np.all(pixels >= 250, axis=1))),
        "near_black_luma_fraction_le_8": float(np.mean(luma <= 8)),
        "sampled_board_pixels": int(pixels.shape[0]),
    }


def audit_raw_root(raw_root: Path) -> dict:
    raw_root = raw_root.expanduser().resolve()
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw root does not exist: {raw_root}")
    result = {"raw_root": str(raw_root), "sizes": {}, "notes": [
        "Brightness/clipping measures use a downscaled thumbnail and are diagnostic, not pass/fail filters.",
        "Profile counts use metadata difficulty_profile (actual render profile), not requested_profile (which may be 'challenge').",
        "underexposed/dim/very-dim profiles measure median display-referred sRGB luma inside the projected board polygon; if outside their target band, all area-light energies and world strength are scaled together and Blender rerenders up to four times.",
        "Targeted profiles include measured board thickness and wood-grain orientation metadata; baseline board thickness and grain orientation stay at the legacy settings.",
    ]}
    for size in SIZES:
        size_root = raw_root / f"size-{size}"
        images_root = size_root / "images"
        if not images_root.is_dir():
            continue
        images = sorted(images_root.glob("board_*.png"))
        profile_rows = defaultdict(list)
        all_rows = []
        missing_meta = []
        missing_labels = []
        missing_occ = []
        state_counts = np.zeros(3, dtype=np.int64)
        occ_positive = 0
        occ_files_positive = 0
        occlusion_files = 0
        for image_path in images:
            stem = image_path.stem
            meta_path = size_root / "meta" / f"{stem}.json"
            label_path = size_root / "labels" / f"{stem}.npy"
            occ_path = size_root / "occlusion" / f"{stem}.npy"
            if not meta_path.exists():
                missing_meta.append(stem)
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                missing_meta.append(stem)
                continue
            profile = str(meta.get("difficulty_profile", meta.get("generation_profile", "unknown")))
            row = {
                "profile": profile,
                "generation_profile": str(meta.get("generation_profile", "unknown")),
                "exposure_class": str(meta.get("render_exposure_class", "unknown")),
                "render_exposure_ev": meta.get("render_exposure_ev"),
                "camera_elevation_deg": meta.get("camera_elevation_deg"),
                "board_density": meta.get("board_density"),
                "board_thickness_mm": meta.get("board_thickness_mm"),
                "board_thickness_profile": meta.get("board_thickness_profile"),
                "wood_grain_orientation": meta.get("wood_grain_orientation", meta.get("board_grain_orientation")),
            }
            calibration = meta.get("board_luminance_calibration") or {}
            final_luma = calibration.get("final_board_luma") or {}
            row.update({
                "board_luma_calibration_applied": bool(calibration.get("applied", False)),
                "board_luma_calibration_target_reached": calibration.get("target_reached"),
                "board_luma_calibration_target_median": calibration.get("target_median_srgb_luma"),
                "board_luma_calibration_final_median": final_luma.get("median_srgb_luma"),
                "board_luma_calibration_multiplier": calibration.get("lighting_multiplier", 1.0),
                "board_luma_calibration_renders": calibration.get("correction_render_count", 0),
            })
            row.update(_board_photo_metrics(image_path, meta))
            profile_rows[profile].append(row)
            all_rows.append(row)
            if label_path.exists():
                label = np.load(label_path, mmap_mode="r")
                if label.ndim == 2:
                    for cls in range(3):
                        state_counts[cls] += int(np.count_nonzero(label == cls))
                else:
                    missing_labels.append(stem)
            else:
                missing_labels.append(stem)
            if occ_path.exists():
                occ = np.load(occ_path, mmap_mode="r")
                occlusion_files += 1
                pos = int(np.count_nonzero(occ))
                occ_positive += pos
                occ_files_positive += int(pos > 0)
            else:
                missing_occ.append(stem)

        by_profile = {}
        for profile, rows in sorted(profile_rows.items()):
            by_profile[profile] = {
                "images": len(rows),
                "exposure_class_counts": dict(Counter(r["exposure_class"] for r in rows)),
                "render_exposure_ev": _summary([r["render_exposure_ev"] for r in rows]),
                "camera_elevation_deg": _summary([r["camera_elevation_deg"] for r in rows]),
                "board_density": _summary([r["board_density"] for r in rows]),
                "board_thickness_mm": _summary([r["board_thickness_mm"] for r in rows]),
                "board_thickness_profile_counts": dict(Counter(str(r["board_thickness_profile"]) for r in rows)),
                "wood_grain_orientation_counts": dict(Counter(str(r["wood_grain_orientation"]) for r in rows)),
                "board_luminance_calibration": {
                    "images_calibrated": sum(bool(r["board_luma_calibration_applied"]) for r in rows),
                    "images_reaching_target": sum(r["board_luma_calibration_target_reached"] is True for r in rows),
                    "images_with_target": sum(r["board_luma_calibration_target_median"] is not None for r in rows),
                    "final_median_srgb_luma": _summary([r["board_luma_calibration_final_median"] for r in rows]),
                    "lighting_multiplier": _summary([r["board_luma_calibration_multiplier"] for r in rows if r["board_luma_calibration_target_median"] is not None]),
                    "correction_renders": _summary([r["board_luma_calibration_renders"] for r in rows if r["board_luma_calibration_target_median"] is not None]),
                },
                "board_luma_mean": _summary([r["board_luma_mean"] for r in rows]),
                "near_white_rgb_fraction_ge_250": _summary([r["near_white_rgb_fraction_ge_250"] for r in rows]),
                "near_black_luma_fraction_le_8": _summary([r["near_black_luma_fraction_le_8"] for r in rows]),
            }
        result["sizes"][str(size)] = {
            "images": len(images),
            "metadata_profiles": by_profile,
            "state_label_counts_empty_black_white": state_counts.tolist(),
            "occlusion": {"files_found": occlusion_files, "files_with_positive_points": occ_files_positive,
                          "positive_points": occ_positive},
            "missing_metadata_or_unreadable_metadata": missing_meta,
            "missing_or_invalid_labels": missing_labels,
            "missing_occlusion_files": missing_occ,
            "total_board_luma_mean": _summary([r["board_luma_mean"] for r in all_rows]),
            "total_near_white_rgb_fraction_ge_250": _summary([r["near_white_rgb_fraction_ge_250"] for r in all_rows]),
            "total_near_black_luma_fraction_le_8": _summary([r["near_black_luma_fraction_le_8"] for r in all_rows]),
        }
    result["totals"] = {
        "images": sum(v["images"] for v in result["sizes"].values()),
        "images_missing_metadata": sum(len(v["missing_metadata_or_unreadable_metadata"]) for v in result["sizes"].values()),
        "images_missing_labels": sum(len(v["missing_or_invalid_labels"]) for v in result["sizes"].values()),
        "images_missing_occlusion": sum(len(v["missing_occlusion_files"]) for v in result["sizes"].values()),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True,
                        help="Root containing size-9/size-13/size-19/images, labels, occlusion, and meta")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()
    report = audit_raw_root(args.raw_root)
    rendered = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(json.dumps({"raw_root": report["raw_root"], "totals": report["totals"],
                      "sizes": {size: {"images": data["images"],
                                       "profiles": {p: v["images"] for p, v in data["metadata_profiles"].items()},
                                       "occlusion_positive_points": data["occlusion"]["positive_points"],
                                       "missing_meta": len(data["missing_metadata_or_unreadable_metadata"]),
                                       "missing_labels": len(data["missing_or_invalid_labels"]),
                                       "missing_occlusion": len(data["missing_occlusion_files"])}
                               for size, data in report["sizes"].items()}}, indent=2))
    if args.out:
        print(f"Full curriculum audit written to {args.out}")


if __name__ == "__main__":
    main()
