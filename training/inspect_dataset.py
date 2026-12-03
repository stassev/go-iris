#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Create a contact sheet of renders with projected corners and state summaries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def rectified_grid_axis(meta: dict, board_size: int) -> tuple[np.ndarray, str]:
    """Return canonical grid centers, respecting legacy prepared-image layouts.

    v6/v7 rectified images used x=y=40+24*i. v8+ stores its centered, full-span
    geometry in each metadata file. Falling back to v8 coordinates for an old
    image creates a misleading red overlay, even though the image itself is fine.
    """
    if "rectified_grid_first_px" in meta and "rectified_grid_last_px" in meta:
        first = float(meta["rectified_grid_first_px"])
        last = float(meta["rectified_grid_last_px"])
        layout = "metadata"
    else:
        first = 40.0
        last = first + 24.0 * (int(board_size) - 1)
        layout = "legacy-v6-v7"
    return np.linspace(first, last, int(board_size), dtype=np.float32), layout


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("data/render_contact_sheet.jpg"))
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--columns", type=int, default=4)
    p.add_argument("--seed", type=int, default=22)
    p.add_argument("--kind", choices=("auto", "raw", "perspective", "grid", "sharp", "blurred"),
                   default="auto", help="Which image representation to inspect; auto prefers raw/perspective")
    p.add_argument("--max-elevation", type=float, default=None,
                   help="Only sample boards at or below this camera elevation, e.g. 35 for the low-angle subset")
    args = p.parse_args()
    kinds = {
        "raw": ("images", "board_*.png", "raw"),
        "perspective": ("perspective", "board_*.jpg", "perspective"),
        "grid": ("grid_images", "board_*.png", "grid"),
        "sharp": ("sharp", "board_*.png", "rectified"),
        "blurred": ("blurred", "board_*.png", "rectified"),
    }
    if args.kind != "auto":
        subdir, extension_pattern, image_mode = kinds[args.kind]
    else:
        subdir, extension_pattern, image_mode = "images", "board_*.png", "raw"
        if not (args.raw / subdir).is_dir():
            subdir, extension_pattern, image_mode = "perspective", "board_*.jpg", "perspective"
        if not (args.raw / subdir).is_dir():
            subdir, extension_pattern, image_mode = "sharp", "board_*.png", "rectified"

    # Accept either one prepared split/raw folder or a prepared size root. When a
    # size root is supplied, sample across train/val/test rather than silently
    # omitting the small validation/test portions (important for --limit-images QA).
    if (args.raw / subdir).is_dir():
        image_records = [
            (path, args.raw / "meta" / f"{path.stem}.json", args.raw)
            for path in sorted((args.raw / subdir).glob(extension_pattern))
        ]
    else:
        image_records = []
        for split_name in ("train", "val", "test"):
            split_root = args.raw / split_name
            image_dir = split_root / subdir
            if image_dir.is_dir():
                image_records.extend(
                    (path, split_root / "meta" / f"{path.stem}.json", split_root)
                    for path in sorted(image_dir.glob(extension_pattern))
                )
        image_records.sort(key=lambda record: record[0].as_posix())
    if not image_records:
        raise SystemExit(f"No images found under {args.raw} (representation: {subdir})")
    if args.max_elevation is not None:
        filtered = []
        for record in image_records:
            meta_path = record[1]
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if float(meta.get("camera_elevation_deg", 90.0)) <= args.max_elevation:
                    filtered.append(record)
        image_records = filtered
        if not image_records:
            raise SystemExit(f"No images at elevation <= {args.max_elevation} degrees")
    rng = np.random.default_rng(args.seed)
    if len(image_records) > args.count:
        image_records = [image_records[i] for i in sorted(
            rng.choice(len(image_records), size=args.count, replace=False))]
    thumbs = []
    thumb_w = 360; thumb_h = 300; header_h = 62
    for image_path, meta_path, split_root in image_records:
        stem = image_path.stem
        label_path = split_root / "labels" / f"{stem}.npy"
        img = Image.open(image_path).convert("RGB")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if label_path.exists():
            label = np.load(label_path)
            board_size = int(label.shape[0])
        elif image_mode == "grid":
            # Grid-only preparation intentionally omits state labels; board size
            # and exact grid coordinates are stored in the matching metadata JSON.
            board_size = int(meta.get("board_size", 0))
            if board_size not in (9, 13, 19):
                points_meta = meta.get("grid_points_distorted_crop_px") or meta.get("grid_points_distorted_px")
                board_size = int(len(points_meta)) if points_meta is not None else 0
            if board_size not in (9, 13, 19):
                raise SystemExit(f"Cannot infer board size for grid-only image {image_path}")
            label = None
        else:
            raise SystemExit(f"Missing state label required for {args.kind} contact sheet: {label_path}")
        draw = ImageDraw.Draw(img)
        line_width = max(1, img.width // 700)
        grid_points = None
        if image_mode == "rectified":
            # v8+ stores the exact canonical extent in each prepared metadata file.
            # Older v6/v7 images used a fixed 24px stride from 40px; showing v8
            # coordinates on those files makes the red GT overlay look badly shifted.
            values, overlay_layout = rectified_grid_axis(meta, board_size)
            grid_points = np.asarray([[(x, y) for x in values] for y in values], dtype=np.float32)
        else:
            # Display the actual ground-truth lattice, not a straight quadrilateral
            # between four corners. Lens distortion bends lines between corners;
            # connecting all labeled intersections shows the true curved grid.
            points = meta.get("grid_points_distorted_px")
            if points is None:
                points = meta.get("grid_points_px")
            if points is not None:
                arr = np.asarray(points, dtype=np.float32)
                if arr.shape == (board_size, board_size, 2):
                    grid_points = arr
        if grid_points is not None:
            for r in range(board_size):
                draw.line([tuple(map(float, p)) for p in grid_points[r]],
                          fill=(255, 40, 30), width=line_width)
            for c in range(board_size):
                draw.line([tuple(map(float, grid_points[r, c])) for r in range(board_size)],
                          fill=(255, 40, 30), width=line_width)
        else:
            corners = meta.get("corners_used_px", meta.get("grid_corners_px", []))
            if len(corners) == 4:
                points = [tuple(map(float, q)) for q in corners]
                draw.line(points + [points[0]], fill=(255, 40, 30), width=max(1, line_width))
        img.thumbnail((thumb_w, thumb_h - header_h), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (thumb_w, thumb_h), (245, 245, 245))
        card.paste(img, ((thumb_w-img.width)//2, header_h + (thumb_h-header_h-img.height)//2))
        d = ImageDraw.Draw(card)
        elev = float(meta.get("camera_elevation_deg", -1))
        # Grid-only datasets intentionally omit state labels. Their contact
        # sheets are still useful for reviewing the input framing and GT lattice,
        # but must not try to summarize stone occupancy from a missing label array.
        density = (float(np.count_nonzero(label)) / label.size) if label is not None else None
        size = int(board_size)
        scene_ev = float(meta.get("render_exposure_ev", 0.0))
        camera_effects = meta.get("camera_effects", {})
        camera_ev = float(camera_effects.get("exposure_ev", 0.0)) if isinstance(camera_effects, dict) else 0.0
        wood = str(meta.get("board_wood_tone", ""))
        overlay_note = (f"GT grid/{overlay_layout}" if image_mode == "rectified" else "GT grid")
        stone_note = f"stones {density:.0%}" if density is not None else "stones n/a (grid-only)"
        d.text((6, 4), f"{stem} | {size}x{size} | elev {elev:.1f}° | {stone_note} | {overlay_note}", fill=(20, 20, 20))
        d.text((6, 21), f"scene EV {scene_ev:+.1f} / camera EV {camera_ev:+.1f} | {wood}", fill=(20, 20, 20))
        luma_stats = meta.get("degraded_luma_stats", {})
        if luma_stats:
            mean_luma = float(luma_stats.get("mean_0_255", 0.0))
            p05_luma = float(luma_stats.get("p05_0_255", 0.0))
            dark_frac = 100.0 * float(luma_stats.get("fraction_below_12", 0.0))
            camera_effects = meta.get("camera_effects", {})
            blur_sigma = float(camera_effects.get("optical_blur_sigma_px", 0.0))
            res_scale = float(camera_effects.get("effective_resolution_scale", 1.0))
            d.text((6, 38), f"Luma mean/p05 {mean_luma:.0f}/{p05_luma:.0f} | <12: {dark_frac:.1f}% | blur {blur_sigma:.2f}px | res {res_scale:.2f}", fill=(20, 20, 20))
        thumbs.append(card)
    cols = max(1, args.columns)
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols*thumb_w, rows*thumb_h), (210, 210, 210))
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((i % cols)*thumb_w, (i // cols)*thumb_h))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=90)
    print(f"Wrote {args.out} with {len(thumbs)} renders")


if __name__ == "__main__":
    main()
