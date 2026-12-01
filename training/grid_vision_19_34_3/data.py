# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from go_vision.color import convert_input_color
from .roi_simulation import ROI_SCENARIOS, production_roi_preprocess, sample_roi_scenario
from .roi_training_cache import (get_or_create_roi_view, default_cache_root,
                                 stable_roi_scenario, balanced_roi_scenario,
                                 ROI_SCENARIOS as CACHED_ROI_SCENARIOS)

INPUT_SIZE = 512
HEATMAP_SIZE = 256
HEATMAP_SIGMA = 1.35
SIZE_TO_CLASS = {9: 0, 13: 1, 19: 2}


def letterbox_rgb(rgb: np.ndarray, size: int = INPUT_SIZE, fill: int = 18):
    """Resize full perspective image to a square without changing its aspect ratio."""
    h, w = rgb.shape[:2]
    if h < 2 or w < 2:
        raise ValueError(f"Invalid image shape {rgb.shape}")
    scale = min(size / float(w), size / float(h))
    rw = max(1, int(round(w * scale)))
    rh = max(1, int(round(h * scale)))
    resized = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    left = (size - rw) // 2
    top = (size - rh) // 2
    canvas = np.full((size, size, 3), fill, dtype=np.uint8)
    canvas[top:top + rh, left:left + rw] = resized
    return canvas, {"scale": scale, "left": left, "top": top, "resized_width": rw,
                    "resized_height": rh, "source_width": w, "source_height": h,
                    "canvas_size": size}


def map_points_to_canvas(points, transform):
    points = np.asarray(points, dtype=np.float32)
    result = points.copy()
    result[..., 0] = points[..., 0] * transform["scale"] + transform["left"]
    result[..., 1] = points[..., 1] * transform["scale"] + transform["top"]
    return result


def make_targets(points_canvas: np.ndarray, board_size: int):
    """Build an intersection heatmap and normalized row/column coordinate fields."""
    hm_size = HEATMAP_SIZE
    pts = np.asarray(points_canvas, dtype=np.float32) / (INPUT_SIZE / hm_size)
    heat = np.zeros((hm_size, hm_size), dtype=np.float32)
    row_num = np.zeros_like(heat)
    col_num = np.zeros_like(heat)
    weight_sum = np.zeros_like(heat)
    sigma = HEATMAP_SIGMA
    radius = int(np.ceil(3 * sigma))
    for r in range(board_size):
        for c in range(board_size):
            x, y = pts[r, c]
            # Only intersections whose centres are actually present in the
            # post-crop model input are detector positives. A clipped tail of a
            # Gaussian for an off-frame centre would train the model to emit a
            # peak that validation correctly cannot count as a visible GT point.
            if (not np.isfinite(x + y) or x < 0.0 or y < 0.0
                    or x >= hm_size or y >= hm_size):
                continue
            cx, cy = float(x), float(y)
            x0 = max(0, int(np.floor(cx)) - radius)
            x1 = min(hm_size, int(np.floor(cx)) + radius + 1)
            y0 = max(0, int(np.floor(cy)) - radius)
            y1 = min(hm_size, int(np.floor(cy)) + radius + 1)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma * sigma)).astype(np.float32)
            heat[y0:y1, x0:x1] = np.maximum(heat[y0:y1, x0:x1], g)
            row_num[y0:y1, x0:x1] += g * (r / max(board_size - 1, 1))
            col_num[y0:y1, x0:x1] += g * (c / max(board_size - 1, 1))
            weight_sum[y0:y1, x0:x1] += g
    valid = weight_sum > 1e-7
    row_map = np.zeros_like(heat)
    col_map = np.zeros_like(heat)
    row_map[valid] = row_num[valid] / weight_sum[valid]
    col_map[valid] = col_num[valid] / weight_sum[valid]
    return heat[None], row_map[None], col_map[None]


class GridDataset(Dataset):
    """Read mixed 9/13/19 datasets from prepared/size-N/{split}/grid_images."""
    def __init__(self, prepared_root, split="train", augment=False, limit=0, *,
                 production_roi=False, roi_probability=1.0,
                 fixed_roi_scenario="balanced", roi_seed=193503,
                 roi_scenario=None, roi_cache_dir=None, color_space="rgb"):
        self.root = Path(prepared_root)
        self.split = split
        self.augment = bool(augment)
        self.production_roi = bool(production_roi)
        self.roi_probability = float(roi_probability)
        self.fixed_roi_scenario = str(fixed_roi_scenario)
        self.roi_scenario = roi_scenario
        self.roi_cache_dir = Path(roi_cache_dir).expanduser() if roi_cache_dir else default_cache_root()
        self.color_space = str(color_space).strip().lower()
        if self.color_space not in ("rgb", "lab"):
            raise ValueError(f"Unsupported grid-training color space {color_space!r}; choose 'rgb' or 'lab'")
        self.roi_cycle = bool(self.production_roi and self.augment and self.roi_scenario == "cycle")
        self.epoch = 0
        self.roi_seed = int(roi_seed)
        if not 0.0 <= self.roi_probability <= 1.0:
            raise ValueError("roi_probability must be between 0 and 1")
        if self.fixed_roi_scenario not in (*ROI_SCENARIOS, "balanced"):
            raise ValueError(f"fixed_roi_scenario must be one of {ROI_SCENARIOS} or 'balanced'")
        self.records = []
        for size_root in sorted(self.root.glob("size-*")):
            if not size_root.is_dir():
                continue
            split_root = size_root / split
            images = split_root / "grid_images"
            metas = split_root / "meta"
            if not images.is_dir():
                continue
            for image_path in sorted(images.glob("board_*.png")):
                meta_path = metas / f"{image_path.stem}.json"
                if not meta_path.exists():
                    continue
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    pts = np.asarray(meta.get("grid_points_distorted_px"), dtype=np.float32)
                    size = int(meta.get("board_size", meta.get("size", 0)))
                    if size not in SIZE_TO_CLASS or pts.shape != (size, size, 2):
                        continue
                    self.records.append((image_path, meta_path, size))
                except (OSError, ValueError, TypeError):
                    continue
        if not self.records:
            raise FileNotFoundError(
                f"No grid training examples found beneath {self.root} for split={split}. "
                "Run generate_curriculum.py and reprepare_existing_raw.py to create prepared/.../grid_images and grid point metadata.")
        if limit > 0 and len(self.records) > limit:
            rng = np.random.default_rng(1701)
            ids = sorted(rng.choice(len(self.records), size=limit, replace=False).tolist())
            self.records = [self.records[i] for i in ids]
        if self.production_roi and self.augment and self.roi_scenario in ("single", "all", "random", "sampled", "cycle"):
            if self.roi_scenario in ("all", "cycle") and not self.augment:
                raise ValueError("Production ROI scenario cycling requires augment=True")
            if not self.augment:
                raise ValueError("Production ROI phase training requires augment=True")
            if self.roi_probability != 1.0:
                raise ValueError("Production ROI training is mandatory for every example; roi_probability must be 1.0")
            expanded = []
            built = hits = 0
            total_sources = len(self.records)
            full_mode = self.roi_scenario in ("all", "cycle")
            views_per_source = len(CACHED_ROI_SCENARIOS) if full_mode else 1
            print(f"[roi-cache] prewarming {split}: {total_sources} source images x "
                  f"{views_per_source} scenario(s) per image; mode={'all-five-cycle' if self.roi_scenario == 'cycle' else ('all-five-expanded' if full_mode else 'single-stable-random')}; "
                  f"root={self.roi_cache_dir}", flush=True)
            for source_index, (image_path, meta_path, size) in enumerate(self.records, 1):
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (meta.get("grid_roi_mode") != "full-frame"
                        or meta.get("grid_image_has_outside_roi_blur") is not False
                        or meta.get("grid_image_has_preapplied_roi") is not False
                        or meta.get("grid_image_is_full_frame_source") is not True):
                    raise ValueError(f"Production ROI training requires the shared full-frame, unblurred camera-degraded source: {meta_path}")
                points = np.asarray(meta["grid_points_distorted_px"], dtype=np.float32)
                scenarios = (CACHED_ROI_SCENARIOS if full_mode else
                             (stable_roi_scenario(image_path, size),))
                used_actual_scenarios = []
                for scenario in scenarios:
                    _view, hit = get_or_create_roi_view(image_path, points, size, scenario, self.roi_cache_dir)
                    actual_scenario = str(np.asarray(_view["scenario"]).item())
                    hits += int(hit); built += int(not hit)
                    # In all-five mode, a failed requested scenario may resolve to
                    # another valid scenario. Do not duplicate that same image/view.
                    if actual_scenario not in used_actual_scenarios:
                        used_actual_scenarios.append(actual_scenario)
                        if self.roi_scenario != "cycle":
                            expanded.append((image_path, meta_path, size, actual_scenario))
                    if actual_scenario != scenario:
                        print(f"[roi-cache] scenario fallback for {image_path.name}: "
                              f"{scenario} -> {actual_scenario}", flush=True)
                if self.roi_scenario == "cycle":
                    if not used_actual_scenarios:
                        raise RuntimeError(f"No usable cached ROI scenario for {image_path}")
                    expanded.append((image_path, meta_path, size, tuple(used_actual_scenarios)))
                if source_index == 1 or source_index % 25 == 0 or source_index == total_sources:
                    print(f"[roi-cache] {split}: {source_index}/{total_sources} source images; "
                          f"{hits} cached views reused, {built} new views", flush=True)
            self.records = expanded
            print(f"[roi-cache] {len(expanded)} production ROI training samples from {total_sources} source images; "
                  f"{hits} reused, {built} generated; preview images={self.roi_cache_dir / 'previews'}; "
                  f"shared cache={self.roi_cache_dir}", flush=True)
        elif self.production_roi and self.roi_probability == 1.0:
            # Fixed validation ROI is also materialized before training begins;
            # __getitem__ only performs a disk-cache read on later epochs.
            built = hits = 0
            total_sources = len(self.records)
            print(f"[roi-cache] prewarming {split}: {total_sources} validation images; "
                  f"root={self.roi_cache_dir}", flush=True)
            for source_index, (image_path, meta_path, size) in enumerate(self.records, 1):
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if (meta.get("grid_roi_mode") != "full-frame"
                        or meta.get("grid_image_has_outside_roi_blur") is not False
                        or meta.get("grid_image_has_preapplied_roi") is not False
                        or meta.get("grid_image_is_full_frame_source") is not True):
                    raise ValueError(f"Production ROI validation requires a full-frame, unblurred source: {meta_path}")
                points = np.asarray(meta["grid_points_distorted_px"], dtype=np.float32)
                scenario = (balanced_roi_scenario(image_path, size)
                            if self.fixed_roi_scenario == "balanced" else self.fixed_roi_scenario)
                _view, hit = get_or_create_roi_view(image_path, points, size,
                                                    scenario, self.roi_cache_dir)
                hits += int(hit); built += int(not hit)
                self.records[source_index - 1] = (image_path, meta_path, size,
                                                  str(np.asarray(_view["scenario"]).item()))
                if source_index == 1 or source_index % 25 == 0 or source_index == total_sources:
                    print(f"[roi-cache] {split}: {source_index}/{total_sources} validation images; "
                          f"{hits} cached views reused, {built} new views", flush=True)
            print(f"[roi-cache] {split}: {len(self.records)} fixed production ROI validation views; "
                  f"{hits} reused, {built} generated; shared cache={self.roi_cache_dir}", flush=True)

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch: int) -> None:
        """Set augmentation epoch; single-mode ROI scenario choices remain fixed."""
        self.epoch = int(epoch)

    @staticmethod
    def _random_loose_roi(points_canvas: np.ndarray, rng: np.random.Generator,
                          width: int = INPUT_SIZE, height: int = INPUT_SIZE):
        """Random crop around the known grid, with a loose and variable margin.

        This is a training-only augmentation. The crop is based on ground-truth
        grid extents, not image-color segmentation, and all intersections remain
        visible. At inference the user may optionally supply a similarly loose ROI.
        """
        pts = np.asarray(points_canvas, dtype=np.float32).reshape(-1, 2)
        xmin, ymin = pts.min(axis=0)
        xmax, ymax = pts.max(axis=0)
        span_x = max(1.0, float(xmax - xmin))
        span_y = max(1.0, float(ymax - ymin))
        margin_x = float(rng.uniform(0.12, 0.52)) * span_x
        margin_y = float(rng.uniform(0.12, 0.52)) * span_y
        shift_x = float(rng.uniform(-0.035, 0.035)) * span_x
        shift_y = float(rng.uniform(-0.035, 0.035)) * span_y
        x0 = max(0, int(np.floor(xmin - margin_x + shift_x)))
        y0 = max(0, int(np.floor(ymin - margin_y + shift_y)))
        x1 = min(width, int(np.ceil(xmax + margin_x + shift_x)) + 1)
        y1 = min(height, int(np.ceil(ymax + margin_y + shift_y)) + 1)
        # Preserve every ground-truth intersection even for points very near a
        # frame edge, where the requested loose margin must be clipped.
        x0 = min(x0, int(np.floor(xmin)))
        y0 = min(y0, int(np.floor(ymin)))
        x1 = max(x1, int(np.ceil(xmax)) + 1)
        y1 = max(y1, int(np.ceil(ymax)) + 1)
        x0 = max(0, min(x0, width - 2)); y0 = max(0, min(y0, height - 2))
        x1 = max(x0 + 2, min(x1, width)); y1 = max(y0 + 2, min(y1, height))
        return x0, y0, x1, y1

    def __getitem__(self, index):
        record = self.records[index]
        if len(record) == 4:
            image_path, meta_path, size, scenario_spec = record
            if isinstance(scenario_spec, (tuple, list)):
                choices = tuple(scenario_spec)
                stable = int.from_bytes(
                    __import__("hashlib").sha256(f"{size}|{image_path.stem}".encode()).digest()[:4],
                    "little")
                scenario = choices[(stable + self.epoch) % len(choices)]
            else:
                scenario = scenario_spec
        else:
            image_path, meta_path, size = record
            scenario = None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        points = np.asarray(meta["grid_points_distorted_px"], dtype=np.float32)

        if self.augment:
            rng = np.random.default_rng(int(np.random.randint(0, 2**32 - 1)))
        else:
            stable = (self.roi_seed + sum((i + 1) * ord(ch)
                      for i, ch in enumerate(image_path.stem))) % (2**32)
            rng = np.random.default_rng(stable)

        use_production_roi = self.production_roi and self.roi_probability > 0.0
        if use_production_roi:
            if (meta.get("grid_roi_mode") != "full-frame"
                    or meta.get("grid_image_has_outside_roi_blur") is not False
                    or meta.get("grid_image_has_preapplied_roi") is not False
                    or meta.get("grid_image_is_full_frame_source") is not True):
                raise ValueError(
                    f"Production ROI training requires the shared full-frame, unblurred source; got {meta_path}"
                )
            if scenario is None:
                if self.augment and self.roi_scenario == "random":
                    scenario = sample_roi_scenario(rng)
                else:
                    scenario = self.fixed_roi_scenario
            view, _cache_hit = get_or_create_roi_view(
                image_path, points, size, scenario, self.roi_cache_dir)
            canvas = np.asarray(view["canvas"], dtype=np.uint8)
            canvas_points = np.asarray(view["points_model"], dtype=np.float32)
        else:
            with Image.open(image_path) as image_file:
                rgb = np.asarray(image_file.convert("RGB"), dtype=np.uint8).copy()
            canvas, full_transform = letterbox_rgb(rgb)
            full_points = map_points_to_canvas(points, full_transform)
            canvas_points = full_points
            # Preserve the legacy loose-crop augmentation for non-production callers.
            if self.augment and float(rng.random()) < 0.50:
                x0, y0, x1, y1 = self._random_loose_roi(full_points, rng)
                crop = canvas[y0:y1, x0:x1]
                canvas, crop_transform = letterbox_rgb(crop)
                points_in_crop = full_points - np.asarray([x0, y0], dtype=np.float32)
                canvas_points = map_points_to_canvas(points_in_crop, crop_transform)

        # Photometric variation is applied once, after geometric preprocessing.
        # This does not replace the camera degradation baked into the source corpus.
        heat, row_map, col_map = make_targets(canvas_points, size)
        image = canvas.astype(np.float32) / 255.0
        if self.augment:
            gain = float(rng.uniform(0.75, 1.16))
            gamma = float(rng.uniform(0.82, 1.18))
            bias = float(rng.uniform(-0.035, 0.015))
            image = np.clip(np.power(np.clip(image * gain, 0, 1), gamma) + bias, 0, 1)
        image_t = torch.from_numpy(image).permute(2, 0, 1).float().contiguous()
        # The shared ROI cache remains RGB. Apply the optional model-input
        # color transform after RGB photometric augmentation so cache entries
        # are reusable by both RGB and Lab experiments.
        image_t = convert_input_color(image_t, self.color_space).contiguous()
        # Coordinates are in the actual model input canvas, and thus match heatmap
        # output even when this training sample uses a randomly selected loose ROI.
        points_hm = canvas_points / (INPUT_SIZE / HEATMAP_SIZE)
        flat_points = np.full((19 * 19, 2), -1.0, dtype=np.float32)
        visible = (np.isfinite(points_hm).all(axis=-1)
                   & (points_hm[..., 0] >= 0.0) & (points_hm[..., 0] < HEATMAP_SIZE)
                   & (points_hm[..., 1] >= 0.0) & (points_hm[..., 1] < HEATMAP_SIZE))
        flat_points[:size * size] = np.where(visible[..., None], points_hm, -1.0).reshape(-1, 2)
        base = (image_t, torch.from_numpy(heat), torch.from_numpy(row_map),
                torch.from_numpy(col_map), torch.tensor(SIZE_TO_CLASS[size], dtype=torch.long),
                torch.from_numpy(flat_points), image_path.stem)
        return base
