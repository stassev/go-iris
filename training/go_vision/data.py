# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .geometry import (GEOMETRY_CHANNELS, GEOMETRY_CHANNELS_BY_SCHEMA,
                       GEOMETRY_SCHEMA_VERSION, fit_homography_from_grid_points,
                       projection_geometry_features)
from .color import convert_input_color
from .framing import RECTIFIED_SIZE

PROFILE_ALIASES = {
    "normal": "normal", "baseline": "normal",
    "shadow": "shadow", "oblique": "oblique", "underexposed": "underexposed",
    "dim": "dim", "very-dim": "very-dim", "very_dim": "very-dim",
    "dense-crowded": "dense-crowded", "dense": "dense-crowded",
    "crowded": "dense-crowded", "mixed-dense": "dense-crowded", "mixed-crowded": "dense-crowded",
    "white-crowded": "white-crowded", "white-dense": "white-crowded",
    "black-crowded": "black-crowded", "black-dense": "black-crowded",
}
KNOWN_PROFILES = tuple(sorted(set(PROFILE_ALIASES.values())))


def normalize_profile_name(name: str) -> str:
    key = str(name).strip().lower()
    if key not in PROFILE_ALIASES:
        raise ValueError(f"Unknown profile {name!r}; known profiles: {', '.join(KNOWN_PROFILES)}")
    return PROFILE_ALIASES[key]


def _geometry_flip_horizontal(g: torch.Tensor, schema_version: int = GEOMETRY_SCHEMA_VERSION) -> torch.Tensor:
    g = torch.flip(g, dims=(2,)).clone()
    if int(schema_version) in (2, GEOMETRY_SCHEMA_VERSION):
        # v2/v3 channels 4,5 carry parallax components in the rectified
        # col,row basis. A horizontal index reversal changes the col sign.
        g[3] *= -1.0
        g[4] *= -1.0
    elif int(schema_version) == 1:
        # v1 keeps the historical twelve-channel meaning.
        g[3] *= -1.0
        g[4] *= -1.0
        g[6] *= -1.0
        g[8] *= -1.0
        g[10] *= -1.0
    return g


def _geometry_flip_vertical(g: torch.Tensor, schema_version: int = GEOMETRY_SCHEMA_VERSION) -> torch.Tensor:
    g = torch.flip(g, dims=(1,)).clone()
    if int(schema_version) in (2, GEOMETRY_SCHEMA_VERSION):
        # A vertical index reversal changes the sign of the row component.
        g[3] *= -1.0
        g[5] *= -1.0
    elif int(schema_version) == 1:
        g[3] *= -1.0
        g[5] *= -1.0
        g[7] *= -1.0
        g[9] *= -1.0
        g[11] *= -1.0
    return g


def _geometry_rotate90_once(g: torch.Tensor, schema_version: int = GEOMETRY_SCHEMA_VERSION) -> torch.Tensor:
    """Rotate grid maps CCW and transform row/column geometry channels."""
    g = torch.rot90(g, 1, dims=(1, 2))
    old = g
    if int(schema_version) in (2, GEOMETRY_SCHEMA_VERSION):
        # In the CCW-rotated index basis: col' = row, row' = -col.
        return torch.stack((
            old[1], old[0], old[2], -old[3],
            old[5], -old[4], old[6], old[7],
        ), dim=0)
    # v1: preserve original legacy transformation for existing checkpoints.
    base = [
        old[1], old[0], old[2], -old[3],
        old[7], -old[6], old[5], -old[4],
    ]
    if old.shape[0] >= 12:
        base.extend((old[11], -old[10], old[9], -old[8]))
    return torch.stack(base, dim=0)


def _augment_geometry(g: torch.Tensor, horizontal_flip: bool,
                      vertical_flip: bool, rotations: int,
                      schema_version: int = GEOMETRY_SCHEMA_VERSION) -> torch.Tensor:
    if horizontal_flip:
        g = _geometry_flip_horizontal(g, schema_version)
    if vertical_flip:
        g = _geometry_flip_vertical(g, schema_version)
    for _ in range(rotations % 4):
        g = _geometry_rotate90_once(g, schema_version)
    return g


class BoardImageDataset(Dataset):
    def __init__(self, root, augment=False, require_geometry=False,
                 color_space="rgb", use_blurred_view=True,
                 include_profiles=None, exclude_profiles=None,
                 geometry_schema_version=GEOMETRY_SCHEMA_VERSION,
                 use_geometry=True):
        self.root = Path(root)
        self.augment = augment
        self.require_geometry = bool(require_geometry)
        self.use_geometry = bool(use_geometry)
        if self.require_geometry and not self.use_geometry:
            raise ValueError("require_geometry=True is incompatible with use_geometry=False")
        self.color_space = str(color_space).lower()
        if self.color_space not in ("rgb", "lab"):
            raise ValueError("color_space must be 'rgb' or 'lab'")
        self.use_blurred_view = bool(use_blurred_view)
        self.geometry_schema_version = int(geometry_schema_version)
        if self.geometry_schema_version not in (1, 2, GEOMETRY_SCHEMA_VERSION):
            raise ValueError(f"Unsupported geometry schema version {self.geometry_schema_version}")
        if include_profiles and exclude_profiles:
            raise ValueError("include_profiles and exclude_profiles are mutually exclusive")
        self.include_profiles = (set(normalize_profile_name(x) for x in include_profiles)
                                 if include_profiles else None)
        self.exclude_profiles = (set(normalize_profile_name(x) for x in exclude_profiles)
                                 if exclude_profiles else None)
        label_dir = self.root / "labels"
        all_stems = sorted(p.stem for p in label_dir.glob("*.npy"))
        if not all_stems:
            raise FileNotFoundError(f"No .npy board labels found in {label_dir}")
        self.profile_by_stem: dict[str, str] = {}
        self.rectified_frame_by_stem: dict[str, dict] = {}
        kept = []
        for stem in all_stems:
            meta_path = self.root / "meta" / f"{stem}.json"
            profile = "unknown"
            if meta_path.exists():
                try:
                    meta_for_profile = json.loads(meta_path.read_text(encoding="utf-8"))
                    raw_profile = meta_for_profile.get("difficulty_profile", meta_for_profile.get("generation_profile"))
                    self.rectified_frame_by_stem[stem] = {
                        "rectified_size": int(meta_for_profile.get("rectified_size", RECTIFIED_SIZE)),
                        "grid_first": float(meta_for_profile.get("rectified_grid_first_px", 68.0)),
                        "grid_last": float(meta_for_profile.get("rectified_grid_last_px", 444.0)),
                        "border_cells": (float(meta_for_profile.get("rectified_grid_border_cells_per_side",
                                                                  meta_for_profile.get("rectified_grid_border_cells")))
                                         if ("rectified_grid_border_cells_per_side" in meta_for_profile
                                             or "rectified_grid_border_cells" in meta_for_profile) else None),
                    }
                    if raw_profile is not None:
                        # Prefer difficulty_profile (the resolved profile for challenge images).
                        profile = normalize_profile_name(raw_profile) if str(raw_profile).lower() not in ("challenge", "unknown") else str(raw_profile).lower()
                except Exception as exc:
                    if self.include_profiles or self.exclude_profiles:
                        raise ValueError(f"Cannot read profile metadata from {meta_path}: {exc}") from exc
            self.profile_by_stem[stem] = profile
            if self.include_profiles is not None and profile not in self.include_profiles:
                continue
            if self.exclude_profiles is not None and profile in self.exclude_profiles:
                continue
            if (self.include_profiles or self.exclude_profiles) and profile == "unknown":
                raise ValueError(f"Cannot filter profiles because {meta_path} has no recognized generation/difficulty profile")
            kept.append(stem)
        self.stems = kept
        if not self.stems:
            requested = (f"include={sorted(self.include_profiles)}" if self.include_profiles is not None
                         else f"exclude={sorted(self.exclude_profiles or [])}")
            raise ValueError(f"Profile selection {requested} leaves no training boards in {label_dir}")
        self.class_counts = np.zeros(3, dtype=np.int64)
        self.board_size = None
        self.occlusion_positive_count = 0
        self.occlusion_labelled_count = 0
        self.geometry_by_stem: dict[str, np.ndarray] = {}
        self.rectified_size = RECTIFIED_SIZE
        self.rectified_grid_first = 68.0
        self.rectified_grid_last = 444.0
        self.rectified_border_cells = None
        self.rectified_frame_config = None
        occlusion_dir = self.root / "occlusion"
        for stem in self.stems:
            labels = np.load(label_dir / f"{stem}.npy")
            if labels.ndim != 2 or labels.shape[0] != labels.shape[1] or not np.isin(labels, (0, 1, 2)).all():
                raise ValueError(f"Invalid board labels in {label_dir / (stem + '.npy')}")
            if self.board_size is None:
                self.board_size = int(labels.shape[0])
            elif labels.shape != (self.board_size, self.board_size):
                raise ValueError(
                    f"Mixed board sizes in {label_dir}; found {labels.shape} after "
                    f"{self.board_size}x{self.board_size}. Prepare separate datasets per size.")
            self.class_counts += np.bincount(labels.reshape(-1), minlength=3)[:3]
            frame = self.rectified_frame_by_stem.get(stem)
            if frame is not None:
                current = {
                    "rectified_size": int(frame["rectified_size"]),
                    "grid_first": float(frame["grid_first"]),
                    "grid_last": float(frame["grid_last"]),
                    "border_cells": (float(frame["border_cells"])
                                     if frame["border_cells"] is not None else None),
                }
                if self.rectified_frame_config is None:
                    self.rectified_frame_config = current
                else:
                    expected = self.rectified_frame_config
                    if (current["rectified_size"] != expected["rectified_size"]
                            or abs(current["grid_first"] - expected["grid_first"]) > 1e-5
                            or abs(current["grid_last"] - expected["grid_last"]) > 1e-5
                            or ((current["border_cells"] is None) != (expected["border_cells"] is None))
                            or (current["border_cells"] is not None
                                and abs(current["border_cells"] - expected["border_cells"]) > 1e-5)):
                        raise ValueError(f"Mixed state rectification layouts in {self.root}: {expected} vs {current} at {stem}")
            occ_path = occlusion_dir / f"{stem}.npy"
            if occ_path.exists():
                occ = np.load(occ_path)
                if occ.shape != labels.shape:
                    raise ValueError(f"Occlusion shape {occ.shape} does not match labels {labels.shape}: {occ_path}")
                self.occlusion_positive_count += int(np.count_nonzero(occ))
                self.occlusion_labelled_count += int(occ.size)
            meta_path = self.root / "meta" / f"{stem}.json"
            if not self.use_geometry:
                # A true no-geometry ablation: no derived maps are loaded or
                # calculated, and the model is built without geometry weights.
                self.geometry_by_stem[stem] = np.zeros((0, labels.shape[0], labels.shape[1]), dtype=np.float32)
                continue
            geometry = None
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    grid_xy = meta.get("grid_points_distorted_full_frame_px")
                    if grid_xy is not None:
                        width = meta.get("width")
                        height = meta.get("height")
                        if width is None or height is None:
                            width = meta.get("grid_image_width_px")
                            height = meta.get("grid_image_height_px")
                        if width is not None and height is not None:
                            if self.geometry_schema_version == 1:
                                geometry = projection_geometry_features(
                                    np.asarray(grid_xy, dtype=np.float64), width, height,
                                    schema_version=1)
                            else:
                                ideal_grid_xy = meta.get("grid_points_px")
                                if ideal_grid_xy is None:
                                    raise ValueError(
                                        "physical-parallax geometry requires ideal grid_points_px in metadata to estimate "
                                        "the camera homography without using camera-pose metadata")
                                ideal_grid_xy = np.asarray(ideal_grid_xy, dtype=np.float64)
                                homography = fit_homography_from_grid_points(ideal_grid_xy)
                                effects = meta.get("camera_effects") or {}
                                geometry = projection_geometry_features(
                                    np.asarray(grid_xy, dtype=np.float64), width, height,
                                    homography_undistorted=homography,
                                    distortion=effects,
                                    principal_point=(float(width) / 2.0, float(height) / 2.0),
                                    distortion_center=((float(width) - 1.0) / 2.0,
                                                       (float(height) - 1.0) / 2.0),
                                    distortion_scale=0.5 * max(float(width), float(height)),
                                    schema_version=self.geometry_schema_version)
                            expected_geometry_channels = GEOMETRY_CHANNELS_BY_SCHEMA[self.geometry_schema_version]
                            if geometry.shape != (expected_geometry_channels, labels.shape[0], labels.shape[1]):
                                raise ValueError(f"geometry shape {geometry.shape} does not match labels {labels.shape}")
                except Exception as exc:
                    if self.require_geometry:
                        raise ValueError(f"Could not derive grid-based geometry for {meta_path}: {exc}") from exc
            if geometry is None:
                if self.require_geometry:
                    raise FileNotFoundError(
                        f"Missing projected grid-point metadata needed for geometry conditioning: {meta_path}. "
                        "Expected grid_points_distorted_full_frame_px plus source width/height. "
                        "Use the current prepared dataset or explicitly train the legacy no-geometry model."
                    )
                geometry_channels = GEOMETRY_CHANNELS_BY_SCHEMA[self.geometry_schema_version]
                geometry = np.zeros((geometry_channels, labels.shape[0], labels.shape[1]), dtype=np.float32)
            self.geometry_by_stem[stem] = geometry
        if self.rectified_frame_config is not None:
            self.rectified_size = self.rectified_frame_config["rectified_size"]
            self.rectified_grid_first = self.rectified_frame_config["grid_first"]
            self.rectified_grid_last = self.rectified_frame_config["grid_last"]
            self.rectified_border_cells = self.rectified_frame_config["border_cells"]

    def __len__(self):
        return len(self.stems)

    def _read_rgb(self, path):
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()

    def __getitem__(self, idx):
        stem = self.stems[idx]
        sharp_path = self.root / "sharp" / f"{stem}.png"
        blurred_path = self.root / "blurred" / f"{stem}.png"
        labels_path = self.root / "labels" / f"{stem}.npy"
        sharp = self._read_rgb(sharp_path)
        views = [sharp]
        if self.use_blurred_view:
            blurred = self._read_rgb(blurred_path)
            views.append(blurred)
        labels = np.load(labels_path).astype(np.int64)
        geometry = torch.from_numpy(self.geometry_by_stem[stem].copy()).float()
        occ_path = self.root / "occlusion" / f"{stem}.npy"
        if occ_path.exists():
            occlusion = np.load(occ_path).astype(np.float32)
        else:
            # Backward-compatible fallback for early datasets without this target.
            occlusion = np.zeros(labels.shape, dtype=np.float32)
        image = np.concatenate(views, axis=2)
        image = torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0)
        target = torch.from_numpy(labels)
        occ_target = torch.from_numpy(occlusion)
        if self.augment:
            horizontal_flip = bool(torch.rand(()) < 0.5)
            vertical_flip = bool(torch.rand(()) < 0.5)
            if horizontal_flip:
                image = torch.flip(image, dims=(2,))
                target = torch.flip(target, dims=(1,))
                occ_target = torch.flip(occ_target, dims=(1,))
            if vertical_flip:
                image = torch.flip(image, dims=(1,))
                target = torch.flip(target, dims=(0,))
                occ_target = torch.flip(occ_target, dims=(0,))
            k = int(torch.randint(0, 4, ()).item())
            if k:
                image = torch.rot90(image, k, dims=(1, 2))
                target = torch.rot90(target, k, dims=(0, 1))
                occ_target = torch.rot90(occ_target, k, dims=(0, 1))
            if geometry.numel():
                geometry = _augment_geometry(geometry, horizontal_flip, vertical_flip, k, self.geometry_schema_version)
            gain = torch.empty((3, 1, 1)).uniform_(0.88, 1.12)
            bias = torch.empty((3, 1, 1)).uniform_(-0.035, 0.035)
            for channel_start in range(0, image.shape[0], 3):
                image[channel_start:channel_start + 3] = (
                    image[channel_start:channel_start + 3] * gain + bias).clamp_(0, 1)
        image = convert_input_color(image, self.color_space)
        return image.contiguous(), geometry.contiguous(), target.contiguous(), occ_target.contiguous(), stem


def load_meta(root, stem):
    path = Path(root) / "meta" / f"{stem}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
