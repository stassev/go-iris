# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations
import json
import sys
from pathlib import Path

import cv2
import numpy as np

TRAINING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING))
from ensure_pipeline_assets import raw_size_inventory, raw_size_inventory_detailed, prepared_inventory
from go_vision.framing import RECTIFIED_SIZE


def write_png(path: Path, width: int, height: int, value: int = 140) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((height, width, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def test_raw_inventory_rejects_empty_files_and_minimal_metadata(tmp_path):
    size_root = tmp_path / "train-raw" / "size-9"
    for folder in ("images", "labels", "occlusion", "meta"):
        (size_root / folder).mkdir(parents=True)
    stem = "board_000000"
    (size_root / "images" / f"{stem}.png").write_bytes(b"")
    (size_root / "labels" / f"{stem}.npy").write_bytes(b"")
    (size_root / "occlusion" / f"{stem}.npy").write_bytes(b"")
    (size_root / "meta" / f"{stem}.json").write_text('{"board_size":9}', encoding="utf-8")
    valid, counts = raw_size_inventory(size_root)
    assert not valid
    assert counts == {"images": 1, "labels": 1, "occlusion": 1, "meta": 1}
    valid, _counts, errors = raw_size_inventory_detailed(size_root)
    assert not valid and errors and "board_000000" in errors[0]


def test_raw_inventory_decodes_png_and_validates_arrays(tmp_path):
    size_root = tmp_path / "train-raw" / "size-9"
    stem = "board_000000"
    write_png(size_root / "images" / f"{stem}.png", 96, 64)
    (size_root / "labels").mkdir(parents=True)
    (size_root / "occlusion").mkdir(parents=True)
    (size_root / "meta").mkdir(parents=True)
    np.save(size_root / "labels" / f"{stem}.npy", np.zeros((9, 9), dtype=np.uint8))
    np.save(size_root / "occlusion" / f"{stem}.npy", np.zeros((9, 9), dtype=np.uint8))
    meta = {"size": 9, "width": 96, "height": 64, "seed": 12345,
            "render_engine": "cycles", "samples": 12,
            "generation_profile": "normal", "difficulty_profile": "normal"}
    (size_root / "meta" / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")
    valid, _ = raw_size_inventory(size_root)
    assert valid
    np.save(size_root / "labels" / f"{stem}.npy", np.full((9, 9), 3, dtype=np.uint8))
    valid, _ = raw_size_inventory(size_root)
    assert not valid


def test_raw_inventory_accepts_half_stone_color_share_rounding_from_completed_v19343_run(tmp_path):
    """The bootstrap validator must agree with the renderer's integer rounding policy."""
    from state_policy import (DENSITY_POLICY_VERSION, sample_white_crowded_state,
                              state_chain_stats)

    size = 9
    # This is the exact ordinary-corpus seed that produced 36 white stones out
    # of 56 occupied intersections (64.286%), just 0.286 percentage points
    # above the continuous 64% upper bound due to rounding to whole stones.
    sample_seed = 20261028 + size * 100_003 + 6 * 700_001 + 15 * 104729
    state = sample_white_crowded_state(size, np.random.default_rng(sample_seed))
    occupied = int(np.count_nonzero(state))
    black_count = int(np.count_nonzero(state == 1))
    white_count = int(np.count_nonzero(state == 2))
    assert occupied == 56 and white_count == 36

    size_root = tmp_path / "train-raw" / "size-9"
    stem = "board_000015"
    write_png(size_root / "images" / f"{stem}.png", 96, 64)
    (size_root / "labels").mkdir(parents=True, exist_ok=True)
    (size_root / "occlusion").mkdir(parents=True, exist_ok=True)
    (size_root / "meta").mkdir(parents=True, exist_ok=True)
    np.save(size_root / "labels" / f"{stem}.npy", state.astype(np.uint8))
    np.save(size_root / "occlusion" / f"{stem}.npy", np.zeros((size, size), dtype=np.uint8))
    meta = {
        "size": size, "width": 96, "height": 64, "seed": sample_seed,
        "render_engine": "cycles", "samples": 12,
        "generation_profile": "white-crowded", "difficulty_profile": "white-crowded",
        "density_policy_version": DENSITY_POLICY_VERSION,
        "board_density_percent": 100.0 * occupied / (size * size),
        "black_density_percent": 100.0 * black_count / (size * size),
        "white_density_percent": 100.0 * white_count / (size * size),
        "dominant_color_share_of_occupied": max(black_count, white_count) / occupied,
        **{f"board_{key}": value for key, value in state_chain_stats(state).items()},
    }
    (size_root / "meta" / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")

    valid, counts = raw_size_inventory(size_root)
    assert valid, counts
    valid, counts, errors = raw_size_inventory_detailed(size_root)
    assert valid and counts["images"] == 1 and errors == []


def _make_prepared_sample(base: Path, size: int, split: str, stem: str) -> None:
    split_root = base / "prepared" / f"size-{size}" / split
    write_png(split_root / "grid_images" / f"{stem}.png", 160, 120)
    write_png(split_root / "sharp" / f"{stem}.png", RECTIFIED_SIZE, RECTIFIED_SIZE)
    write_png(split_root / "blurred" / f"{stem}.png", RECTIFIED_SIZE, RECTIFIED_SIZE, 135)
    (split_root / "labels").mkdir(parents=True, exist_ok=True)
    (split_root / "occlusion").mkdir(parents=True, exist_ok=True)
    (split_root / "meta").mkdir(parents=True, exist_ok=True)
    np.save(split_root / "labels" / f"{stem}.npy", np.zeros((size, size), dtype=np.uint8))
    np.save(split_root / "occlusion" / f"{stem}.npy", np.zeros((size, size), dtype=np.uint8))
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    points = np.stack([xx, yy], axis=-1)
    meta = {"board_size": size, "grid_image_width_px": 160,
            "grid_image_height_px": 120, "grid_points_distorted_full_frame_px": points.tolist(),
            "grid_roi_mode": "full-frame", "grid_image_is_full_frame_source": True,
            "camera_effects": {"exposure_ev": -0.2}}
    (split_root / "meta" / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")


def _write_dataset_summary(size_root: Path, size: int, *, challenge: bool, counts: dict[str, int]) -> None:
    size_root.mkdir(parents=True, exist_ok=True)
    summary = {"board_size": size, "images": sum(counts.values()), "splits": counts,
               "challenge_set_all_test": challenge, "grid_only": False,
               "camera_effects": True, "grid_roi_mode": "full-frame"}
    (size_root / "dataset_summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _make_full_prepared_corpus(raw: Path, prepared: Path, *, challenge: bool = False) -> None:
    counts = {"train": 0, "val": 0, "test": 10} if challenge else {"train": 8, "val": 1, "test": 1}
    for size in (9, 13, 19):
        raw_partition = "challenge-raw" if challenge else "train-raw"
        raw_size = raw / raw_partition / f"size-{size}" / "images"
        raw_size.mkdir(parents=True, exist_ok=True)
        index = 0
        for split, count in counts.items():
            for _ in range(count):
                stem = f"board_{size}_{index:03d}"
                write_png(raw_size / f"{stem}.png", 32, 32)
                _make_prepared_sample(prepared, size, "test" if challenge else split, stem)
                index += 1
        _write_dataset_summary(prepared / "prepared" / f"size-{size}", size,
                               challenge=challenge, counts=counts)


def test_prepared_inventory_rejects_corrupt_prepared_arrays_and_accepts_complete_assets(tmp_path):
    raw = tmp_path / "raw"
    prepared = tmp_path / "prepared-root"
    _make_full_prepared_corpus(raw, prepared)
    valid, details = prepared_inventory(prepared, raw, challenge=False)
    assert valid, details
    bad = prepared / "prepared" / "size-13" / "val" / "labels" / "board_13_008.npy"
    bad.write_bytes(b"")
    valid, details = prepared_inventory(prepared, raw, challenge=False)
    assert not valid
    assert "board_13_008" in details["13/val"]["invalid_samples"]


def test_prepared_inventory_rejects_unbalanced_splits_and_wrong_summary(tmp_path):
    raw = tmp_path / "raw"
    prepared = tmp_path / "prepared-root"
    _make_full_prepared_corpus(raw, prepared)
    # The files are all readable and every raw item appears once, but the split
    # contract is violated: move the validation sample into train.
    size_root = prepared / "prepared" / "size-9"
    val_sample = size_root / "val"
    train_root = size_root / "train"
    for folder in ("grid_images", "sharp", "blurred", "labels", "occlusion", "meta"):
        source = next((val_sample / folder).glob("board_*"))
        target = train_root / folder / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        source.replace(target)
    valid, details = prepared_inventory(prepared, raw, challenge=False)
    assert not valid
    assert details["9/actual_split_counts"] == {"train": 9, "val": 0, "test": 1}

    # Restore the valid split, then change the summary to claim grid-only data.
    _make_full_prepared_corpus(raw, prepared)
    summary_path = prepared / "prepared" / "size-19" / "dataset_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["grid_only"] = True
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    valid, details = prepared_inventory(prepared, raw, challenge=False)
    assert not valid
    assert details["19/summary"]["valid"] is False


def test_prepared_inventory_requires_challenge_to_be_all_test(tmp_path):
    raw = tmp_path / "raw"
    prepared = tmp_path / "challenge-prepared"
    _make_full_prepared_corpus(raw, prepared, challenge=True)
    valid, details = prepared_inventory(prepared, raw, challenge=True)
    assert valid, details
    summary_path = prepared / "prepared" / "size-9" / "dataset_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["challenge_set_all_test"] = False
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    valid, details = prepared_inventory(prepared, raw, challenge=True)
    assert not valid
    assert details["9/summary"]["valid"] is False
