#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Render and prepare a balanced Go-board training curriculum.

Default composition across all three board sizes:
  6,667 baseline images, 3,333 targeted images (including a black-crowded share
  matched to the white-crowded share), and 1,500 independent challenge images.
The v1.7 19.34.3 launcher uses expand_curriculum.py to safely append to compatible
existing raw renders or build the complete corpus from scratch.

A normal run requires an empty output root. Pass --resume to safely continue an
interrupted run in place; existing complete renders are reused, run parameters
are checked, and suspect partial artifacts are backed up before regeneration.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from curriculum_policy import CHALLENGE_PROFILES, TARGETED_PROFILES
from state_policy import (DENSE_OCCUPANCY_BANDS, DENSE_GROUP_COUNT_BANDS,
                          DENSITY_POLICY_VERSION, DOMINANT_STONE_SHARE)

SIZES = (9, 13, 19)
TARGETED = TARGETED_PROFILES
VERSION = "19.34.2-played-endgame-density-v3-liberty-safe"


def distribute_total(total: int, buckets: Sequence[int]) -> dict[int, int]:
    """Distribute a total nearly equally across ordered integer bucket keys."""
    if not buckets:
        raise ValueError("At least one bucket is required")
    if total < 0:
        raise ValueError("Total cannot be negative")
    base, remainder = divmod(total, len(buckets))
    return {key: base + (i < remainder) for i, key in enumerate(buckets)}


def distribute_profiles(total: int, profiles: Sequence[str], size_index: int) -> dict[str, int]:
    """Balance profile counts; rotate remainders so profiles balance across sizes."""
    if not profiles:
        raise ValueError("At least one profile is required")
    if total < 0:
        raise ValueError("Total cannot be negative")
    base, remainder = divmod(total, len(profiles))
    counts = {profile: base for profile in profiles}
    if remainder:
        first = (size_index * remainder) % len(profiles)
        for offset in range(remainder):
            counts[profiles[(first + offset) % len(profiles)]] += 1
    return counts


def distribute_cycle_profiles(total: int, profiles: Sequence[str], start_index: int = 0) -> dict[str, int]:
    """Count a continuous profile cycle, supporting balanced custom totals."""
    if not profiles:
        raise ValueError("At least one profile is required")
    if total < 0 or start_index < 0:
        raise ValueError("total and start_index must be non-negative")
    counts = {profile: 0 for profile in profiles}
    for image_index in range(start_index, start_index + total):
        counts[profiles[image_index % len(profiles)]] += 1
    return counts


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True,
                   help="Output root; must be empty for a new run, or use --resume for an existing run")
    p.add_argument("--resume", action="store_true",
                   help="Continue an interrupted run in this output root, validating run settings and recent files")
    p.add_argument("--seed", type=int, default=20261028)
    p.add_argument("--blender", default="blender")
    p.add_argument("--threads", type=int, default=12,
                   help="Blender CPU threads (may be increased when resuming; does not affect run compatibility)")
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--render-engine", choices=("cycles", "eevee"), default="cycles")
    p.add_argument("--baseline-total", "--normal-total", dest="baseline_total", type=int, default=6667,
                   help="Total baseline images across all sizes (default: 6667; --normal-total is a compatibility alias)")
    p.add_argument("--targeted-total", type=int, default=3333,
                   help="Total targeted images across all sizes, including black-crowded for fresh curricula (default: 3333)")
    p.add_argument("--challenge-total", type=int, default=1500,
                   help="Independent challenge images across all sizes cycling the eight explicit hard profiles; 0 disables challenge generation (default: 1500)")
    p.add_argument("--black-crowded-total", type=int, default=None,
                   help="Black-crowded count across all sizes. For a fresh curriculum, defaults to the white-crowded count and is included within --targeted-total. When resuming a legacy curriculum, this is an additive extension count; it may be increased safely but not reduced.")
    p.add_argument("--skip-contact-sheets", action="store_true")
    p.add_argument("--render-only", action="store_true",
                   help="Render and verify the raw Blender images/labels, then stop before Python camera-effects and preparation. Useful when a separate re-preparation seed/layout is desired.")
    return p.parse_args()

def run_checked(command: list[str], description: str):
    print(f"\n[{description}]\n  {' '.join(command)}", flush=True)
    subprocess.run(command, check=True)


def count_files(directory: Path, pattern: str) -> int:
    return sum(1 for _ in directory.glob(pattern)) if directory.is_dir() else 0


def verify_raw_size(root: Path, size: int, expected: int) -> dict:
    size_root = root / f"size-{size}"
    counts = {key: count_files(size_root / folder, "board_*." + ext)
              for key, folder, ext in (
                  ("images", "images", "png"), ("labels", "labels", "npy"),
                  ("occlusion", "occlusion", "npy"), ("meta", "meta", "json"))}
    if any(value != expected for value in counts.values()):
        raise RuntimeError(
            f"Raw data count mismatch for size-{size}: expected {expected} of each image/label/occlusion/meta, got {counts}. "
            "Inspect the Blender log and partial output before retrying in a new output root.")
    return counts


def verify_prepared_size(root: Path, size: int, expected: int, challenge: bool = False) -> dict:
    """Check every prepared artifact and record actual profile counts per split.

    Empty splits are permitted for deliberately tiny QA runs, but every artifact
    directory within a split must agree on its number of examples.
    """
    from collections import Counter

    import json

    size_root = root / f"size-{size}"
    splits = ("test",) if challenge else ("train", "val", "test")
    counts = {}
    total = 0
    for split in splits:
        split_root = size_root / split
        folders = {
            "grid_images": ("grid_images", "board_*.png"),
            "sharp": ("sharp", "board_*.png"),
            "blurred": ("blurred", "board_*.png"),
            "labels": ("labels", "board_*.npy"),
            "occlusion": ("occlusion", "board_*.npy"),
            "meta": ("meta", "board_*.json"),
        }
        found = {key: count_files(split_root / folder, pattern)
                 for key, (folder, pattern) in folders.items()}
        grids = found["grid_images"]
        if any(value != grids for value in found.values()):
            raise RuntimeError(
                f"Prepared data artifact count mismatch for size-{size}/{split}: {found}. "
                "Every grid image must have matching sharp/blurred images, state/occlusion labels, and metadata.")

        profile_counts = Counter()
        for meta_path in sorted((split_root / "meta").glob("board_*.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"Invalid prepared metadata {meta_path}: {exc}") from exc
            profile = str(meta.get("difficulty_profile", meta.get("generation_profile", "unknown")))
            profile_counts[profile] += 1
        if sum(profile_counts.values()) != grids:
            raise RuntimeError(
                f"Prepared profile count mismatch for size-{size}/{split}: "
                f"{sum(profile_counts.values())} metadata records for {grids} images")
        counts[split] = {**found, "profile_counts": dict(sorted(profile_counts.items()))}
        total += grids
    if total != expected:
        raise RuntimeError(f"Prepared count mismatch for size-{size}: expected {expected}, got {total} ({counts})")
    return counts

def consecutive_ranges(indices: Sequence[int]) -> list[tuple[int, int]]:
    """Turn sorted or unsorted indices into inclusive consecutive (start, end) ranges."""
    values = sorted(set(int(i) for i in indices))
    if not values:
        return []
    ranges: list[tuple[int, int]] = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append((start, previous))
        start = previous = value
    ranges.append((start, previous))
    return ranges


def curriculum_run_config(args) -> dict:
    """Settings that affect generated content. Blender thread count is intentionally excluded."""
    return {
        "version": VERSION,
        "seed": args.seed,
        "baseline_total": args.baseline_total,
        "targeted_total": args.targeted_total,
        "challenge_total": args.challenge_total,
        "black_crowded_total": int(getattr(args, "black_crowded_total", 0) or 0),
        "black_crowded_mode": getattr(args, "black_crowded_mode", "legacy-add-on"),
        "samples": args.samples,
        "render_engine": args.render_engine,
        "render_resolution": [1280, 960],
        "sizes": list(SIZES),
        "targeted_profiles": list(TARGETED),
        "additional_training_profiles": (["black-crowded"]
            if getattr(args, "black_crowded_mode", "legacy-add-on") == "legacy-add-on"
            and int(getattr(args, "black_crowded_total", 0) or 0) else []),
        "targeted_budget_profiles": (["black-crowded"]
            if getattr(args, "black_crowded_mode", "legacy-add-on") == "targeted-budget"
            and int(getattr(args, "black_crowded_total", 0) or 0) else []),
        "grid_roi_mode": "blur-outside",
        "density_policy": DENSITY_POLICY_VERSION,
        "density_occupancy_bands_percent": {str(k): [int(v[0] * 100), int(v[1] * 100)] for k, v in DENSE_OCCUPANCY_BANDS.items()},
        "density_group_seed_count_by_size": {str(k): [int(v[0]), int(v[1])] for k, v in DENSE_GROUP_COUNT_BANDS.items()},
        "dominant_color_share_percent": [int(DOMINANT_STONE_SHARE[0] * 100), int(DOMINANT_STONE_SHARE[1] * 100)],
    }


def atomic_write_json(path: Path, data: dict) -> None:
    """Write JSON atomically so a power loss cannot leave a truncated manifest/report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}-{time.time_ns()}")
    try:
        temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, path)
    finally:
        # A failed atomic replace may leave only this uniquely named temporary file.
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


def write_run_manifest(root: Path, config: dict, phase: str, status: str,
                       threads: int, existing: dict | None = None) -> dict:
    previous = existing or {}
    manifest = {
        "config": config,
        "started_unix": previous.get("started_unix", time.time()),
        "updated_unix": time.time(),
        "phase": phase,
        "status": status,
        "last_threads": threads,
        "thread_note": "Thread count can change between resumes; content-affecting settings are stored under config.",
    }
    atomic_write_json(root / "curriculum-run.json", manifest)
    return manifest


def _config_mismatch(expected: dict, found: dict) -> list[str]:
    keys = sorted(set(expected) | set(found))
    return [key for key in keys if expected.get(key) != found.get(key)]


def _existing_black_config(root: Path) -> tuple[dict, dict, bool]:
    """Read prior mode/count for safe resume-mode inference without mutating files."""
    config: dict = {}
    summary: dict = {}
    has_provenance = False
    manifest_path = root / "curriculum-run.json"
    if manifest_path.is_file():
        has_provenance = True
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            candidate = manifest.get("config", {})
            if isinstance(candidate, dict):
                config = candidate
        except (OSError, json.JSONDecodeError):
            # The full validator below will issue the authoritative error.
            pass
    summary_path = root / "curriculum-summary.json"
    if summary_path.is_file():
        has_provenance = True
        try:
            candidate = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(candidate, dict):
                summary = candidate
        except (OSError, json.JSONDecodeError):
            pass
    return config, summary, has_provenance


def resolve_black_crowded_settings(args, root: Path, targeted_by_size: dict[int, int]) -> None:
    """Choose budget-mode for fresh runs and preserve legacy add-on semantics on resume.

    Fresh datasets include black-crowded *inside* targeted_total. Legacy runs made
    before this behavior existed keep their original profile counts; resuming them
    treats black-crowded as an additive tranche so existing file indices never shift.
    """
    old_config, old_summary, has_provenance = _existing_black_config(root) if args.resume else ({}, {}, False)
    has_existing_files = bool(args.resume and root.is_dir() and any(p.is_file() for p in root.rglob("*")))
    stored_mode = old_config.get("black_crowded_mode") or old_summary.get("black_crowded_mode")
    old_counts = old_summary.get("counts", {}) if isinstance(old_summary, dict) else {}
    old_black = int(old_config.get("black_crowded_total", old_counts.get("black_crowded_total", 0)) or 0)

    if args.resume and (has_provenance or has_existing_files) and stored_mode != "targeted-budget":
        mode = "legacy-add-on"
    elif args.resume and stored_mode == "targeted-budget":
        mode = "targeted-budget"
    else:
        mode = "targeted-budget"

    automatic_total = default_black_crowded_total(targeted_by_size)
    if args.black_crowded_total is not None:
        total = args.black_crowded_total
    elif args.resume and mode == "targeted-budget" and has_provenance:
        total = old_black
    elif args.resume and mode == "legacy-add-on":
        # Do not shrink a previously created tranche. For an older run with no
        # black-crowded images, the default adds a tranche matching white-crowded.
        total = max(old_black, automatic_total)
    else:
        total = automatic_total

    args.black_crowded_total = int(total)
    args.black_crowded_mode = mode


def _is_additive_black_crowded_extension(stored_config: dict, requested_config: dict) -> bool:
    """Allow a legacy add-on to stay the same size or grow, never shrink.

    All other content-affecting settings must match. Version and the two manifest
    fields that describe the optional add-on are ignored because older manifests
    predate the profile. Existing raw metadata is still validated for every image
    before the generator changes the manifest or launches Blender.
    """
    if requested_config.get("black_crowded_mode") != "legacy-add-on":
        return False
    # A new-format targeted-budget run cannot be reinterpreted as an add-on.
    if stored_config.get("black_crowded_mode") == "targeted-budget":
        return False
    try:
        old_count = int(stored_config.get("black_crowded_total", 0) or 0)
        new_count = int(requested_config.get("black_crowded_total", 0) or 0)
    except (TypeError, ValueError):
        return False
    if old_count < 0 or new_count <= 0 or new_count < old_count:
        return False
    ignored = {"version", "black_crowded_total", "black_crowded_mode",
               "additional_training_profiles", "targeted_budget_profiles"}
    old = {k: v for k, v in stored_config.items() if k not in ignored}
    new = {k: v for k, v in requested_config.items() if k not in ignored}
    return old == new


def validate_existing_provenance(root: Path, config: dict) -> tuple[bool, dict | None, bool]:
    """Validate run provenance, permitting a strictly additive black-crowded extension.

    A normal resume remains exact-match only. The sole exception is extending an
    otherwise identical legacy run by adding/increasing its black-crowded tranche.
    Raw per-image metadata validation follows
    this function and must still pass before any rendering/preparation changes occur.
    """
    provenance_found = False
    manifest = None
    additive_black_extension = False
    manifest_path = root / "curriculum-run.json"
    if manifest_path.is_file():
        provenance_found = True
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot safely resume: invalid run manifest {manifest_path}: {exc}") from exc
        stored_config = manifest.get("config")
        if not isinstance(stored_config, dict):
            raise RuntimeError(f"Cannot safely resume: {manifest_path} has no valid 'config' object")
        mismatch = _config_mismatch(config, stored_config)
        if mismatch:
            if _is_additive_black_crowded_extension(stored_config, config):
                additive_black_extension = True
            else:
                details = ", ".join(f"{key}: requested={config.get(key)!r}, stored={stored_config.get(key)!r}"
                                     for key in mismatch)
                raise RuntimeError("Resume settings do not match the existing run (thread count may differ; only a safe additive black-crowded extension is also permitted): " + details)

    summary_path = root / "curriculum-summary.json"
    if summary_path.is_file():
        provenance_found = True
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot safely resume: invalid summary {summary_path}: {exc}") from exc
        counts = summary.get("counts", {})
        if not additive_black_extension:
            # Older completed runs may have only a summary and no run manifest.
            # Permit identifying the same base run before per-image metadata checks.
            old_black = counts.get("black_crowded_total", 0) or 0
            if (int(config.get("black_crowded_total", 0) or 0) > 0
                    and int(old_black or 0) <= int(config.get("black_crowded_total", 0) or 0)
                    and config.get("black_crowded_mode") == "legacy-add-on"
                    and summary.get("seed") == config["seed"]
                    and counts.get("baseline_total") == config["baseline_total"]
                    and counts.get("targeted_total") == config["targeted_total"]
                    and counts.get("challenge_total") == config["challenge_total"]):
                additive_black_extension = True
        expected_counts = {
            "baseline_total": config["baseline_total"],
            "targeted_total": config["targeted_total"],
            "challenge_total": config["challenge_total"],
            "black_crowded_total": config["black_crowded_total"],
        }
        mismatches = []
        if summary.get("version") != config["version"] and not additive_black_extension:
            mismatches.append(f"version: requested={config['version']!r}, stored={summary.get('version')!r}")
        if summary.get("seed") != config["seed"]:
            mismatches.append(f"seed: requested={config['seed']!r}, stored={summary.get('seed')!r}")
        for key, value in expected_counts.items():
            if key == "black_crowded_total" and additive_black_extension and int(counts.get(key, 0) or 0) <= value:
                continue
            if counts.get(key, 0 if key == "black_crowded_total" else None) != value:
                mismatches.append(f"{key}: requested={value!r}, stored={counts.get(key)!r}")
        if mismatches:
            raise RuntimeError("Resume settings do not match the existing curriculum summary: " + "; ".join(mismatches))
    return provenance_found, manifest, additive_black_extension


def default_black_crowded_total(targeted_by_size: dict[int, int]) -> int:
    """Match the total count of white-crowded in the legacy six-profile allocation."""
    return sum(distribute_profiles(targeted_by_size[size], TARGETED, i).get("white-crowded", 0)
               for i, size in enumerate(SIZES))


def targeted_profiles_by_size(targeted_by_size: dict[int, int],
                              black_crowded_by_size: dict[int, int],
                              mode: str) -> dict[int, dict[str, int]]:
    """Return the counts for the six original profiles, holding black-crowded separate.

    In targeted-budget mode, the black-crowded count is subtracted from the
    targeted budget, while white-crowded retains its old allocation. The other
    five profiles share the remaining budget. In legacy-add-on mode, the six
    original profile allocations are unchanged.
    """
    result: dict[int, dict[str, int]] = {}
    other_profiles = tuple(p for p in TARGETED if p != "white-crowded")
    remaining_by_size: dict[int, int] = {}
    white_by_size: dict[int, int] = {}
    for size_index, size in enumerate(SIZES):
        original = distribute_profiles(targeted_by_size[size], TARGETED, size_index)
        if mode != "targeted-budget" or not black_crowded_by_size.get(size, 0):
            result[size] = original
            continue
        white_count = original["white-crowded"]
        black_count = black_crowded_by_size[size]
        remaining = targeted_by_size[size] - white_count - black_count
        if remaining < 0:
            raise ValueError(
                f"Black-crowded ({black_count}) plus white-crowded ({white_count}) exceeds "
                f"the targeted budget ({targeted_by_size[size]}) for size-{size}.")
        white_by_size[size] = white_count
        remaining_by_size[size] = remaining

    if remaining_by_size:
        # Balance the five non-crowded profiles over the *whole corpus*, not just
        # independently within each size. This yields exactly 400 each when the
        # usual 3,000-targeted/500-white/500-black composition is requested.
        running_totals = {profile: 0 for profile in other_profiles}
        for size_index, size in enumerate(SIZES):
            if size not in remaining_by_size:
                continue
            remaining = remaining_by_size[size]
            base, remainder = divmod(remaining, len(other_profiles))
            other_counts = {profile: base for profile in other_profiles}
            # Allocate extras to profiles with the fewest images so far. Rotate
            # tie-breaking by size to avoid permanently favoring early profiles.
            ordered = sorted(
                other_profiles,
                key=lambda profile: (running_totals[profile],
                                     (other_profiles.index(profile) - size_index) % len(other_profiles)))
            for profile in ordered[:remainder]:
                other_counts[profile] += 1
            for profile, count in other_counts.items():
                running_totals[profile] += count
            result[size] = {**other_counts, "white-crowded": white_by_size[size]}
    return result


def build_render_plan(root: Path, args, normal_by_size: dict[int, int],
                      targeted_by_size: dict[int, int], black_crowded_by_size: dict[int, int],
                      challenge_by_size: dict[int, int],
                      profile_counts_by_size: dict[int, dict[str, int]] | None = None) -> list[dict]:
    """Build the exact index/seed/profile plan used by the original curriculum renderer."""
    plans: list[dict] = []
    segment_id = 0
    for size_index, size in enumerate(SIZES):
        size_seed = args.seed + size * 100_003
        normal_count = normal_by_size[size]
        profile_counts = (profile_counts_by_size[size] if profile_counts_by_size is not None
                          else distribute_profiles(targeted_by_size[size], TARGETED, size_index))
        next_index = normal_count
        entries = [("normal", normal_count, 0, 0)]
        for profile_index, profile in enumerate(TARGETED):
            count = profile_counts[profile]
            entries.append((profile, count, next_index, profile_index + 1))
            next_index += count
        black_count = black_crowded_by_size[size]
        entries.append(("black-crowded", black_count, next_index, len(TARGETED) + 1))
        for profile, count, start, run_i in entries:
            if count == 0:
                continue
            plans.append({
                "id": segment_id, "dataset": "train-raw", "size": size,
                "profile": profile, "count": count, "start": start,
                "render_seed": size_seed + run_i * 700_001, "challenge": False,
            })
            segment_id += 1

    challenge_global_start = 0
    if args.challenge_total:
        for size in SIZES:
            count = challenge_by_size[size]
            if count:
                plans.append({
                    "id": segment_id, "dataset": "challenge-raw", "size": size,
                    "profile": "challenge", "count": count,
                    "start": challenge_global_start,
                    "render_seed": args.seed + 90_000_019 + size * 700_003,
                    "challenge": True,
                })
                segment_id += 1
            challenge_global_start += count
    return plans


def main_by_size(normal_by_size: dict[int, int], targeted_by_size: dict[int, int],
                 black_crowded_by_size: dict[int, int], mode: str) -> dict[int, int]:
    """Expected main raw count per size; budget-mode black images are already targeted."""
    return {
        size: normal_by_size[size] + targeted_by_size[size]
        + (black_crowded_by_size[size] if mode == "legacy-add-on" else 0)
        for size in SIZES
    }


def raw_artifact_paths(raw_size_dir: Path, index: int) -> dict[str, Path]:
    stem = f"board_{index:06d}"
    return {
        "png": raw_size_dir / "images" / f"{stem}.png",
        "label": raw_size_dir / "labels" / f"{stem}.npy",
        "occlusion": raw_size_dir / "occlusion" / f"{stem}.npy",
        "meta": raw_size_dir / "meta" / f"{stem}.json",
    }


def validate_meta_parameters(meta: dict, segment: dict, index: int, args) -> None:
    expected = {
        "size": segment["size"],
        "generation_profile": segment["profile"],
        "seed": segment["render_seed"] + index * 104729,
        "render_engine": args.render_engine,
        "samples": args.samples if args.render_engine == "cycles" else None,
    }
    differences = [f"{key}={meta.get(key)!r} (expected {value!r})"
                   for key, value in expected.items() if meta.get(key) != value]
    if differences:
        raise RuntimeError(
            f"Cannot safely resume at {segment['dataset']}/size-{segment['size']}/board_{index:06d}: "
            "existing metadata conflicts with the requested run: " + "; ".join(differences) + ". "
            "Do not change the seed, totals, samples, or render engine for a resume.")


def validate_raw_artifact(paths: dict[str, Path], size: int, meta: dict) -> None:
    """Fully open one raw image/label set. Called only for recent tail samples."""
    image_path = paths["png"]
    if image_path.stat().st_size < 100:
        raise ValueError(f"image file is implausibly small ({image_path.stat().st_size} bytes)")
    with Image.open(image_path) as image:
        actual_size = image.size
        image.verify()
    expected_size = (int(meta.get("width", 0)), int(meta.get("height", 0)))
    if expected_size[0] <= 0 or expected_size[1] <= 0 or actual_size != expected_size:
        raise ValueError(f"image dimensions {actual_size} do not match metadata {expected_size}")
    label = np.load(paths["label"], mmap_mode="r", allow_pickle=False)
    occlusion = np.load(paths["occlusion"], mmap_mode="r", allow_pickle=False)
    if label.shape != (size, size):
        raise ValueError(f"label shape {label.shape} is not {(size, size)}")
    if label.dtype.kind not in "uib" or not set(np.unique(label).tolist()).issubset({0, 1, 2}):
        raise ValueError(f"label dtype/values are invalid: dtype={label.dtype}, values={np.unique(label).tolist()}")
    if occlusion.shape != (size, size):
        raise ValueError(f"occlusion shape {occlusion.shape} is not {(size, size)}")
    if occlusion.dtype.kind not in "uib" or not set(np.unique(occlusion).tolist()).issubset({0, 1}):
        raise ValueError(f"occlusion dtype/values are invalid: dtype={occlusion.dtype}, values={np.unique(occlusion).tolist()}")


def analyze_existing_raw(root: Path, plans: list[dict], args) -> tuple[dict[int, set[int]], int, int, bool]:
    """Find missing/incomplete indices; metadata is checked everywhere, pixels only in each raw tree's tail."""
    expected_by_group: dict[tuple[str, int], dict[int, dict]] = {}
    for plan in plans:
        group = (plan["dataset"], plan["size"])
        expected_by_group.setdefault(group, {})
        for index in range(plan["start"], plan["start"] + plan["count"]):
            if index in expected_by_group[group]:
                raise RuntimeError(f"Internal plan overlap at {group}/board_{index:06d}")
            expected_by_group[group][index] = plan

    missing: dict[int, set[int]] = {p["id"]: set() for p in plans}
    artifact_count = 0
    valid_metadata_count = 0
    has_any_file = False
    cached_meta: dict[tuple[str, int, int], dict] = {}
    actual_indices_by_group: dict[tuple[str, int], dict[int, dict[str, Path]]] = {}

    # Do not silently ignore raw artifacts in a dataset tree that this parameter set disables.
    # Empty leftover directories are harmless; any board files in an unplanned tree are not.
    for dataset in ("train-raw", "challenge-raw"):
        dataset_root = root / dataset
        if not dataset_root.is_dir():
            continue
        for size_dir in dataset_root.glob("size-*"):
            match_size = re.fullmatch(r"size-(\d+)", size_dir.name)
            if not match_size:
                continue
            size_value = int(match_size.group(1))
            if (dataset, size_value) in expected_by_group:
                continue
            for folder, extension in (("images", "png"), ("labels", "npy"),
                                      ("occlusion", "npy"), ("meta", "json")):
                unexpected = list((size_dir / folder).glob(f"board_*.{extension}")) if (size_dir / folder).is_dir() else []
                if unexpected:
                    raise RuntimeError(
                        f"Found raw files in unplanned dataset folder {size_dir / folder}. "
                        "Nothing was changed; the requested totals may not match the original run.")

    for group, expected_indices in expected_by_group.items():
        dataset, size = group
        raw_dir = root / dataset / f"size-{size}"
        actual: dict[int, dict[str, Path]] = {}
        folder_specs = (("images", "png", "png"), ("labels", "npy", "label"),
                        ("occlusion", "npy", "occlusion"), ("meta", "json", "meta"))
        for folder, extension, kind in folder_specs:
            folder_path = raw_dir / folder
            if not folder_path.is_dir():
                continue
            for path in folder_path.glob(f"board_*.{extension}"):
                has_any_file = True
                match = re.fullmatch(r"board_(\d+)\.(?:png|npy|json)", path.name)
                if not match:
                    raise RuntimeError(f"Unexpected raw artifact filename (left untouched): {path}")
                index = int(match.group(1))
                if path.name != f"board_{index:06d}.{extension}":
                    raise RuntimeError(f"Unexpected non-canonical raw artifact name (left untouched): {path}")
                if index not in expected_indices:
                    raise RuntimeError(
                        f"Found {path} outside the requested curriculum's index range. "
                        "Nothing was changed; check --seed/totals and the output directory.")
                actual.setdefault(index, {})[kind] = path
                artifact_count += 1

        actual_indices_by_group[group] = actual
        for index, kinds in actual.items():
            meta_path = kinds.get("meta")
            if meta_path is None:
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                # A truncated JSON file is treated as a recoverable corrupt artifact below.
                continue
            if not isinstance(meta, dict):
                continue
            segment = expected_indices[index]
            validate_meta_parameters(meta, segment, index, args)
            cached_meta[(dataset, size, index)] = meta
            valid_metadata_count += 1

        # Determine completeness by filenames and readable, compatible metadata.
        for index, segment in expected_indices.items():
            kinds = actual.get(index, {})
            required_present = all(key in kinds for key in ("png", "label", "occlusion", "meta"))
            meta_valid = (dataset, size, index) in cached_meta
            if not required_present or not meta_valid:
                missing[segment["id"]].add(index)

    # Check only the two highest-index complete artifacts in each raw size tree.
    # Every metadata record above was checked for seed/profile/render parameter compatibility.
    for group, expected_indices in expected_by_group.items():
        dataset, size = group
        actual = actual_indices_by_group.get(group, {})
        complete_candidates = [index for index in expected_indices
                               if index not in missing[expected_indices[index]["id"]]
                               and index in actual_indices_by_group[group]]
        for index in sorted(complete_candidates)[-2:]:
            paths = raw_artifact_paths(root / dataset / f"size-{size}", index)
            try:
                validate_raw_artifact(paths, size, cached_meta[(dataset, size, index)])
            except Exception as exc:
                segment = expected_indices[index]
                missing[segment["id"]].add(index)
                print(f"[resume] Tail integrity check failed for {dataset}/size-{size}/board_{index:06d}: {exc}", flush=True)

    return missing, artifact_count, valid_metadata_count, has_any_file


def preserve_partial_artifacts(root: Path, plans: list[dict], missing: dict[int, set[int]]) -> Path | None:
    """Copy any files at indexes to be regenerated into a recovery folder; never delete originals."""
    targets = [(plan, index) for plan in plans for index in sorted(missing[plan["id"]])]
    existing_targets = []
    for plan, index in targets:
        raw_dir = root / plan["dataset"] / f"size-{plan['size']}"
        paths = raw_artifact_paths(raw_dir, index)
        existing_targets.extend((plan, index, kind, path) for kind, path in paths.items() if path.exists())
    if not existing_targets:
        return None
    recovery_root = root / "resume-recovery" / str(time.time_ns())
    for plan, index, kind, source in existing_targets:
        destination = recovery_root / plan["dataset"] / f"size-{plan['size']}" / source.parent.name / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    print(f"[resume] Preserved {len(existing_targets)} partial/suspect artifact file(s) under {recovery_root}", flush=True)
    return recovery_root


def resolve_blender(args) -> str:
    blender_path = Path(args.blender).expanduser()
    blender = str(blender_path.resolve()) if blender_path.is_file() else shutil.which(args.blender)
    if not blender:
        raise SystemExit(f"Cannot find Blender executable {args.blender!r}; install Blender or pass --blender /path/to/blender")
    return blender


def prepared_complete(target: Path, expected_by_size: dict[int, int], challenge: bool = False) -> tuple[bool, dict]:
    """Check prepared artifact counts and readable metadata; don't overwrite a complete preparation."""
    counts = {}
    try:
        for size, expected in expected_by_size.items():
            if expected == 0 and challenge:
                continue
            counts[str(size)] = verify_prepared_size(target / "prepared", size, expected, challenge=challenge)
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"[resume] Prepared data under {target} is incomplete or inconsistent: {exc}", flush=True)
        return False, {}
    return True, counts


def choose_preparation_output(target: Path, resume: bool) -> tuple[Path, bool]:
    """Use a sibling staging directory if resuming over a non-empty partial prepared output."""
    if resume and target.exists() and any(target.iterdir()):
        stage = target.with_name(target.name + f".resume-stage-{time.time_ns()}")
        print(f"[resume] Existing prepared output is partial; rebuilding into separate staging directory {stage}", flush=True)
        return stage, True
    return target, False


def install_staged_preparation(stage: Path, target: Path, staged: bool) -> None:
    if not staged:
        return
    if target.exists():
        backup = target.with_name(target.name + f".resume-backup-{time.time_ns()}")
        target.rename(backup)
        print(f"[resume] Preserved previous partial prepared output at {backup}", flush=True)
    stage.rename(target)
    # The reprepare summary is descriptive, and its output paths should refer to the installed location.
    summary_path = target / "reprepare_summary.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            old_prefix = str(stage)
            new_prefix = str(target)
            def rebase(value):
                if isinstance(value, str):
                    return value.replace(old_prefix, new_prefix)
                if isinstance(value, list):
                    return [rebase(item) for item in value]
                if isinstance(value, dict):
                    return {key: rebase(item) for key, item in value.items()}
                return value
            atomic_write_json(summary_path, rebase(summary))
        except (OSError, json.JSONDecodeError):
            print(f"[resume] Warning: could not rebase paths in {summary_path}; prepared files are installed", flush=True)


def maybe_backup_existing_report(path: Path, report: dict, resume: bool) -> None:
    if not resume or not path.is_file():
        return
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        old = None
    if old != report:
        backup = path.with_name(path.name + f".pre-resume-{time.time_ns()}")
        shutil.copy2(path, backup)
        print(f"[resume] Preserved previous report at {backup}", flush=True)


def verify_preparation_runtime(python_executable: str) -> None:
    """Fail before an expensive render if the selected Python lacks OpenCV.

    Dataset preparation imports cv2. Checking the interpreter that subprocesses
    will actually use avoids rendering for hours and discovering the missing
    dependency only when preparation starts.
    """
    check = subprocess.run(
        [python_executable, "-c", "import cv2; print(cv2.__version__)"],
        text=True, capture_output=True, check=False,
    )
    if check.returncode != 0:
        detail = (check.stderr or check.stdout or "OpenCV import failed").strip()
        raise SystemExit(
            "The Python interpreter selected for dataset preparation cannot import OpenCV (cv2).\n"
            f"Interpreter: {python_executable}\n"
            f"Import error: {detail}\n\n"
            "Activate the project environment and verify it before generating: \n"
            "  source .venv/bin/activate\n"
            "  python -c 'import cv2; print(cv2.__version__)'\n"
            "Then rerun the same command; use --resume if the output folder already contains this run. "
            "Existing files were not removed by this check."
        )


def main() -> int:
    args = parse_args()
    if args.threads < 1 or args.samples < 1:
        raise SystemExit("--threads and --samples must be positive")
    if args.seed < 0:
        raise SystemExit("--seed must be non-negative")
    if any(value < 0 for value in (args.baseline_total, args.targeted_total, args.challenge_total)):
        raise SystemExit("Image totals cannot be negative")
    root = args.out.expanduser().resolve()
    if root.exists() and not root.is_dir():
        raise SystemExit(f"Output root exists but is not a directory: {root}")
    if args.resume:
        if not root.is_dir():
            raise SystemExit(f"--resume requires an existing output directory: {root}")
    elif root.exists() and any(root.iterdir()):
        raise SystemExit(f"Output root is not empty: {root}\nChoose a fresh --out path, or pass --resume to continue this run safely.")

    targeted_by_size = distribute_total(args.targeted_total, SIZES)
    resolve_black_crowded_settings(args, root, targeted_by_size)
    if args.black_crowded_total < 0:
        raise SystemExit("--black-crowded-total cannot be negative")
    if args.baseline_total not in (0,) and args.baseline_total < len(SIZES):
        raise SystemExit(f"--baseline-total must be 0 or at least {len(SIZES)} so images can be balanced across all sizes")
    minimum_targeted = len(SIZES) * (len(TARGETED) + 1 if args.black_crowded_mode == "targeted-budget" and args.black_crowded_total else len(TARGETED))
    if args.targeted_total not in (0,) and args.targeted_total < minimum_targeted:
        raise SystemExit(f"--targeted-total must be 0 or >= {minimum_targeted} so every selected profile appears for every size")
    minimum_challenge = len(SIZES) * len(CHALLENGE_PROFILES)
    if args.challenge_total != 0 and args.challenge_total < minimum_challenge:
        raise SystemExit(f"--challenge-total must be 0 or >= {minimum_challenge} so every challenge profile appears for every size")
    if args.black_crowded_total and args.black_crowded_total < len(SIZES):
        raise SystemExit(f"--black-crowded-total must be 0 or >= {len(SIZES)} so every board size receives examples")
    if args.black_crowded_mode == "targeted-budget" and args.black_crowded_total:
        white_total = default_black_crowded_total(targeted_by_size)
        if args.black_crowded_total + white_total > args.targeted_total:
            raise SystemExit(
                f"Black-crowded ({args.black_crowded_total}) plus the preserved white-crowded allocation "
                f"({white_total}) exceeds --targeted-total ({args.targeted_total}).")
        proposed_black_by_size = ({
            size: distribute_profiles(targeted_by_size[size], TARGETED, i).get("white-crowded", 0)
            for i, size in enumerate(SIZES)
        } if args.black_crowded_total == white_total else distribute_total(args.black_crowded_total, SIZES))
        for i, size in enumerate(SIZES):
            white_count = distribute_profiles(targeted_by_size[size], TARGETED, i).get("white-crowded", 0)
            remaining = targeted_by_size[size] - white_count - proposed_black_by_size[size]
            if args.black_crowded_total and remaining < len(TARGETED) - 1:
                raise SystemExit(
                    f"Targeted budget for size-{size} leaves only {remaining} images for the five other profiles; "
                    "increase --targeted-total or lower --black-crowded-total.")
    main_totals = main_by_size(
        distribute_total(args.baseline_total, SIZES), targeted_by_size,
        distribute_total(args.black_crowded_total, SIZES) if args.black_crowded_total else {s: 0 for s in SIZES},
        args.black_crowded_mode)
    if sum(main_totals.values()) < len(SIZES):
        raise SystemExit("The main corpus must contain at least one image per board size; increase --baseline-total or --targeted-total")

    normal_by_size = distribute_total(args.baseline_total, SIZES)
    if args.black_crowded_mode == "targeted-budget" and args.black_crowded_total == default_black_crowded_total(targeted_by_size):
        # Match the legacy white-crowded profile count not only in aggregate but
        # per board size; for 3,000 targeted images this is 166/167/167.
        black_crowded_by_size = {
            size: distribute_profiles(targeted_by_size[size], TARGETED, i).get("white-crowded", 0)
            for i, size in enumerate(SIZES)
        }
    else:
        black_crowded_by_size = distribute_total(args.black_crowded_total, SIZES) if args.black_crowded_total else {s: 0 for s in SIZES}
    challenge_by_size = distribute_total(args.challenge_total, SIZES) if args.challenge_total else {s: 0 for s in SIZES}
    profile_counts_by_size = targeted_profiles_by_size(targeted_by_size, black_crowded_by_size, args.black_crowded_mode)
    actual_profile_counts: dict[str, dict[str, int]] = {str(s): {} for s in SIZES}
    for size_index, size in enumerate(SIZES):
        if normal_by_size[size]:
            actual_profile_counts[str(size)]["normal"] = normal_by_size[size]
        for profile, count in profile_counts_by_size[size].items():
            if count:
                actual_profile_counts[str(size)][profile] = count
        if black_crowded_by_size[size]:
            actual_profile_counts[str(size)]["black-crowded"] = black_crowded_by_size[size]

    config = curriculum_run_config(args)
    project = Path(__file__).resolve().parent
    renderer = project / "blender" / "render_synthetic_boards.py"
    reprepare = project / "reprepare_existing_raw.py"
    prepare = project / "prepare_dataset.py"
    inspector = project / "inspect_dataset.py"
    py = sys.executable
    train_prepared_root = root / "train-prepared"
    challenge_prepared_root = root / "challenge-prepared"
    raw_train = root / "train-raw"
    raw_challenge = root / "challenge-raw"
    plans = build_render_plan(root, args, normal_by_size, targeted_by_size, black_crowded_by_size,
                              challenge_by_size, profile_counts_by_size)

    # A fresh curriculum always reaches preparation after rendering, so verify
    # its Python/OpenCV runtime before creating the output root or starting Blender.
    if not args.resume:
        verify_preparation_runtime(py)

    root.mkdir(parents=True, exist_ok=True)
    provenance_found = False
    previous_manifest = None
    if args.resume:
        provenance_found, previous_manifest, additive_black_extension = validate_existing_provenance(root, config)
        missing_by_segment, artifact_count, valid_metadata_count, _has_any_raw_file = analyze_existing_raw(root, plans, args)
        expected_main_preflight = main_by_size(normal_by_size, targeted_by_size, black_crowded_by_size, args.black_crowded_mode)
        train_ok, _ = prepared_complete(train_prepared_root, expected_main_preflight, challenge=False)
        challenge_ok = True
        if args.challenge_total:
            challenge_ok, _ = prepared_complete(
                challenge_prepared_root, {size: challenge_by_size[size] for size in SIZES}, challenge=True)
        needs_preparation = not train_ok or not challenge_ok
        if needs_preparation:
            verify_preparation_runtime(py)
        has_any_file_on_disk = any(path.is_file() for path in root.rglob("*"))
        if not provenance_found and has_any_file_on_disk and valid_metadata_count == 0:
            raise RuntimeError(
                "Cannot safely resume this non-empty folder: it has neither a curriculum-run.json/curriculum-summary.json "
                "nor any readable raw metadata to confirm the seed and render settings. Nothing was changed.")
        manifest = write_run_manifest(root, config, "resume-preflight-complete", "running", args.threads,
                                      existing=previous_manifest)
        print(f"[resume] Reusing output root: {root}", flush=True)
        if additive_black_extension:
            print("[resume] Safe additive extension confirmed: the existing baseline/targeted/challenge run is unchanged; only black-crowded indices will be added.", flush=True)
        print(f"[resume] Run settings match; Blender threads set to {args.threads} (thread count may change).", flush=True)
        print(f"[resume] Found {artifact_count} existing raw artifact file(s); {valid_metadata_count} readable metadata record(s).", flush=True)
    else:
        missing_by_segment = {plan["id"]: set(range(plan["start"], plan["start"] + plan["count"])) for plan in plans}
        manifest = write_run_manifest(root, config, "starting", "running", args.threads)

    recovery = preserve_partial_artifacts(root, plans, missing_by_segment)
    for dataset in ("train-raw", "challenge-raw"):
        if dataset == "challenge-raw" and not args.challenge_total:
            continue
        for size in SIZES:
            (root / dataset / f"size-{size}").mkdir(parents=True, exist_ok=True)

    total_missing = sum(len(values) for values in missing_by_segment.values())
    total_planned = sum(plan["count"] for plan in plans)
    if args.resume:
        print(f"[resume] {total_planned - total_missing}/{total_planned} planned raw renders are already complete; "
              f"{total_missing} image(s) need rendering or repair.", flush=True)
    blender = resolve_blender(args) if total_missing else None

    for plan in plans:
        missing_indices = sorted(missing_by_segment[plan["id"]])
        if not missing_indices:
            continue
        raw_size_dir = root / plan["dataset"] / f"size-{plan['size']}"
        for range_start, range_end in consecutive_ranges(missing_indices):
            count = range_end - range_start + 1
            command = [blender, "--background", "--factory-startup", "--python-exit-code", "1",
                       "--python", str(renderer), "--", "--out", str(raw_size_dir),
                       "--count", str(count), "--start-index", str(range_start), "--size", str(plan["size"]),
                       "--seed", str(plan["render_seed"]), "--width", "1280", "--height", "960",
                       "--samples", str(args.samples), "--threads", str(args.threads),
                       "--render-engine", args.render_engine, "--profile", plan["profile"], "--mixed-resolutions"]
            run_checked(command,
                        f"{'challenge' if plan['challenge'] else 'train'} size-{plan['size']} "
                        f"profile={plan['profile']} indices={range_start}-{range_end}")
            manifest = write_run_manifest(root, config, f"rendered-{plan['dataset']}-size-{plan['size']}",
                                          "running", args.threads, existing=manifest)

    main_raw_counts: dict[str, dict] = {}
    challenge_raw_counts: dict[str, dict] = {}
    challenge_profile_counts: dict[str, dict[str, int]] = {}
    challenge_global_start = 0
    for size in SIZES:
        expected_main = main_by_size(normal_by_size, targeted_by_size, black_crowded_by_size, args.black_crowded_mode)[size]
        main_raw_counts[str(size)] = verify_raw_size(raw_train, size, expected_main)
        if args.challenge_total:
            challenge_raw_counts[str(size)] = verify_raw_size(raw_challenge, size, challenge_by_size[size])
            challenge_profile_counts[str(size)] = distribute_cycle_profiles(
                challenge_by_size[size], CHALLENGE_PROFILES, challenge_global_start)
            challenge_global_start += challenge_by_size[size]

    manifest = write_run_manifest(root, config, "raw-renders-verified", "running", args.threads, existing=manifest)
    if args.render_only:
        raw_report = {
            "version": VERSION,
            "seed": args.seed,
            "root": str(root),
            "render_only": True,
            "counts": {
                "baseline_total": args.baseline_total,
                "targeted_total": args.targeted_total,
                "black_crowded_total": args.black_crowded_total,
                "challenge_total": args.challenge_total,
                "main_by_size": {str(k): v for k, v in main_totals.items()},
                "challenge_by_size": {str(k): v for k, v in challenge_by_size.items()},
            },
            "raw": {"train": main_raw_counts, "challenge": challenge_raw_counts},
        }
        atomic_write_json(root / "raw-render-summary.json", raw_report)
        manifest = write_run_manifest(root, config, "raw-renders-complete", "complete", args.threads,
                                      existing=manifest)
        print("\nRaw Blender rendering complete; Python preparation was intentionally skipped.")
        print(f"Training raw:  {raw_train}")
        if args.challenge_total:
            print(f"Challenge raw: {raw_challenge}")
        print(f"Raw summary:   {root / 'raw-render-summary.json'}")
        return 0

    main_expected = main_by_size(normal_by_size, targeted_by_size, black_crowded_by_size, args.black_crowded_mode)
    main_prepared_counts: dict[str, dict] = {}
    if args.resume and train_prepared_root.exists():
        is_complete, current_counts = prepared_complete(train_prepared_root, main_expected, challenge=False)
    else:
        is_complete, current_counts = False, {}
    if args.resume and is_complete:
        print("[resume] Existing training-prepared dataset is complete; reusing it without rewriting files.", flush=True)
        main_prepared_counts = current_counts
    else:
        train_out, staged = choose_preparation_output(train_prepared_root, args.resume)
        prepare_command = [py, str(reprepare), "--input", str(raw_train), "--out", str(train_out),
                           "--seed", str(args.seed + 420_020), "--grid-roi-mode", "blur-outside"]
        if args.skip_contact_sheets:
            prepare_command.append("--no-contact-sheets")
        run_checked(prepare_command, "prepare baseline + targeted + black-crowded images (grid + state data)")
        for size in SIZES:
            expected = main_expected[size]
            verify_prepared_size(train_out / "prepared", size, expected, challenge=False)
        install_staged_preparation(train_out, train_prepared_root, staged)
        for size in SIZES:
            expected = main_expected[size]
            main_prepared_counts[str(size)] = verify_prepared_size(
                train_prepared_root / "prepared", size, expected, challenge=False)

    challenge_prepared_counts: dict[str, dict] = {}
    if args.challenge_total:
        if args.resume and challenge_prepared_root.exists():
            is_complete, current_counts = prepared_complete(challenge_prepared_root,
                                                            {size: challenge_by_size[size] for size in SIZES},
                                                            challenge=True)
        else:
            is_complete, current_counts = False, {}
        if args.resume and is_complete:
            print("[resume] Existing challenge-prepared dataset is complete; reusing it without rewriting files.", flush=True)
            challenge_prepared_counts = current_counts
        else:
            challenge_out, staged = choose_preparation_output(challenge_prepared_root, args.resume)
            staged_prepared_root = challenge_out / "prepared"
            for i, size in enumerate(SIZES):
                out_size = staged_prepared_root / f"size-{size}"
                command = [py, str(prepare), "--input", str(raw_challenge / f"size-{size}"),
                           "--out", str(out_size), "--size", str(size),
                           "--seed", str(args.seed + 8_000_003 + size * 100_003 + i * 9001),
                           "--all-test-split", "--grid-roi-mode", "blur-outside"]
                run_checked(command, f"prepare challenge size-{size} into test split only")
                challenge_prepared_counts[str(size)] = verify_prepared_size(
                    staged_prepared_root, size, challenge_by_size[size], challenge=True)
                if not args.skip_contact_sheets:
                    sheets = challenge_out / "contact-sheets"
                    sheets.mkdir(parents=True, exist_ok=True)
                    run_checked([py, str(inspector), "--raw", str(out_size), "--kind", "grid",
                                 "--out", str(sheets / f"challenge-grid-size-{size}.jpg"), "--count", "24"],
                                f"challenge grid contact sheet size-{size}")
                    run_checked([py, str(inspector), "--raw", str(out_size), "--kind", "blurred",
                                 "--out", str(sheets / f"challenge-state-size-{size}.jpg"), "--count", "24"],
                                f"challenge state contact sheet size-{size}")
            install_staged_preparation(challenge_out, challenge_prepared_root, staged)
            challenge_prepared_counts = {}
            for size in SIZES:
                challenge_prepared_counts[str(size)] = verify_prepared_size(
                    challenge_prepared_root / "prepared", size, challenge_by_size[size], challenge=True)

    report = {
        "version": VERSION,
        "seed": args.seed,
        "root": str(root),
        "counts": {
            "baseline_total": args.baseline_total,
            "targeted_total": args.targeted_total,
            "black_crowded_total": args.black_crowded_total,
            "black_crowded_mode": args.black_crowded_mode,
            "targeted_total_includes_black_crowded": args.black_crowded_mode == "targeted-budget",
            "main_total": args.baseline_total + args.targeted_total + (args.black_crowded_total if args.black_crowded_mode == "legacy-add-on" else 0),
            "all_images_total": args.baseline_total + args.targeted_total + (args.black_crowded_total if args.black_crowded_mode == "legacy-add-on" else 0) + args.challenge_total,
            "challenge_total": args.challenge_total,
            "baseline_by_size": {str(k): v for k, v in normal_by_size.items()},
            "targeted_by_size": {str(k): v for k, v in targeted_by_size.items()},
            "black_crowded_by_size": {str(k): v for k, v in black_crowded_by_size.items()},
            "challenge_by_size": {str(k): v for k, v in challenge_by_size.items()},
            "render_profile_counts_by_size": actual_profile_counts,
            "challenge_profile_counts_by_size": challenge_profile_counts,
        },
        "profiles": {
            "baseline": "fresh renders using v19.7 baseline sampling policies for the five-bin raw Blender EV and post-camera target-EV distributions; camera elevation/resolution/roll/focal-length/depth-of-field; materials, grid lines, state sampling and 10% dense-state override; lighting profile probabilities and underlying light energy/source-size/world-fill ranges. Sole intentional baseline parameter change: overall render light-scale range 0.90-0.96 instead of 0.90-1.00 to modestly reduce broad clipping risk; EV distributions and dark/very-dark tails are unchanged. Images are freshly randomized, not pixel-for-pixel reproductions.",
            "targeted": list(TARGETED),
            "density_policy": {"version": DENSITY_POLICY_VERSION, "occupancy_percent_by_size": {str(k): [int(v[0] * 100), int(v[1] * 100)] for k, v in DENSE_OCCUPANCY_BANDS.items()}, "group_seed_count_by_size": {str(k): [int(v[0]), int(v[1])] for k, v in DENSE_GROUP_COUNT_BANDS.items()}, "dominant_color_share_percent": [int(DOMINANT_STONE_SHARE[0] * 100), int(DOMINANT_STONE_SHARE[1] * 100)], "dense-crowded": {"colors": "mixed, near-balanced, irregular connected groups"}, "white-crowded": {"dominant_color": "white", "local_groups": "white-dominant irregular connected groups"}, "black-crowded": {"dominant_color": "black", "local_groups": "black-dominant irregular connected groups"}},
            "black-crowded": "size-calibrated dense state; 56-64% black among occupied points; black-dominant irregular connected groups; included inside targeted_total for fresh curricula or kept as a legacy additive tranche when resuming a pre-v19.21 run",
            "challenge": "independent fresh renders cycling eight explicit hard profiles (five appearance profiles plus mixed-dense, white-crowded and black-crowded); dense states use played-endgame-tail-v3-liberty-safe size-aware occupancy targets and liberty-checked clusters; prepared to test split only",
        },
        "raw_file_counts": {"training": main_raw_counts, "challenge": challenge_raw_counts},
        "prepared_file_counts": {"training": main_prepared_counts, "challenge_test_only": challenge_prepared_counts},
        "training_raw": str(raw_train),
        "training_prepared": str(train_prepared_root / "prepared"),
        "challenge_raw": str(raw_challenge) if args.challenge_total else None,
        "challenge_prepared": str(challenge_prepared_root / "prepared") if args.challenge_total else None,
        "renderer": "Blender CPU; complete renders are reused on --resume; missing or damaged indices are regenerated independently",
        "split_policy": "main corpus split by preparation into 80/10/10 train/val/test; independent challenge corpus assigned test only",
    }
    summary_path = root / "curriculum-summary.json"
    maybe_backup_existing_report(summary_path, report, args.resume)
    atomic_write_json(summary_path, report)
    write_run_manifest(root, config, "complete", "complete", args.threads, existing=manifest)
    print("\nCurriculum complete.")
    if args.black_crowded_mode == "targeted-budget":
        print(f"Black-crowded training renders: {args.black_crowded_total} (included inside targeted-total={args.targeted_total})")
    else:
        print(f"Black-crowded training renders: {args.black_crowded_total} (legacy additive tranche beyond targeted-total={args.targeted_total})")
    print(f"Training raw:       {raw_train}")
    print(f"Training prepared:  {train_prepared_root / 'prepared'}")
    if args.challenge_total:
        print(f"Challenge raw:      {raw_challenge}")
        print(f"Challenge prepared: {challenge_prepared_root / 'prepared'} (test split only)")
    print(f"Summary:            {summary_path}")
    print("All raw and prepared counts matched the requested totals.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
