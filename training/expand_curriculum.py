#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Build the v1.7 independent 10k/1.5k corpus, reusing compatible old renders.

The output root is an experiment-owned copy-on-write corpus. Existing compatible
renders are hard-linked (or copied across filesystems) and never rewritten.
Missing samples are appended at unused per-size indices, using deterministic
seeds derived from the original curriculum seed. The manifest makes rendering
idempotent and resumable after interruption.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from curriculum_policy import CHALLENGE_PROFILES, TARGETED_PROFILES
from state_policy import (DENSE_OCCUPANCY_BANDS, DENSE_GROUP_COUNT_BANDS,
                          DENSITY_POLICY_VERSION, DOMINANT_STONE_SHARE,
                          dense_state_issues)
from generate_curriculum import (
    default_black_crowded_total,
    distribute_cycle_profiles,
    distribute_profiles,
    distribute_total,
    targeted_profiles_by_size,
)

SIZES = (9, 13, 19)
TRAIN_PROFILES = (*TARGETED_PROFILES, "black-crowded")
DENSITY_PROFILES = {"dense-crowded", "white-crowded", "black-crowded"}
SCHEMA = "go-board-v1.7-expanded-curriculum-v4-endgame-density-liberty-safe"
PROJECT = Path(__file__).resolve().parent
RENDERER = PROJECT / "blender" / "render_synthetic_boards.py"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="New experiment-owned raw corpus root")
    parser.add_argument("--source", type=Path, default=None,
                        help="Optional existing v1.7 raw corpus to reuse (train-raw/challenge-raw layout)")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--baseline-total", type=int, default=6667)
    parser.add_argument("--targeted-total", type=int, default=3333)
    parser.add_argument("--challenge-total", type=int, default=1500)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--render-engine", choices=("cycles", "eevee"), default="cycles")
    parser.add_argument("--blender", default="blender")
    return parser.parse_args()


def _stem_index(path: Path) -> int:
    try:
        return int(path.stem.split("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise RuntimeError(f"Unexpected raw sample filename: {path}") from exc


def _artifact_spec(size_root: Path) -> dict[str, dict[str, str]]:
    return {
        "images": {p.stem: str(p) for p in (size_root / "images").glob("board_*.png")},
        "labels": {p.stem: str(p) for p in (size_root / "labels").glob("board_*.npy")},
        "occlusion": {p.stem: str(p) for p in (size_root / "occlusion").glob("board_*.npy")},
        "meta": {p.stem: str(p) for p in (size_root / "meta").glob("board_*.json")},
    }


def inspect_partition(root: Path, partition: str, *, seed: int, samples: int,
                      render_engine: str, require_complete: bool = True) -> dict[int, dict[str, Any]]:
    """Validate stem parity and readable metadata, returning per-size inventory."""
    report: dict[int, dict[str, Any]] = {}
    for size in SIZES:
        size_root = root / partition / f"size-{size}"
        artifacts = _artifact_spec(size_root)
        stem_sets = [set(values) for values in artifacts.values()]
        if require_complete and any(values != stem_sets[0] for values in stem_sets[1:]):
            raise RuntimeError(f"Raw artifact mismatch in {size_root}: "
                               f"{{k: len(v) for k,v in artifacts.items()}}={ {k: len(v) for k, v in artifacts.items()} }")
        common = set.intersection(*stem_sets) if stem_sets else set()
        if require_complete and any(len(values) != len(common) for values in stem_sets):
            raise RuntimeError(f"Raw artifact mismatch in {size_root}")
        counts: Counter[str] = Counter()
        indices: list[int] = []
        for stem in sorted(common):
            meta_path = Path(artifacts["meta"][stem])
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"Invalid raw metadata {meta_path}: {exc}") from exc
            if int(meta.get("size", meta.get("board_size", -1))) != size:
                raise RuntimeError(f"Board size mismatch in {meta_path}")
            requested = str(meta.get("generation_profile", ""))
            actual = str(meta.get("difficulty_profile", requested))
            sample_index = _stem_index(Path(stem + ".png"))
            # Validate the actual PNG container and its recorded dimensions before
            # importing any old render. A same-named truncated image must not be
            # hard-linked into a new experiment and fail much later in preparation.
            from PIL import Image
            image_path = Path(artifacts["images"][stem])
            if image_path.stat().st_size < 100:
                raise RuntimeError(f"Raw image is implausibly small: {image_path}")
            try:
                with Image.open(image_path) as image:
                    image_size = image.size
                    image.verify()
            except Exception as exc:
                raise RuntimeError(f"Unreadable raw image {image_path}: {exc}") from exc
            meta_width, meta_height = int(meta.get("width", 0)), int(meta.get("height", 0))
            if meta_width > 0 and meta_height > 0 and image_size != (meta_width, meta_height):
                raise RuntimeError(f"Raw image dimensions {image_size} disagree with metadata "
                                   f"{(meta_width, meta_height)} in {meta_path}")
            if meta_width <= 0 or meta_height <= 0:
                raise RuntimeError(f"Raw metadata lacks valid image dimensions: {meta_path}")
            if partition == "train-raw":
                # The seed stream is determined by the requested generator profile,
                # whereas the quota is counted by the recorded difficulty profile.
                # Keep those concepts separate so future state overrides do not
                # invalidate otherwise reproducible inherited samples.
                if requested not in ("normal", *TARGETED_PROFILES, "black-crowded"):
                    raise RuntimeError(f"Unknown ordinary generation profile {requested!r} in {meta_path}")
                if actual not in ("normal", *TARGETED_PROFILES, "black-crowded"):
                    raise RuntimeError(f"Unknown ordinary difficulty profile {actual!r} in {meta_path}")
                run_index = (0 if requested == "normal" else
                             TARGETED_PROFILES.index(requested) + 1 if requested in TARGETED_PROFILES else
                             len(TARGETED_PROFILES) + 1)
                segment_seed = seed + size * 100_003 + run_index * 700_001
            else:
                segment_seed = seed + 90_000_019 + size * 700_003
            expected_seed = segment_seed + sample_index * 104729
            if int(meta.get("seed", -1)) != expected_seed:
                raise RuntimeError(f"Seed/index provenance mismatch in {meta_path}: "
                                   f"found {meta.get('seed')!r}, expected {expected_seed}")
            if meta.get("render_engine") != render_engine:
                raise RuntimeError(f"Render engine mismatch in {meta_path}: {meta.get('render_engine')!r}")
            if render_engine == "cycles" and int(meta.get("samples", -1)) != samples:
                raise RuntimeError(f"Cycles sample-count mismatch in {meta_path}: {meta.get('samples')!r}")
            # Label arrays are small; validate their shape and discrete values for
            # every inherited sample before hard-linking the corpus into the new run.
            import numpy as np
            label_path = Path(artifacts["labels"][stem])
            occ_path = Path(artifacts["occlusion"][stem])
            label = np.load(label_path, mmap_mode="r", allow_pickle=False)
            occ = np.load(occ_path, mmap_mode="r", allow_pickle=False)
            if label.shape != (size, size) or label.dtype.kind not in "uib" or not set(np.unique(label).tolist()).issubset({0, 1, 2}):
                raise RuntimeError(f"Invalid state label array: {label_path}")
            if occ.shape != (size, size) or occ.dtype.kind not in "uib" or not set(np.unique(occ).tolist()).issubset({0, 1}):
                raise RuntimeError(f"Invalid occlusion array: {occ_path}")
            if actual in DENSITY_PROFILES:
                dense_issues = dense_state_issues(label, actual, meta)
                if dense_issues:
                    raise RuntimeError(
                        f"Dense-state policy validation failed in {label_path}: "
                        + "; ".join(dense_issues)
                    )
            if partition == "train-raw":
                if requested not in ("normal", *TARGETED_PROFILES, "black-crowded"):
                    raise RuntimeError(f"Unknown ordinary generation profile {requested!r} in {meta_path}")
                if actual not in ("normal", *TARGETED_PROFILES, "black-crowded"):
                    raise RuntimeError(f"Unknown ordinary difficulty profile {actual!r} in {meta_path}")
                counts[actual] += 1
            else:
                if requested != "challenge":
                    raise RuntimeError(f"Challenge sample lacks generation_profile='challenge': {meta_path}")
                if actual not in CHALLENGE_PROFILES:
                    raise RuntimeError(f"Unknown challenge difficulty profile {actual!r} in {meta_path}")
                counts[actual] += 1
            indices.append(_stem_index(Path(stem + ".png")))
        report[size] = {
            "count": len(common), "profile_counts": dict(sorted(counts.items())),
            "indices": sorted(indices), "stems": sorted(common),
        }
    return report


def _source_fingerprint(source: Path, reports: dict[str, dict[int, dict[str, Any]]]) -> str:
    """Fingerprint raw inventory identity without re-reading multi-GB PNG payloads.

    Metadata and NumPy labels are hashed; image files contribute canonical names,
    sizes, nanosecond mtimes and inode identity. Do not include ctime: the
    importer hard-links compatible source images into the experiment, and that
    changes link-count ctime without changing source content. This avoids
    rereading the large PNG corpus while detecting ordinary edits/replacements.
    """
    digest = hashlib.sha256()
    for partition in ("train-raw", "challenge-raw"):
        for size in SIZES:
            item = reports[partition][size]
            size_root = source / partition / f"size-{size}"
            for stem in item["stems"]:
                for folder, suffix in (("images", ".png"), ("labels", ".npy"),
                                       ("occlusion", ".npy"), ("meta", ".json")):
                    path = size_root / folder / f"{stem}{suffix}"
                    stat = path.stat()
                    relative = path.relative_to(source).as_posix()
                    digest.update(
                        f"{relative}\0{stat.st_size}\0{stat.st_mtime_ns}\0"
                        f"{stat.st_ino}\n".encode()
                    )
                    if folder in ("labels", "occlusion", "meta"):
                        digest.update(sha256(path).encode())
    return digest.hexdigest()


def validate_source(source: Path, *, seed: int, samples: int, render_engine: str) -> dict[str, Any]:
    """Validate a source corpus using per-sample provenance; run manifests are optional.

    Older v1.7 raw exports (including render-only / externally prepared corpora)
    may contain complete image/label/meta artifacts but not the two root-level
    curriculum manifests. In that case every sample's recorded seed, requested
    generation profile, render engine, Cycles sample count, board size, label
    arrays and occlusion arrays are checked directly. A manifest, when present,
    adds cross-checks but is not a prerequisite for safe reuse.
    """
    run_path = source / "curriculum-run.json"
    summary_path = source / "curriculum-summary.json"
    run_data: dict[str, Any] = {}
    summary: dict[str, Any] = {}
    config: dict[str, Any] = {}

    # Parse whichever optional provenance documents exist. A lone summary or
    # run manifest is useful but cannot be treated as authoritative completion;
    # the per-file checks below remain mandatory in every case.
    for path, target in ((run_path, "run"), (summary_path, "summary")):
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"Cannot read optional source provenance {path}: {exc}") from exc
            if not isinstance(payload, dict):
                raise RuntimeError(f"Optional source provenance is not a JSON object: {path}")
            if target == "run":
                run_data = payload
            else:
                summary = payload
    config = run_data.get("config", {}) if run_data else {}
    if not isinstance(config, dict):
        raise RuntimeError(f"Invalid config object in {run_path}")

    stored_seed = config.get("seed", summary.get("seed"))
    if stored_seed is not None and int(stored_seed) != seed:
        raise RuntimeError(f"Source seed {stored_seed!r} does not match requested seed {seed}.")
    stored_engine = config.get("render_engine")
    if stored_engine is not None and stored_engine != render_engine:
        raise RuntimeError("Source render engine differs from the requested engine.")
    stored_samples = config.get("samples")
    if render_engine == "cycles" and stored_samples is not None and int(stored_samples) != samples:
        raise RuntimeError(f"Source Cycles samples {stored_samples} do not match requested {samples}.")
    stored_sizes = config.get("sizes")
    if stored_sizes is not None and list(stored_sizes) != list(SIZES):
        raise RuntimeError("Source board-size set differs from the requested 9x9/13x13/19x19 corpus.")
    stored_resolution = config.get("render_resolution")
    if stored_resolution is not None and list(stored_resolution) != [1280, 960]:
        raise RuntimeError("Source render resolution differs from the v1.7 1280x960 curriculum.")

    train = inspect_partition(source, "train-raw", seed=seed, samples=samples,
                              render_engine=render_engine)
    challenge = inspect_partition(source, "challenge-raw", seed=seed, samples=samples,
                                  render_engine=render_engine)
    reports = {"train-raw": train, "challenge-raw": challenge}
    fingerprint = _source_fingerprint(source, reports)
    return {
        "root": str(source.resolve()),
        "run_manifest_sha256": sha256(run_path) if run_path.is_file() else None,
        "summary_sha256": sha256(summary_path) if summary_path.is_file() else None,
        "source_fingerprint_sha256": fingerprint,
        "provenance_mode": "manifests+sample-metadata" if run_path.is_file() and summary_path.is_file()
                          else "sample-metadata-only",
        "config": config,
        "train": {str(k): {"count": v["count"], "profile_counts": v["profile_counts"]}
                  for k, v in train.items()},
        "challenge": {str(k): {"count": v["count"], "profile_counts": v["profile_counts"]}
                      for k, v in challenge.items()},
    }


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.is_file() and src.is_file():
            source_stat, destination_stat = src.stat(), dst.stat()
            if (source_stat.st_dev, source_stat.st_ino) == (destination_stat.st_dev, destination_stat.st_ino):
                return
            if source_stat.st_size == destination_stat.st_size and sha256(src) == sha256(dst):
                return
        raise RuntimeError(f"Existing destination does not match the source artifact; preserving both: {dst}")
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _density_sample_is_current(size: int, profile: str, meta_path: Path,
                               label_path: Path) -> bool:
    """Require current policy provenance and the shared dense-state contract."""
    if profile not in DENSITY_PROFILES:
        return True
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        import numpy as np
        label = np.load(label_path, mmap_mode="r", allow_pickle=False)
        if label.shape != (size, size) or label.dtype.kind not in "uib":
            return False
        return not dense_state_issues(label, profile, meta)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def clone_source(source: Path, out: Path) -> dict[str, int]:
    """Clone compatible raw artifacts; re-render legacy dense states under current policy.

    Old white/black-crowded renders were sampled with a broader 56–80% dominant
    share and did not carry per-sample density-policy provenance. They are preserved
    in the source tree but intentionally omitted from the experiment copy, so the
    requested quotas are regenerated under the calibrated policy.
    """
    skipped: Counter[str] = Counter()
    for partition in ("train-raw", "challenge-raw"):
        for size in SIZES:
            source_size = source / partition / f"size-{size}"
            meta_by_stem = {}
            for meta_path in sorted((source_size / "meta").glob("board_*.json")):
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                profile = str(meta.get("difficulty_profile", meta.get("generation_profile", "")))
                meta_by_stem[meta_path.stem] = (profile, meta)
            reusable: set[str] = set()
            for stem, (profile, meta) in meta_by_stem.items():
                if _density_sample_is_current(size, profile,
                                              source_size / "meta" / f"{stem}.json",
                                              source_size / "labels" / f"{stem}.npy"):
                    reusable.add(stem)
                elif profile in DENSITY_PROFILES:
                    skipped[f"{partition}/size-{size}/{profile}"] += 1
            for folder, pattern in (("images", "board_*.png"), ("labels", "board_*.npy"),
                                    ("occlusion", "board_*.npy"), ("meta", "board_*.json")):
                for src in sorted((source_size / folder).glob(pattern)):
                    if src.stem not in reusable:
                        continue
                    dst = out / partition / f"size-{size}" / folder / src.name
                    link_or_copy(src, dst)
    return dict(sorted(skipped.items()))


def _count_existing_profiles(root: Path, partition: str) -> dict[int, Counter[str]]:
    counts: dict[int, Counter[str]] = {}
    for size in SIZES:
        counts[size] = Counter()
        meta_dir = root / partition / f"size-{size}" / "meta"
        for path in sorted(meta_dir.glob("board_*.json")):
            meta = json.loads(path.read_text(encoding="utf-8"))
            actual = str(meta.get("difficulty_profile", meta.get("generation_profile", "")))
            counts[size][actual] += 1
    return counts


def _max_raw_index(root: Path, partition: str, size: int) -> int:
    paths = list((root / partition / f"size-{size}" / "images").glob("board_*.png"))
    return max((_stem_index(path) for path in paths), default=-1)


def build_expected(args: argparse.Namespace) -> dict[str, Any]:
    baseline_by_size = distribute_total(args.baseline_total, SIZES)
    targeted_by_size = distribute_total(args.targeted_total, SIZES)
    white_total = default_black_crowded_total(targeted_by_size)
    black_by_size = {
        size: distribute_profiles(targeted_by_size[size], TARGETED_PROFILES, i).get("white-crowded", 0)
        for i, size in enumerate(SIZES)
    } if white_total else {size: 0 for size in SIZES}
    targeted_profiles = targeted_profiles_by_size(targeted_by_size, black_by_size, "targeted-budget")
    train_profiles: dict[str, dict[str, int]] = {}
    for size in SIZES:
        train_profiles[str(size)] = {"normal": baseline_by_size[size], **targeted_profiles[size]}
        if black_by_size[size]:
            train_profiles[str(size)]["black-crowded"] = black_by_size[size]
    challenge_by_size = distribute_total(args.challenge_total, SIZES)
    challenge_profiles: dict[str, dict[str, int]] = {}
    global_start = 0
    for size in SIZES:
        challenge_profiles[str(size)] = distribute_cycle_profiles(
            challenge_by_size[size], CHALLENGE_PROFILES, global_start)
        global_start += challenge_by_size[size]
    return {
        "train_profiles_by_size": train_profiles,
        "challenge_profiles_by_size": challenge_profiles,
        "train_counts_by_size": {str(k): baseline_by_size[k] + targeted_by_size[k] for k in SIZES},
        "challenge_counts_by_size": {str(k): challenge_by_size[k] for k in SIZES},
    }


def make_segments(root: Path, args: argparse.Namespace, expected: dict[str, Any]) -> list[dict[str, Any]]:
    existing_train = _count_existing_profiles(root, "train-raw")
    existing_challenge = _count_existing_profiles(root, "challenge-raw")
    segments: list[dict[str, Any]] = []
    run_index = {profile: index + 1 for index, profile in enumerate(TARGETED_PROFILES)}
    run_index["normal"] = 0
    run_index["black-crowded"] = len(TARGETED_PROFILES) + 1

    for size in SIZES:
        expected_profiles = expected["train_profiles_by_size"][str(size)]
        next_index = _max_raw_index(root, "train-raw", size) + 1
        for profile in ("normal", *TARGETED_PROFILES, "black-crowded"):
            goal = int(expected_profiles.get(profile, 0))
            have = int(existing_train[size].get(profile, 0))
            deficit = goal - have
            if deficit < 0:
                raise RuntimeError(
                    f"Existing {profile} count for size-{size} ({have}) exceeds the requested final quota ({goal}). "
                    "No files were changed; choose a larger total or a fresh experiment root.")
            if deficit:
                render_seed = args.seed + size * 100_003 + run_index[profile] * 700_001
                segments.append({"dataset": "train-raw", "size": size, "profile": profile,
                                 "challenge_category": None, "count": deficit, "start": next_index,
                                 "render_seed": render_seed})
                next_index += deficit

    for size_index, size in enumerate(SIZES):
        expected_profiles = expected["challenge_profiles_by_size"][str(size)]
        next_index = _max_raw_index(root, "challenge-raw", size) + 1
        for profile_index, profile in enumerate(CHALLENGE_PROFILES):
            goal = int(expected_profiles.get(profile, 0))
            have = int(existing_challenge[size].get(profile, 0))
            deficit = goal - have
            if deficit < 0:
                raise RuntimeError(
                    f"Existing challenge {profile} count for size-{size} ({have}) exceeds its final quota ({goal}). "
                    "No files were changed; choose a fresh experiment root or revise the challenge total.")
            if deficit:
                render_seed = args.seed + 90_000_019 + size * 700_003
                segments.append({"dataset": "challenge-raw", "size": size, "profile": "challenge",
                                 "challenge_category": profile, "count": deficit, "start": next_index,
                                 "render_seed": render_seed})
                next_index += deficit
    return segments


def validate_config(manifest: dict[str, Any], args: argparse.Namespace) -> None:
    expected = {
        "seed": args.seed, "baseline_total": args.baseline_total,
        "targeted_total": args.targeted_total, "challenge_total": args.challenge_total,
        "samples": args.samples, "render_engine": args.render_engine,
        "sizes": list(SIZES), "challenge_profiles": list(CHALLENGE_PROFILES),
        "targeted_profiles": list(TARGETED_PROFILES),
        "density_policy": DENSITY_POLICY_VERSION,
        "density_occupancy_bands_percent": {str(k): [int(v[0] * 100), int(v[1] * 100)] for k, v in DENSE_OCCUPANCY_BANDS.items()},
        "density_group_seed_count_by_size": {str(k): [int(v[0]), int(v[1])] for k, v in DENSE_GROUP_COUNT_BANDS.items()},
        "dominant_color_share_percent": [int(DOMINANT_STONE_SHARE[0] * 100), int(DOMINANT_STONE_SHARE[1] * 100)],
    }
    actual = manifest.get("config", {})
    mismatch = {key: (actual.get(key), value) for key, value in expected.items()
                if actual.get(key) != value}
    if mismatch:
        raise RuntimeError(f"Existing expansion manifest has incompatible settings: {mismatch}. "
                           "Use a new output root; existing data has been preserved.")


def sample_is_complete(root: Path, segment: dict[str, Any], index: int, args: argparse.Namespace) -> bool:
    size_root = root / segment["dataset"] / f"size-{segment['size']}"
    stem = f"board_{index:06d}"
    paths = {
        "image": size_root / "images" / f"{stem}.png",
        "label": size_root / "labels" / f"{stem}.npy",
        "occlusion": size_root / "occlusion" / f"{stem}.npy",
        "meta": size_root / "meta" / f"{stem}.json",
    }
    if not all(path.is_file() for path in paths.values()):
        return False
    try:
        meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
        if int(meta.get("size", -1)) != int(segment["size"]):
            return False
        if meta.get("generation_profile") != segment["profile"]:
            return False
        expected_seed = int(segment["render_seed"]) + index * 104729
        if int(meta.get("seed", -1)) != expected_seed:
            return False
        if meta.get("render_engine") != args.render_engine:
            return False
        if args.render_engine == "cycles" and int(meta.get("samples", -1)) != args.samples:
            return False
        if segment.get("challenge_category") and meta.get("difficulty_profile") != segment["challenge_category"]:
            return False
        actual = str(meta.get("difficulty_profile", meta.get("generation_profile", "")))
        if actual in DENSITY_PROFILES:
            import numpy as np
            label = np.load(paths["label"], mmap_mode="r", allow_pickle=False)
            if dense_state_issues(label, actual, meta):
                return False
        if paths["image"].stat().st_size < 100:
            return False
        return True
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def render_missing(root: Path, segments: list[dict[str, Any]], args: argparse.Namespace,
                   manifest: dict[str, Any], manifest_path: Path) -> None:
    blender_path = shutil.which(args.blender) if not Path(args.blender).is_file() else str(Path(args.blender).resolve())
    if not blender_path:
        raise RuntimeError(f"Blender executable not found: {args.blender}")
    for segment in segments:
        size_root = root / segment["dataset"] / f"size-{segment['size']}"
        missing: list[int] = []
        for index in range(segment["start"], segment["start"] + segment["count"]):
            if sample_is_complete(root, segment, index, args):
                continue
            missing.append(index)
            stem = f"board_{index:06d}"
            # These indices are new outputs in this experiment root, never inherited source indices.
            for folder, suffix in (("images", ".png"), ("labels", ".npy"),
                                   ("occlusion", ".npy"), ("meta", ".json")):
                (size_root / folder / f"{stem}{suffix}").unlink(missing_ok=True)
        if not missing:
            continue
        # Render contiguous missing ranges in one Blender invocation per profile.
        ranges: list[tuple[int, int]] = []
        start = previous = missing[0]
        for value in missing[1:]:
            if value == previous + 1:
                previous = value
                continue
            ranges.append((start, previous))
            start = previous = value
        ranges.append((start, previous))
        for first, last in ranges:
            command = [blender_path, "--background", "--factory-startup", "--python-exit-code", "1",
                       "--python", str(RENDERER), "--", "--out", str(size_root),
                       "--count", str(last - first + 1), "--start-index", str(first),
                       "--size", str(segment["size"]), "--seed", str(segment["render_seed"]),
                       "--width", "1280", "--height", "960", "--samples", str(args.samples),
                       "--threads", str(args.threads), "--render-engine", args.render_engine,
                       "--profile", segment["profile"], "--mixed-resolutions"]
            if segment.get("challenge_category"):
                command.extend(["--challenge-category", segment["challenge_category"]])
            print(f"\n[render] {segment['dataset']} size-{segment['size']} profile="
                  f"{segment.get('challenge_category') or segment['profile']} indices={first}-{last}", flush=True)
            subprocess.run(command, cwd=PROJECT, check=True)
            manifest["status"] = "rendering"
            manifest["updated_unix"] = time.time()
            atomic_json(manifest_path, manifest)


def verify_final(root: Path, args: argparse.Namespace, expected: dict[str, Any]) -> dict[str, Any]:
    inventories: dict[str, Any] = {"train": {}, "challenge": {}}
    for partition, key, profile_key in (("train-raw", "train", "train_profiles_by_size"),
                                        ("challenge-raw", "challenge", "challenge_profiles_by_size")):
        report = inspect_partition(root, partition, seed=args.seed, samples=args.samples,
                                   render_engine=args.render_engine)
        for size in SIZES:
            item = report[size]
            target_count = (expected["train_counts_by_size"] if key == "train"
                            else expected["challenge_counts_by_size"])[str(size)]
            target_profiles = expected[profile_key][str(size)]
            if item["count"] != target_count:
                raise RuntimeError(f"Final {partition} size-{size} count is {item['count']}; expected {target_count}")
            if item["profile_counts"] != {k: v for k, v in target_profiles.items() if v}:
                raise RuntimeError(
                    f"Final {partition} size-{size} profile counts differ: {item['profile_counts']} "
                    f"!= {target_profiles}")
            inventories[key][str(size)] = {
                "count": item["count"], "profile_counts": item["profile_counts"],
                "image_files": item["count"], "label_files": item["count"],
                "occlusion_files": item["count"], "meta_files": item["count"],
            }
    return inventories


def main() -> int:
    args = parse_args()
    if min(args.baseline_total, args.targeted_total, args.challenge_total) < 1:
        raise SystemExit("baseline/targeted/challenge totals must be positive")
    if args.seed < 0 or min(args.samples, args.threads) < 1:
        raise SystemExit("seed must be non-negative; samples and threads must be positive")
    out = args.out.expanduser().resolve()
    source = args.source.expanduser().resolve() if args.source else None
    if source == out:
        raise SystemExit("--source and --out must be different directories")
    config = {
        "seed": args.seed, "baseline_total": args.baseline_total,
        "targeted_total": args.targeted_total, "challenge_total": args.challenge_total,
        "samples": args.samples, "render_engine": args.render_engine,
        "sizes": list(SIZES), "targeted_profiles": list(TARGETED_PROFILES),
        "challenge_profiles": list(CHALLENGE_PROFILES),
        "density_policy": DENSITY_POLICY_VERSION,
        "density_occupancy_bands_percent": {str(k): [int(v[0] * 100), int(v[1] * 100)] for k, v in DENSE_OCCUPANCY_BANDS.items()},
        "density_group_seed_count_by_size": {str(k): [int(v[0]), int(v[1])] for k, v in DENSE_GROUP_COUNT_BANDS.items()},
        "dominant_color_share_percent": [int(DOMINANT_STONE_SHARE[0] * 100), int(DOMINANT_STONE_SHARE[1] * 100)],
        "split_policy": "ordinary corpus is split 80/10/10 during preparation; challenge is test-only",
    }
    manifest_path = out / "expanded-curriculum.json"
    expected = build_expected(args)

    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_config(manifest, args)
        if manifest.get("expected") != expected:
            raise RuntimeError("Expansion manifest targets differ from current code/configuration; existing corpus preserved.")
        if manifest.get("status") == "initializing":
            # The process may have stopped part-way through hard-linking the source.
            # Linking is idempotent, so finish the clone and persist the deterministic plan.
            source_info = manifest.get("source")
            if source_info:
                source_path = Path(source_info["root"])
                current_info = validate_source(source_path, seed=args.seed, samples=args.samples,
                                               render_engine=args.render_engine)
                for fingerprint_key in ("source_fingerprint_sha256", "run_manifest_sha256", "summary_sha256"):
                    recorded = source_info.get(fingerprint_key)
                    if recorded is not None and current_info.get(fingerprint_key) != recorded:
                        raise RuntimeError(
                            f"Source corpus provenance changed during expansion ({fingerprint_key}); refusing to continue.")
                skipped_density = clone_source(source_path, out)
                manifest["source"]["legacy_density_samples_regenerated"] = skipped_density
                atomic_json(manifest_path, manifest)
                if skipped_density:
                    print(f"[density-policy] skipped legacy dense-profile samples for regeneration: {skipped_density}", flush=True)
            segments = make_segments(out, args, expected)
            manifest["segments"] = segments
            manifest["status"] = "ready-to-render"
            manifest["updated_unix"] = time.time()
            atomic_json(manifest_path, manifest)
        else:
            # Re-running is idempotent; any partial new segments are rendered below.
            segments = manifest.get("segments", [])
    else:
        if out.exists() and any(out.iterdir()):
            raise RuntimeError(f"Output root is non-empty but has no {manifest_path.name}: {out}. "
                               "It has been preserved; choose another output root.")
        source_info = None
        if source and source.exists():
            # A pre-created but empty source directory is equivalent to no source.
            # If files exist, metadata-level validation is mandatory; root manifests
            # are optional for older render-only exports.
            has_raw = any(
                next((source / partition / f"size-{size}" / folder).glob(pattern), None) is not None
                for partition in ("train-raw", "challenge-raw")
                for size in SIZES
                for folder, pattern in (("images", "board_*.png"),
                                        ("labels", "board_*.npy"),
                                        ("occlusion", "board_*.npy"),
                                        ("meta", "board_*.json"))
            )
            if has_raw:
                try:
                    source_info = validate_source(source, seed=args.seed, samples=args.samples,
                                                  render_engine=args.render_engine)
                except Exception as exc:
                    # Never mutate or partially import an unproven source. Starting
                    # from scratch remains a supported path even when a stale source
                    # directory happens to exist beside the project.
                    print(f"[source-not-reused] {source}: {exc}", flush=True)
                    print("[source-not-reused] Preserving source and generating the full requested corpus.", flush=True)
                    source_info = None
        out.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema": SCHEMA, "config": config, "source": source_info,
            "expected": expected, "segments": [], "status": "initializing",
            "created_unix": time.time(), "updated_unix": time.time(),
        }
        atomic_json(manifest_path, manifest)
        if source_info:
            skipped_density = clone_source(source, out)
            manifest["source"]["legacy_density_samples_regenerated"] = skipped_density
            atomic_json(manifest_path, manifest)
            if skipped_density:
                print(f"[density-policy] skipped legacy dense-profile samples for regeneration: {skipped_density}", flush=True)
        segments = make_segments(out, args, expected)
        manifest["segments"] = segments
        manifest["status"] = "ready-to-render"
        manifest["updated_unix"] = time.time()
        atomic_json(manifest_path, manifest)

    print(f"[corpus] output={out}", flush=True)
    if manifest.get("source"):
        print(f"[corpus] reused existing v1.7 raw renders from {manifest['source']['root']}", flush=True)
    else:
        print("[corpus] no compatible source corpus found; generating all renders from scratch", flush=True)
    print(f"[corpus] target ordinary={args.baseline_total + args.targeted_total:,} "
          f"(baseline={args.baseline_total:,}, targeted={args.targeted_total:,}); "
          f"challenge={args.challenge_total:,}", flush=True)
    print(f"[corpus] challenge profiles={', '.join(CHALLENGE_PROFILES)}", flush=True)
    print(f"[corpus] dense occupancy bands={config['density_occupancy_bands_percent']}%; "
          f"dominant-color share={config['dominant_color_share_percent']}%", flush=True)

    render_missing(out, segments, args, manifest, manifest_path)
    inventory = verify_final(out, args, expected)
    manifest["inventory"] = inventory
    manifest["status"] = "complete"
    manifest["updated_unix"] = time.time()
    atomic_json(manifest_path, manifest)
    print("\n[corpus-complete] All raw artifacts and per-profile quotas verified.", flush=True)
    print(f"[corpus-complete] raw root: {out}", flush=True)
    print(f"[corpus-complete] manifest: {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
