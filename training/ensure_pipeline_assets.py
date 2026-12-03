#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Build the independent v1.7 10k/1.5k corpus and its 19.34.3 training assets.

This idempotent bootstrap expands only a compatible, manifest-backed v1.7 raw
corpus (or generates from scratch), prepares the experiment-owned full-frame
ordinary/challenge datasets, and trains/resumes all three state classifiers to
the requested epoch budget. It does not discover or reuse v26 data/checkpoints.

The only trained grid-detector implementation in this bundle is 19.34.3.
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
from pathlib import Path

from pipeline_paths import (
    SHARED_RAW_ROOT, SHARED_SOURCE_RAW_ROOT, SHARED_PREPARED_ROOT,
    SHARED_STATE_RUNS_ROOT, SHARED_ROI_SOURCE_ROOT,
)

SIZES = (9, 13, 19)
PROJECT = Path(__file__).resolve().parent
DEFAULT_RAW_ROOT = SHARED_RAW_ROOT
DEFAULT_DATA_ROOT = SHARED_PREPARED_ROOT
DEFAULT_RUNS_ROOT = SHARED_STATE_RUNS_ROOT
GENERATOR_DEFAULTS = {
    "seed": 20261028,
    "baseline_total": 6667,
    "targeted_total": 3333,
    "challenge_total": 1500,
    "samples": 12,
    "render_engine": "cycles",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_logged(command: list[str], log_path: Path, description: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n[{description}]\n$ {' '.join(map(str, command))}\nLog: {log_path}", flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n===== START {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        proc = subprocess.Popen(command, cwd=PROJECT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1,
                                env=os.environ.copy())
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        code = proc.wait()
        log.write(f"===== EXIT {code} =====\n")
    if code:
        raise subprocess.CalledProcessError(code, command)


def _readable_png(path: Path, *, expected_size: tuple[int, int] | None = None) -> tuple[int, int]:
    """Decode/verify a PNG rather than treating its filename as proof of validity."""
    from PIL import Image
    if not path.is_file() or path.stat().st_size < 100:
        raise ValueError(f"missing or implausibly small PNG: {path}")
    with Image.open(path) as image:
        size = image.size
        if image.format != "PNG" or size[0] <= 0 or size[1] <= 0:
            raise ValueError(f"invalid PNG container/dimensions: {path}")
        image.verify()
    if expected_size is not None and size != expected_size:
        raise ValueError(f"image dimensions {size} != expected {expected_size}: {path}")
    return size


def _read_state_arrays(label_path: Path, occlusion_path: Path, size: int) -> None:
    """Read arrays without pickle and enforce the training target contract."""
    import numpy as np
    label = np.load(label_path, mmap_mode="r", allow_pickle=False)
    occlusion = np.load(occlusion_path, mmap_mode="r", allow_pickle=False)
    if label.shape != (size, size) or label.dtype.kind not in "uib":
        raise ValueError(f"invalid state-label shape/dtype: {label_path} {label.shape} {label.dtype}")
    if not set(np.unique(label).tolist()).issubset({0, 1, 2}):
        raise ValueError(f"state labels contain values outside {{0,1,2}}: {label_path}")
    if occlusion.shape != (size, size) or occlusion.dtype.kind not in "uib":
        raise ValueError(f"invalid occlusion shape/dtype: {occlusion_path} {occlusion.shape} {occlusion.dtype}")
    if not set(np.unique(occlusion).tolist()).issubset({0, 1}):
        raise ValueError(f"occlusion labels contain values outside {{0,1}}: {occlusion_path}")


def raw_size_inventory_detailed(size_root: Path) -> tuple[bool, dict, list[str]]:
    """Validate raw artifacts and retain concise per-sample failure reasons."""
    folders = {"images": "board_*.png", "labels": "board_*.npy",
               "occlusion": "board_*.npy", "meta": "board_*.json"}
    stems = {name: {p.stem for p in (size_root / name).glob(pattern)}
             for name, pattern in folders.items()}
    counts = {name: len(values) for name, values in stems.items()}
    if not stems["images"]:
        return False, counts, ["no raw image files found"]
    if any(values != stems["images"] for values in stems.values()):
        missing = {name: sorted(stems["images"] - values)[:5]
                   for name, values in stems.items() if values != stems["images"]}
        extra = {name: sorted(values - stems["images"])[:5]
                 for name, values in stems.items() if values - stems["images"]}
        return False, counts, [f"artifact stem mismatch; missing={missing}; extra={extra}"]

    errors: list[str] = []
    try:
        expected_size = int(size_root.name.split("-", 1)[1])
        if expected_size not in SIZES:
            return False, counts, [f"unsupported size directory {size_root.name!r}"]
        from state_policy import dense_state_issues
        import numpy as np
        density_profiles = {"dense-crowded", "white-crowded", "black-crowded"}
        for stem in sorted(stems["images"]):
            try:
                meta_path = size_root / "meta" / f"{stem}.json"
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if not isinstance(meta, dict):
                    raise ValueError("metadata is not a JSON object")
                if int(meta.get("board_size", meta.get("size", -1))) != expected_size:
                    raise ValueError(f"board size metadata {meta.get('board_size', meta.get('size'))!r} != {expected_size}")
                image_size = _readable_png(size_root / "images" / f"{stem}.png")
                if int(meta.get("width", 0)) != image_size[0] or int(meta.get("height", 0)) != image_size[1]:
                    raise ValueError(f"image dimensions {image_size} disagree with metadata {(meta.get('width'), meta.get('height'))}")
                if not isinstance(meta.get("seed"), int) or meta["seed"] < 0:
                    raise ValueError(f"invalid render seed {meta.get('seed')!r}")
                if meta.get("render_engine") not in ("cycles", "eevee"):
                    raise ValueError(f"invalid render engine {meta.get('render_engine')!r}")
                if meta.get("render_engine") == "cycles" and int(meta.get("samples") or 0) < 1:
                    raise ValueError(f"invalid Cycles sample count {meta.get('samples')!r}")
                requested = str(meta.get("generation_profile", ""))
                actual = str(meta.get("difficulty_profile", requested))
                if not requested or not actual:
                    raise ValueError("generation_profile/difficulty_profile missing")
                label_path = size_root / "labels" / f"{stem}.npy"
                occ_path = size_root / "occlusion" / f"{stem}.npy"
                _read_state_arrays(label_path, occ_path, expected_size)
                if actual in density_profiles:
                    label = np.load(label_path, mmap_mode="r", allow_pickle=False)
                    issues = dense_state_issues(label, actual, meta)
                    if issues:
                        raise ValueError("; ".join(issues))
            except Exception as exc:
                errors.append(f"{stem}: {type(exc).__name__}: {exc}")
                if len(errors) >= 20:
                    errors.append("additional sample errors omitted")
                    break
    except Exception as exc:
        errors.append(f"inventory validation: {type(exc).__name__}: {exc}")
    return not errors, counts, errors


def raw_size_inventory(size_root: Path) -> tuple[bool, dict]:
    """Compatibility wrapper retaining the established two-value API."""
    valid, counts, _errors = raw_size_inventory_detailed(size_root)
    return valid, counts


def raw_corpus_inventory(base: Path, *, include_errors: bool = False):
    result = {}
    diagnostics = {}
    ok = True
    for partition in ("train-raw", "challenge-raw"):
        for size in SIZES:
            size_root = base / partition / f"size-{size}"
            valid, counts, errors = raw_size_inventory_detailed(size_root)
            key = f"{partition}/size-{size}"
            result[key] = counts
            if errors:
                diagnostics[key] = errors
            ok = ok and valid
    if include_errors:
        return ok, result, diagnostics
    return ok, result


def unique_preserved_path(path: Path, tag: str) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = path.with_name(f"{path.name}.{tag}-{stamp}")
    candidate = base
    counter = 1
    while candidate.exists():
        counter += 1
        candidate = path.with_name(f"{path.name}.{tag}-{stamp}-{counter}")
    return candidate


def preserve_directory(path: Path, tag: str) -> Path | None:
    if not path.exists():
        return None
    target = unique_preserved_path(path, tag)
    path.rename(target)
    print(f"[preserve] Existing directory moved intact to {target}", flush=True)
    return target


def select_or_generate_raw(raw_root: Path, source_raw_root: Path | None, data_root: Path,
                            blender: str, blender_threads: int, blender_samples: int,
                            seed: int, baseline_total: int, targeted_total: int,
                            challenge_total: int, logs: Path) -> Path:
    """Create the isolated v1.7 corpus, reusing only a compatible v1.7 source."""
    generation_root = raw_root.resolve()
    command = [sys.executable, str(PROJECT / "expand_curriculum.py"),
               "--out", str(generation_root), "--seed", str(seed),
               "--baseline-total", str(baseline_total),
               "--targeted-total", str(targeted_total),
               "--challenge-total", str(challenge_total),
               "--threads", str(blender_threads), "--samples", str(blender_samples),
               "--render-engine", "cycles", "--blender", blender]
    if source_raw_root is not None:
        command.extend(["--source", str(source_raw_root.resolve())])
    run_logged(command, logs / "expand-v17-curriculum.log", "v17-independent-curriculum")
    valid, inventory, diagnostics = raw_corpus_inventory(generation_root, include_errors=True)
    if not valid:
        raise RuntimeError(
            f"Expanded Blender raw corpus failed validation: {generation_root}; "
            f"inventory={inventory}; sample_diagnostics={diagnostics}"
        )
    expected = {
        "train-raw/size-9": (baseline_total + targeted_total + 2) // 3,
        "train-raw/size-13": (baseline_total + targeted_total + 1) // 3,
        "train-raw/size-19": (baseline_total + targeted_total) // 3,
        "challenge-raw/size-9": (challenge_total + 2) // 3,
        "challenge-raw/size-13": (challenge_total + 1) // 3,
        "challenge-raw/size-19": challenge_total // 3,
    }
    for key, total in expected.items():
        counts = inventory.get(key, {})
        if any(int(counts.get(name, 0)) != total for name in ("images", "labels", "occlusion", "meta")):
            raise RuntimeError(f"Expanded raw inventory count mismatch at {key}: expected {total}, got {counts}")
    print(f"[verified] Independent v1.7 corpus: {generation_root}; ordinary={baseline_total + targeted_total}, challenge={challenge_total}", flush=True)
    return generation_root


def prepared_inventory(root: Path, raw_base: Path, *, challenge: bool) -> tuple[bool, dict]:
    """Validate prepared artifacts, exact split quotas, and full-frame provenance.

    A matching set of filenames is not sufficient: this stage verifies that
    every source sample appears exactly once, that the 80/10/10 (or challenge
    all-test) split contract is intact, and that the dataset summary describes
    the full-frame camera-degraded input used by the grid detector.
    """
    import numpy as np
    from go_vision.framing import RECTIFIED_SIZE
    result: dict[str, dict] = {}
    ok = True
    for size in SIZES:
        raw_root = raw_base / ("challenge-raw" if challenge else "train-raw") / f"size-{size}"
        raw_stems = {p.stem for p in (raw_root / "images").glob("board_*.png")}
        raw_count = len(raw_stems)
        n_test = raw_count if challenge else int(round(raw_count * 0.10))
        n_val = 0 if challenge else int(round(raw_count * 0.10))
        expected_counts = {
            "train": 0 if challenge else raw_count - n_test - n_val,
            "val": 0 if challenge else n_val,
            "test": n_test,
        }
        size_root = root / "prepared" / f"size-{size}"
        summary_path = size_root / "dataset_summary.json"
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary_splits = summary.get("splits")
            if (not isinstance(summary, dict)
                    or int(summary.get("board_size", -1)) != size
                    or bool(summary.get("challenge_set_all_test")) is not bool(challenge)
                    or summary.get("grid_only") is not False
                    or summary.get("grid_roi_mode") != "full-frame"
                    or summary.get("camera_effects") is not True
                    or not isinstance(summary_splits, dict)
                    or {k: int(summary_splits.get(k, -1)) for k in ("train", "val", "test")} != expected_counts
                    or int(summary.get("images", -1)) != raw_count):
                raise ValueError("dataset summary does not match the full-frame split contract")
        except Exception as exc:
            ok = False
            result[f"{size}/summary"] = {"valid": False, "reason": str(exc)}
        else:
            result[f"{size}/summary"] = {"valid": True, "splits": expected_counts}

        expected_splits = ("test",) if challenge else ("train", "val", "test")
        observed: set[str] = set()
        actual_counts: dict[str, int] = {}
        for split in expected_splits:
            split_root = size_root / split
            folders = {
                "grid_images": ("grid_images", "board_*.png"),
                "sharp": ("sharp", "board_*.png"),
                "blurred": ("blurred", "board_*.png"),
                "labels": ("labels", "board_*.npy"),
                "occlusion": ("occlusion", "board_*.npy"),
                "meta": ("meta", "board_*.json"),
            }
            stems = {key: {p.stem for p in (split_root / folder).glob(pattern)}
                     for key, (folder, pattern) in folders.items()}
            split_stems = stems["meta"]
            split_count = expected_counts[split]
            actual_counts[split] = len(split_stems)
            if len(split_stems) != split_count or any(v != split_stems for v in stems.values()):
                ok = False
            if observed.intersection(split_stems):
                ok = False
            observed.update(split_stems)
            result[f"{size}/{split}"] = {k: len(v) for k, v in stems.items()}
            for stem in sorted(split_stems):
                try:
                    meta_path = split_root / "meta" / f"{stem}.json"
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if not isinstance(meta, dict) or int(meta.get("board_size", meta.get("size", -1))) != size:
                        raise ValueError("invalid prepared board-size metadata")
                    if meta.get("grid_roi_mode") != "full-frame" or meta.get("grid_image_is_full_frame_source") is not True:
                        raise ValueError("prepared sample is not a full-frame grid source")
                    grid_path = split_root / "grid_images" / f"{stem}.png"
                    grid_size = _readable_png(grid_path)
                    recorded_w = int(meta.get("grid_image_width_px", grid_size[0]))
                    recorded_h = int(meta.get("grid_image_height_px", grid_size[1]))
                    if grid_size != (recorded_w, recorded_h):
                        raise ValueError("grid image dimensions disagree with metadata")
                    _readable_png(split_root / "sharp" / f"{stem}.png",
                                  expected_size=(RECTIFIED_SIZE, RECTIFIED_SIZE))
                    _readable_png(split_root / "blurred" / f"{stem}.png",
                                  expected_size=(RECTIFIED_SIZE, RECTIFIED_SIZE))
                    label_path = split_root / "labels" / f"{stem}.npy"
                    occ_path = split_root / "occlusion" / f"{stem}.npy"
                    _read_state_arrays(label_path, occ_path, size)
                    points = np.asarray(meta.get("grid_points_distorted_full_frame_px"), dtype=np.float32)
                    if points.shape not in ((size * size, 2), (size, size, 2)) or not np.isfinite(points).all():
                        raise ValueError("full-frame prepared grid-point targets are missing or malformed")
                    if not isinstance(meta.get("camera_effects"), dict):
                        raise ValueError("prepared camera-effect metadata is missing")
                except Exception:
                    ok = False
                    result[f"{size}/{split}"].setdefault("invalid_samples", []).append(stem)

        # Empty unused split directories are harmless for the challenge set,
        # but no artifacts may leak into those directories.
        if challenge:
            for unused_split in ("train", "val"):
                unused_root = size_root / unused_split
                if unused_root.exists() and any(unused_root.rglob("board_*")):
                    ok = False
                    result[f"{size}/{unused_split}"] = {"unexpected_samples": True}
        if observed != raw_stems:
            ok = False
            result.setdefault(f"{size}/membership", {})["raw"] = raw_count
            result[f"{size}/membership"]["prepared"] = len(observed)
        result[f"{size}/actual_split_counts"] = actual_counts
    return ok, result


def _reprepare_manifest_mode(out: Path, raw_input: Path, *, challenge: bool) -> str | None:
    """Return a resumable mode for an existing, manifest-backed preparation."""
    manifest = out / "reprepare_manifest.json"
    if not manifest.is_file():
        return None
    try:
        spec = json.loads(manifest.read_text(encoding="utf-8")).get("spec", {})
    except Exception:
        return None
    expected_input = str(raw_input.resolve())
    if spec.get("input") != expected_input:
        return None
    if bool(spec.get("all_test_split")) != bool(challenge):
        return None
    if spec.get("grid_only") is True or spec.get("limit_images") is not None:
        return None
    mode = spec.get("grid_roi_mode")
    if mode not in ("blur-outside", "crop", "full-frame"):
        return None
    return str(mode)


def ensure_prepared(raw_base: Path, data_root: Path, logs: Path) -> tuple[Path, Path]:
    """Ensure a consistent train/challenge preparation pair exists.

    If both legacy v19.34 preparations are complete, reuse them unchanged.
    Otherwise prepare/reuse a *full-frame pair* for both partitions. This avoids
    mixing an old pre-blurred grid source for one partition with a new full-frame
    source for the other. On a clean start, one camera/noise pass creates both
    the state crops and unblurred grid source; the ROI-source stage links to it.
    """
    canonical = {
        "train": data_root / "train-prepared",
        "challenge": data_root / "challenge-prepared",
    }
    canonical_ok = {}
    canonical_inventory = {}
    for partition, challenge in (("train", False), ("challenge", True)):
        canonical_ok[partition], canonical_inventory[partition] = prepared_inventory(
            canonical[partition], raw_base, challenge=challenge)
    if all(canonical_ok.values()):
        for partition in ("train", "challenge"):
            print(f"[reuse] Complete existing {partition} preparation: {canonical[partition] / 'prepared'}", flush=True)
        return canonical["train"] / "prepared", canonical["challenge"] / "prepared"

    selected: dict[str, Path] = {}
    for partition, challenge in (("train", False), ("challenge", True)):
        raw_input = raw_base / ("challenge-raw" if challenge else "train-raw")
        target = data_root / f"{partition}-prepared-full-frame"
        is_ok, inventory = prepared_inventory(target, raw_base, challenge=challenge)
        if is_ok:
            print(f"[reuse] Complete full-frame {partition} preparation: {target / 'prepared'}", flush=True)
            selected[partition] = target
            continue

        # A matching full-frame manifest is safe to resume. Never resume a
        # partial legacy blur/crop preparation into this full-frame output.
        mode_existing = _reprepare_manifest_mode(target, raw_input, challenge=challenge)
        if target.exists() and mode_existing != "full-frame":
            preserve_directory(target, "incompatible-full-frame-preparation")
        target.mkdir(parents=True, exist_ok=True)
        manifest = target / "reprepare_manifest.json"
        command = [sys.executable, str(PROJECT / "reprepare_existing_raw.py"),
                   "--input", str(raw_input), "--out", str(target),
                   "--seed", "42017", "--state-border-cells", "2.75",
                   "--grid-roi-mode", "full-frame", "--no-contact-sheets"]
        if challenge:
            command.append("--all-test-split")
        if manifest.is_file():
            command.append("--resume")
            print(f"[resume] Continuing full-frame {partition} preparation from its manifest: {target}", flush=True)
        else:
            print(f"[build] Creating full-frame {partition} camera/noise preparation: {target}", flush=True)
        run_logged(command, logs / f"prepare-{partition}-data.log", f"prepare-{partition}-data")
        is_ok, inventory = prepared_inventory(target, raw_base, challenge=challenge)
        if not is_ok:
            raise RuntimeError(f"{partition} full-frame preparation failed integrity validation: {target}; {inventory}")
        selected[partition] = target

    return selected["train"] / "prepared", selected["challenge"] / "prepared"


def verify_state_checkpoint(path: Path, expected_size: int) -> dict:
    from go_vision.model import model_from_checkpoint
    model, payload = model_from_checkpoint(path, map_location="cpu")
    actual_size = int(getattr(model, "board_size", -1))
    if actual_size != expected_size:
        raise RuntimeError(f"Stone classifier board-size mismatch at {path}: expected {expected_size}, got {actual_size}. Existing models are never overwritten automatically.")
    details = {"path": str(path.resolve()), "sha256": sha256(path),
               "board_size": actual_size, "epoch": payload.get("epoch"),
               "grid_first": float(model.grid_first), "grid_last": float(model.grid_last)}
    del model
    return details



def prepared_state_data_fingerprint(size_root: Path) -> str:
    """Fingerprint the state trainer's train/validation inputs without rereading large PNG payloads."""
    digest = hashlib.sha256()
    for split in ("train", "val"):
        split_root = size_root / split
        for folder in ("meta", "labels", "occlusion", "sharp"):
            paths = sorted((split_root / folder).glob("*"))
            for path in paths:
                if not path.is_file():
                    continue
                stat = path.stat()
                relative = path.relative_to(size_root).as_posix()
                digest.update(relative.encode("utf-8"))
                digest.update(b"\0")
                if folder == "sharp":
                    digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
                else:
                    digest.update(bytes.fromhex(sha256(path)))
                digest.update(b"\n")
    return digest.hexdigest()


def next_state_attempt(runs_root: Path, size: int) -> Path:
    for attempt in range(2, 10000):
        candidate = runs_root / f"state-{size}-attempt-{attempt:02d}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not allocate a fresh state-model attempt for size-{size}")


def active_state_directory(runs_root: Path, size: int) -> tuple[Path, Path]:
    """Follow the active attempt across invocations, including after preservation."""
    base = runs_root / f"state-{size}"
    pointer = runs_root / f"state-{size}-active.json"
    if not pointer.is_file():
        return base, pointer
    try:
        payload = json.loads(pointer.read_text(encoding="utf-8"))
        directory_name = str(payload.get("directory", ""))
        if Path(directory_name).name != directory_name or not directory_name.startswith(f"state-{size}"):
            raise ValueError("active directory is not a safe state-model child directory")
        return runs_root / directory_name, pointer
    except Exception as exc:
        raise RuntimeError(f"Invalid active state-run pointer; preserving it for inspection: {pointer}: {exc}") from exc


def write_active_state_directory(pointer: Path, state_dir: Path) -> None:
    atomic_json(pointer, {"schema": "go-board-active-state-run-v1", "directory": state_dir.name})


def ensure_state_models(train_prepared: Path, runs_root: Path, logs: Path,
                        state_epochs: int, state_patience: int, state_threads: int) -> dict:
    result = {}
    for size in SIZES:
        dataset_root = train_prepared / f"size-{size}"
        dataset_sha = prepared_state_data_fingerprint(dataset_root)
        state_dir, active_pointer = active_state_directory(runs_root, size)
        implementation = {
            "train.py": sha256(PROJECT / "train.py"),
            "go_vision/data.py": sha256(PROJECT / "go_vision/data.py"),
            "go_vision/geometry.py": sha256(PROJECT / "go_vision/geometry.py"),
            "go_vision/framing.py": sha256(PROJECT / "go_vision/framing.py"),
            "go_vision/model.py": sha256(PROJECT / "go_vision/model.py"),
        }
        state_config = {
            "board_size": size, "dataset_sha256": dataset_sha,
            "epochs": state_epochs, "patience": state_patience,
            "batch_size": 4, "threads": state_threads, "workers": 0,
            "learning_rate": 0.0007, "weight_decay": 0.0001,
            "patch_size": 57, "patch_span_cells": 2.3333333333,
            "patch_input_mode": "two_branch", "patch_displacement": "on",
            "color_space": "lab", "blurred_view": "exclude",
            "position_features": "on", "geometry_features": "on",
            "embedding_dim": 48, "encoder_width": 40,
            "occlusion_loss_weight": 0.35, "seed": 20261111,
            "implementation_sha256": hashlib.sha256(
                json.dumps(implementation, sort_keys=True).encode()).hexdigest(),
        }
        state_config_sha = hashlib.sha256(
            json.dumps(state_config, sort_keys=True).encode()).hexdigest()
        best = state_dir / "best.pt"
        last = state_dir / "last.pt"
        marker = state_dir / "training-complete.json"
        config_path = state_dir / "run-config.json"
        saved_config = None
        if config_path.is_file():
            try:
                saved_config = json.loads(config_path.read_text(encoding="utf-8"))
            except Exception:
                saved_config = None
        completed = False
        if marker.is_file() and best.is_file() and last.is_file() and saved_config == state_config:
            try:
                done = json.loads(marker.read_text(encoding="utf-8"))
                completed = (done.get("completed") is True
                             and done.get("config_sha256") == state_config_sha
                             and int(done.get("epochs", -1)) == state_epochs
                             and int(done.get("patience", -1)) == state_patience
                             and int(done.get("completed_epoch", 0)) >= state_epochs
                             and done.get("dataset_sha256") == dataset_sha
                             and done.get("best_sha256") == sha256(best)
                             and done.get("last_sha256") == sha256(last))
            except Exception:
                completed = False
        if completed:
            print(f"[reuse] Completed {size}x{size} state model from this experiment: {best}", flush=True)
            info = verify_state_checkpoint(best, size)
            info["action"] = "reused-complete-experiment-checkpoint"
            result[str(size)] = info
            continue

        needs_preserve = False
        preserve_reason = "incompatible-state-run"
        if state_dir.exists() and any(state_dir.iterdir()):
            if saved_config != state_config:
                needs_preserve = True
                preserve_reason = "different-data-or-state-training-config"
            elif marker.is_file():
                try:
                    prior = json.loads(marker.read_text(encoding="utf-8"))
                    if (prior.get("dataset_sha256") not in (None, dataset_sha)
                            or (prior.get("last_sha256") and last.is_file()
                                and prior.get("last_sha256") != sha256(last))
                            or (prior.get("best_sha256") and best.is_file()
                                and prior.get("best_sha256") != sha256(best))):
                        needs_preserve = True
                        preserve_reason = "different-data-or-corrupt-state-checkpoint"
                except Exception:
                    needs_preserve = True
                    preserve_reason = "invalid-state-completion-marker"
            if not last.is_file():
                needs_preserve = True
                preserve_reason = "unresumable-state-run"
        if needs_preserve:
            preserve_directory(state_dir, preserve_reason)
            state_dir = next_state_attempt(runs_root, size)
            best, last = state_dir / "best.pt", state_dir / "last.pt"
            marker, config_path = state_dir / "training-complete.json", state_dir / "run-config.json"
        # The run-config is written before train.py starts, so train.py's own
        # args.out.mkdir() cannot create this directory for us.  Create the
        # selected base/attempt directory here, including fresh active-pointer
        # targets returned by next_state_attempt().
        state_dir.mkdir(parents=True, exist_ok=True)
        if not config_path.exists():
            config_path.write_text(json.dumps(state_config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        elif json.loads(config_path.read_text(encoding="utf-8")) != state_config:
            raise RuntimeError(f"State attempt has a conflicting run configuration; preserving it: {config_path}")
        write_active_state_directory(active_pointer, state_dir)
        command = [sys.executable, str(PROJECT / "train.py"),
                   "--data", str(train_prepared / f"size-{size}"),
                   "--out", str(state_dir), "--epochs", str(state_epochs),
                   "--batch-size", "4", "--threads", str(state_threads), "--workers", "0",
                   "--lr", "0.0007", "--weight-decay", "0.0001", "--patience", str(state_patience),
                   "--patch-size", "57", "--patch-span-cells", "2.3333333333",
                   "--patch-input-mode", "two_branch", "--patch-displacement", "on",
                   "--color-space", "lab", "--blurred-view", "exclude",
                   "--position-features", "on", "--geometry-features", "on",
                   "--embedding-dim", "48", "--encoder-width", "40",
                   "--occlusion-loss-weight", "0.35", "--seed", "20261111"]
        if last.is_file():
            command.extend(["--resume", str(last)])
            print(f"[resume] Continuing {size}x{size} state training from its own last.pt", flush=True)
        else:
            print(f"[train] Starting fresh {size}x{size} state model at {state_dir}", flush=True)
        run_logged(command, logs / f"train-state-{size}.log", f"train-state-{size}")
        if not best.is_file() or not last.is_file():
            raise RuntimeError(f"State-model trainer did not produce best.pt and last.pt in {state_dir}")
        import torch
        last_payload = torch.load(last, map_location="cpu", weights_only=False)
        completed_epoch = int(last_payload.get("epoch", 0))
        if completed_epoch < state_epochs:
            raise RuntimeError(f"State model size-{size} stopped at epoch {completed_epoch}; expected {state_epochs}. "
                               "The run was not marked complete and can be resumed.")
        atomic_json(marker, {
            "completed": True, "board_size": size, "epochs": state_epochs,
            "patience": state_patience, "completed_epoch": completed_epoch,
            "config_sha256": state_config_sha,
            "dataset_sha256": dataset_sha,
            "best_sha256": sha256(best), "last_sha256": sha256(last),
            "prepared_dataset": str(dataset_root.resolve()),
            "completed_at": time.time(),
        })
        info = verify_state_checkpoint(best, size)
        info["action"] = "trained-or-resumed-to-requested-epoch-budget"
        result[str(size)] = info
    return result



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT,
                        help="New experiment-owned raw corpus destination")
    parser.add_argument("--source-raw-root", type=Path, default=SHARED_SOURCE_RAW_ROOT,
                        help="Optional previous v1.7-generated raw corpus to reuse; never discovers v26")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--blender", default="blender")
    parser.add_argument("--blender-threads", type=int, default=16)
    parser.add_argument("--blender-samples", type=int, default=12)
    parser.add_argument("--generation-seed", type=int, default=GENERATOR_DEFAULTS["seed"])
    parser.add_argument("--baseline-total", type=int, default=GENERATOR_DEFAULTS["baseline_total"])
    parser.add_argument("--targeted-total", type=int, default=GENERATOR_DEFAULTS["targeted_total"])
    parser.add_argument("--challenge-total", type=int, default=GENERATOR_DEFAULTS["challenge_total"])
    parser.add_argument("--state-epochs", type=int, default=100)
    parser.add_argument("--state-patience", type=int, default=100)
    parser.add_argument("--state-threads", type=int, default=16)
    args = parser.parse_args()
    if min(args.blender_threads, args.blender_samples, args.state_epochs, args.state_patience, args.state_threads) < 1:
        parser.error("thread/sample/epoch/patience values must be positive")
    raw_root = args.raw_root.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    runs_root = args.runs_root.expanduser().resolve()
    logs = runs_root / "bootstrap-logs"
    assets_path = data_root / "pipeline-assets.json"
    data_root.mkdir(parents=True, exist_ok=True)

    selected_raw = select_or_generate_raw(raw_root, args.source_raw_root, data_root,
                                          args.blender, args.blender_threads,
                                          args.blender_samples, args.generation_seed,
                                          args.baseline_total, args.targeted_total,
                                          args.challenge_total, logs)

    train_prepared, challenge_prepared = ensure_prepared(selected_raw, data_root, logs)
    state_info = ensure_state_models(train_prepared, runs_root, logs,
                                     args.state_epochs, args.state_patience, args.state_threads)
    prepared_action = "reused or built from raw renders"

    asset_manifest = {
        "schema": "go-board-shared-pipeline-assets-v1",
        "raw_root": str(selected_raw.resolve()),
        "raw_manifest": str((selected_raw / "expanded-curriculum.json").resolve()),
        "reference_root": str(data_root.resolve()),
        "training_prepared_root": str(train_prepared.resolve()),
        "challenge_prepared_root": str(challenge_prepared.resolve()),
        "prepared_grid_source_mode": "experiment-owned full-frame preparation rebuilt from the expanded v1.7 raw corpus",
        "state_runs_root": str(runs_root.resolve()),
        "raw_inventory": raw_corpus_inventory(selected_raw)[1],
        "state_checkpoints_reused_or_built": state_info,
        "prepared_data_action": prepared_action,
        "generator_defaults_if_needed": {
            "seed": args.generation_seed, "baseline_total": args.baseline_total,
            "targeted_total": args.targeted_total, "challenge_total": args.challenge_total,
            "blender_threads": args.blender_threads, "samples": args.blender_samples,
            "render_engine": "cycles",
        },
        "updated_at": time.time(),
    }
    atomic_json(assets_path, asset_manifest)
    print(f"\n[assets-complete] Shared data and state-model inputs are ready: {assets_path}", flush=True)
    reused = [f"{size}x{size}" for size, item in state_info.items()
              if str(item.get("action", "")).startswith("reused-")]
    trained = [f"{size}x{size}" for size, item in state_info.items()
               if str(item.get("action", "")).startswith(("trained-", "resumed-"))]
    if reused:
        print(f"[assets-complete] Matching completed stone classifiers reused: {', '.join(reused)}", flush=True)
    if trained:
        print(f"[assets-complete] Stone classifiers trained/resumed in this run: {', '.join(trained)}", flush=True)
    if not reused and not trained:
        raise RuntimeError("State-model bootstrap produced no actions; refusing to mark the asset stage complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
