#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Build the camera-degraded, full-frame ROI source corpus for 19.34.3.

This one-time preprocessing stage reuses the original Blender renders and
reproduces the v19.34 camera/ISP simulation deterministically. It deliberately
does NOT apply board ROI blur, crop, undistortion or perspective rectification;
the 19.34.3 trainer then emulates the four-click ROI blur/crop. Original raw and
prepared v19.34 datasets are read-only.

Default output: data/go-board-roi-source-v1/
  ordinary/prepared/size-N/{train,val,test}/{grid_images,meta,labels,occlusion}
  challenge/prepared/size-N/test/{grid_images,meta,labels,occlusion}

The split map is copied from the existing v19.34 prepared metadata, so no new
random split is introduced. Camera effects use the original v19.34 per-size
seeds and deterministic per-sample seed derivation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
from pipeline_paths import SHARED_RAW_ROOT, SHARED_PREPARED_ROOT, SHARED_ROI_SOURCE_ROOT
SIZES = (9, 13, 19)
V1934_SEEDS = {9: 942044, 13: 1352063, 19: 1962088}
SPLITS = ("train", "val", "test")
PREP_DIRS = ("grid_images", "meta", "labels", "occlusion")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def stat_inventory(root: Path) -> dict:
    out = {}
    for folder, pattern in (("images", "board_*.png"), ("labels", "board_*.npy"),
                            ("occlusion", "board_*.npy"), ("meta", "board_*.json")):
        paths = sorted((root / folder).glob(pattern))
        rows = []
        for path in paths:
            st = path.stat()
            rows.append([path.name, st.st_size, st.st_mtime_ns])
        out[folder] = rows
    out["sha256"] = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
    return out


def choose_raw_roots(raw_root: Path):
    """Resolve ordinary/challenge raw roots without guessing individual files."""
    candidates = [raw_root]
    if raw_root == SHARED_RAW_ROOT.resolve():
        candidates.append((SHARED_PREPARED_ROOT / "blender-raw-generated").resolve())
    for base in candidates:
        ordinary = base / "train-raw"
        challenge = base / "challenge-raw"
        if ordinary.is_dir() and challenge.is_dir():
            return ordinary, challenge
    raise FileNotFoundError(
        "Could not find both original raw corpora. Expected either "
        f"{raw_root / 'train-raw'} and {raw_root / 'challenge-raw'}, or the "
        "prepared-workspace generated-raw fallback under data/go-board-v19.34-end-to-end/" 
        "blender-raw-generated/. The preparation stage needs the original raw "
        "Blender renders; prepared grid_images cannot be unblurred."
    )


def split_map_from_reference(reference_size_root: Path, raw_size_root: Path,
                             *, challenge: bool) -> dict[str, str]:
    expected = {"test": "test"} if challenge else {name: name for name in SPLITS}
    mapping: dict[str, str] = {}
    for split in expected:
        meta_dir = reference_size_root / split / "meta"
        if not meta_dir.is_dir():
            raise FileNotFoundError(f"Original v19.34 split membership is missing: {meta_dir}")
        for path in sorted(meta_dir.glob("board_*.json")):
            if path.stem in mapping:
                raise RuntimeError(f"Sample occurs in multiple original splits: {path.stem}")
            mapping[path.stem] = split
    raw_images = {p.stem for p in (raw_size_root / "images").glob("board_*.png")}
    raw_labels = {p.stem for p in (raw_size_root / "labels").glob("board_*.npy")}
    raw_meta = {p.stem for p in (raw_size_root / "meta").glob("board_*.json")}
    raw_required = raw_images & raw_labels & raw_meta
    if not (raw_images == raw_labels == raw_meta):
        raise RuntimeError(
            f"Raw size-{reference_size_root.name} inventory is incomplete or has orphan files: "
            f"images={len(raw_images)}, labels={len(raw_labels)}, meta={len(raw_meta)}, "
            f"complete image/label/meta triples={len(raw_required)}"
        )
    missing = sorted(raw_required - set(mapping))
    extra = sorted(set(mapping) - raw_required)
    if missing or extra:
        raise RuntimeError(
            f"Raw/prepared membership mismatch at {reference_size_root}: "
            f"raw samples absent from original prepared splits={len(missing)}, "
            f"prepared samples absent from raw corpus={len(extra)}; "
            f"first missing={missing[:5]}, first extra={extra[:5]}"
        )
    return mapping


def code_fingerprint(project: Path) -> dict:
    # Only content-producing camera/preparation code belongs in this fingerprint.
    # The orchestration wrapper may gain CLI/path/resume improvements without
    # invalidating a complete camera-degraded source corpus. These dependencies
    # are identical in all three training run.
    files = (
        "prepare_dataset.py", "image_utils.py", "roi_blur.py",
        "camera_policy.py", "brightness_policy.py", "lighting_policy.py",
        "go_vision/framing.py",
    )
    hashes = {name: sha256_file(project / name) for name in files}
    return {"files": hashes,
            "sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}


def compatible_existing_source_spec(old_spec: dict, new_spec: dict) -> bool:
    """Recognize source corpora made by older orchestration wrappers.

    Raw inventories, original split membership, V19.34 camera seeds, and all
    image-content-producing dependencies must still match. The wrapper's own
    hash and output-mode bookkeeping are intentionally not content dependencies.
    """
    identity = ("raw_root", "ordinary_raw_root", "challenge_raw_root",
                "reference_root", "output_root", "sizes", "raw_inventory",
                "split_membership_sha256", "camera_simulation_seed_by_size")
    if any(old_spec.get(key) != new_spec.get(key) for key in identity):
        return False
    old_files = old_spec.get("implementation_fingerprint", {}).get("files", {})
    new_files = new_spec.get("implementation_fingerprint", {}).get("files", {})
    return bool(new_files) and all(old_files.get(name) == digest
                                   for name, digest in new_files.items())


def validate_split(root: Path, size: int, split: str, expected_stems: set[str] | None) -> dict:
    split_root = root / f"size-{size}" / split
    stems = {}
    if expected_stems is None:
        expected_stems = {p.stem for p in (split_root / "meta").glob("board_*.json")}
    for folder in PREP_DIRS:
        if not (split_root / folder).is_dir():
            raise RuntimeError(f"Prepared source stage is missing {split_root / folder}")
        pattern = "board_*.png" if folder == "grid_images" else ("board_*.npy" if folder in ("labels", "occlusion") else "board_*.json")
        stems[folder] = {p.stem for p in (split_root / folder).glob(pattern)}
    if any(v != expected_stems for v in stems.values()):
        raise RuntimeError(f"Prepared source files do not match the original {size}/{split} membership: "
                           f"{ {k: len(v) for k, v in stems.items()} }, expected={len(expected_stems)}")
    import numpy as np
    from PIL import Image
    for stem in sorted(expected_stems):
        meta_path = split_root / "meta" / f"{stem}.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("grid_image_is_unrectified") is not True:
            raise ValueError(f"ROI source is not unrectified: {meta_path}")
        if meta.get("grid_image_has_outside_roi_blur") is not False:
            raise ValueError(f"ROI source must be completely unblurred outside the new click polygon: {meta_path}")
        if meta.get("grid_roi_mode") != "full-frame":
            raise ValueError(f"ROI source was not prepared in full-frame mode: {meta_path}")
        if meta.get("grid_image_has_preapplied_roi"):
            raise ValueError(f"Unexpected pre-applied ROI in source: {meta_path}")
        points = np.asarray(meta.get("grid_points_distorted_px"), dtype=np.float32)
        if points.shape != (size, size, 2) or not np.isfinite(points).all():
            raise ValueError(f"Invalid full-frame grid point array: {meta_path}")
        if meta.get("grid_points_distorted_full_frame_px") is None:
            raise ValueError(f"Missing full-frame point coordinates: {meta_path}")
        img_path = split_root / "grid_images" / f"{stem}.png"
        with Image.open(img_path) as image:
            width, height = image.size
        if width != int(meta.get("grid_image_width_px", -1)) or height != int(meta.get("grid_image_height_px", -1)):
            raise ValueError(f"ROI source dimensions disagree with metadata: {img_path}")
        labels = np.load(split_root / "labels" / f"{stem}.npy", mmap_mode="r")
        occ = np.load(split_root / "occlusion" / f"{stem}.npy", mmap_mode="r")
        if labels.shape != (size, size) or occ.shape != (size, size):
            raise ValueError(f"Label shape mismatch in {split_root}: {stem}")
    return {folder: len(value) for folder, value in stems.items()}


def run_logged(command: list[str], log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n[roi-source] $ {' '.join(command)}", flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n===== START {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        proc = subprocess.Popen(command, cwd=PROJECT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line); sys.stdout.flush(); log.write(line); log.flush()
        code = proc.wait()
        log.write(f"===== EXIT {code} =====\n")
    if code:
        raise subprocess.CalledProcessError(code, command)


class DirectoryLock:
    def __init__(self, path: Path): self.path = path; self.owned = False
    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"pid": os.getpid(), "created": time.time()}
        # Reap a stale lock only when its recorded PID is definitely absent.
        # A live or permission-protected PID is treated conservatively.
        for attempt in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                break
            except FileExistsError:
                try:
                    existing = json.loads(self.path.read_text(encoding="utf-8"))
                    pid = int(existing.get("pid", -1))
                except Exception:
                    pid = -1
                if pid <= 0:
                    raise RuntimeError(f"Unrecognized preparation lock at {self.path}; preserving it for manual inspection.")
                try:
                    os.kill(pid, 0)
                    alive = True
                except ProcessLookupError:
                    alive = False
                except PermissionError:
                    alive = True
                if alive:
                    raise RuntimeError(f"Shared ROI source preparation is already running (PID {pid}): {self.path}")
                try:
                    self.path.unlink()
                except FileNotFoundError:
                    pass
                if attempt:
                    raise RuntimeError(f"Could not acquire preparation lock after reaping stale PID {pid}: {self.path}")
        else:
            raise RuntimeError(f"Could not acquire preparation lock: {self.path}")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        self.owned = True
        return self
    def __exit__(self, exc_type, exc, tb):
        if self.owned:
            try: self.path.unlink()
            except FileNotFoundError: pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, default=SHARED_RAW_ROOT)
    p.add_argument("--reference-root", type=Path, default=SHARED_PREPARED_ROOT)
    p.add_argument("--out", type=Path, default=SHARED_ROI_SOURCE_ROOT)
    p.add_argument("--sizes", type=int, nargs="+", choices=SIZES, default=list(SIZES))
    p.add_argument("--no-verify-only", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()

    raw_root = args.raw_root.expanduser().resolve()
    reference_root = args.reference_root.expanduser().resolve()
    out = args.out.expanduser().resolve()
    ordinary_raw, challenge_raw = choose_raw_roots(raw_root)
    # On a clean start the bootstrap prepares full-frame camera/noise inputs once.
    # Link those files into the ROI-source corpus instead of replaying all camera
    # effects. Existing v19.34 data is still accepted as split-membership
    # reference when an older completed ROI-source corpus is being reused.
    full_ordinary_ref = reference_root / "train-prepared-full-frame/prepared"
    full_challenge_ref = reference_root / "challenge-prepared-full-frame/prepared"
    legacy_ordinary_ref = reference_root / "train-prepared/prepared"
    legacy_challenge_ref = reference_root / "challenge-prepared/prepared"
    # A previous manifest-backed full-frame preparation may have been created
    # directly in the older canonical train-prepared folder. Recognize it too.
    if not full_ordinary_ref.is_dir() and legacy_ordinary_ref.is_dir():
        manifest = reference_root / "train-prepared/reprepare_manifest.json"
        try:
            if json.loads(manifest.read_text(encoding="utf-8")).get("spec", {}).get("grid_roi_mode") == "full-frame":
                full_ordinary_ref = legacy_ordinary_ref
        except Exception:
            pass
    if not full_challenge_ref.is_dir() and legacy_challenge_ref.is_dir():
        manifest = reference_root / "challenge-prepared/reprepare_manifest.json"
        try:
            if json.loads(manifest.read_text(encoding="utf-8")).get("spec", {}).get("grid_roi_mode") == "full-frame":
                full_challenge_ref = legacy_challenge_ref
        except Exception:
            pass

    def _is_full_frame_prepared(base: Path, challenge: bool) -> bool:
        if not base.is_dir():
            return False
        splits = ("test",) if challenge else SPLITS
        try:
            for n in args.sizes:
                raw_size = (challenge_raw if challenge else ordinary_raw) / f"size-{n}"
                expected_stems = {p.stem for p in (raw_size / "images").glob("board_*.png")}
                for split in splits:
                    validate_split(base, n, split, expected_stems if len(splits) == 1 else None)
                    split_root = base / f"size-{n}" / split
                    for meta_path in (split_root / "meta").glob("board_*.json"):
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        if (meta.get("grid_roi_mode") != "full-frame"
                                or meta.get("grid_image_is_full_frame_source") is not True
                                or meta.get("grid_image_has_outside_roi_blur") is not False
                                or meta.get("grid_image_has_preapplied_roi") is not False):
                            return False
            return True
        except Exception:
            return False

    use_prepared_full_frame = (_is_full_frame_prepared(full_ordinary_ref, False)
                               and _is_full_frame_prepared(full_challenge_ref, True))
    if use_prepared_full_frame:
        ordinary_ref, challenge_ref = full_ordinary_ref, full_challenge_ref
        print("[reuse] Full-frame camera/noise preparation already exists; ROI source will link to it without replaying camera effects.", flush=True)
    else:
        ordinary_ref, challenge_ref = legacy_ordinary_ref, legacy_challenge_ref
    if not ordinary_ref.is_dir() or not challenge_ref.is_dir():
        raise FileNotFoundError(
            f"Prepared reference data is missing under {reference_root}; expected either full-frame preparation "
            "or existing train-prepared/challenge-prepared data."
        )

    maps = {"ordinary": {}, "challenge": {}}
    raw_dirs = {"ordinary": ordinary_raw, "challenge": challenge_raw}
    ref_dirs = {"ordinary": ordinary_ref, "challenge": challenge_ref}
    raw_inventory = {}; membership_hashes = {}; expected = {"ordinary": {}, "challenge": {}}
    for n in args.sizes:
        for partition in ("ordinary", "challenge"):
            raw_size = raw_dirs[partition] / f"size-{n}"
            ref_size = ref_dirs[partition] / f"size-{n}"
            if not (raw_size / "images").is_dir():
                raise FileNotFoundError(f"Original raw size-{n} not found: {raw_size}")
            mapping = split_map_from_reference(ref_size, raw_size, challenge=(partition == "challenge"))
            maps[partition][n] = mapping
            raw_inventory[f"{partition}/{n}"] = stat_inventory(raw_size)
            membership_sha = hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest()
            membership_hashes[f"{partition}/{n}"] = membership_sha
            expected[partition][n] = {split: {stem for stem, value in mapping.items() if value == split}
                                      for split in (SPLITS if partition == "ordinary" else ("test",))}

    implementation = code_fingerprint(PROJECT)
    spec = {
        "schema": "go-board-roi-source-v1",
        "raw_root": str(raw_root), "ordinary_raw_root": str(ordinary_raw),
        "challenge_raw_root": str(challenge_raw), "reference_root": str(reference_root),
        "output_root": str(out), "sizes": list(args.sizes),
        "raw_inventory": raw_inventory, "split_membership_sha256": membership_hashes,
        "camera_simulation_seed_by_size": {str(n): V1934_SEEDS[n] for n in args.sizes},
        "preparation_mode": "camera-degraded-full-frame-unrectified-no-roi-no-state-images",
        "camera_effect_replay": ("none; linked to the already camera/noise-degraded full-frame preparation" if use_prepared_full_frame else "one deterministic replay from raw renders using v19.34 seeds"),
        "implementation_fingerprint": implementation,
    }
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "source_manifest.json"
    lock_path = out / ".prepare.lock"
    with DirectoryLock(lock_path):
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            old_spec = old.get("spec", {})
            if old_spec != spec:
                if compatible_existing_source_spec(old_spec, spec):
                    print("[reuse] Existing ROI-source content matches; accepting the newer shared orchestration manifest.", flush=True)
                    old["spec"] = spec
                    atomic_json(old, manifest_path)
                else:
                    raise RuntimeError(
                        f"Existing ROI-source corpus has different raw inputs, membership or preprocessing code: {manifest_path}. "
                        "It was preserved; choose a new --out folder rather than overwriting it."
                    )
            if old.get("status") == "complete":
                print(f"[reuse] Shared camera-degraded ROI source corpus is complete: {out}", flush=True)
                # Full integrity validation before allowing any consumer to continue.
                for n in args.sizes:
                    for split, stems in expected["ordinary"][n].items():
                        validate_split(out / "ordinary/prepared", n, split, stems)
                    for split, stems in expected["challenge"][n].items():
                        validate_split(out / "challenge/prepared", n, split, stems)
                return 0
        elif any(x.name != ".prepare.lock" for x in out.iterdir()):
            raise RuntimeError(f"Output folder exists but has no source manifest; preserving it: {out}")
        else:
            atomic_json({"spec": spec, "status": "in_progress", "started_at": time.time()}, manifest_path)

        control = out / "_control"; control.mkdir(parents=True, exist_ok=True)
        log_path = out / "preparation.log"
        preparer = PROJECT / "prepare_dataset.py"
        for partition in ("ordinary", "challenge"):
            for n in args.sizes:
                mapping = maps[partition][n]
                map_path = control / f"{partition}-size-{n}-split-map.json"
                if map_path.exists():
                    existing = json.loads(map_path.read_text(encoding="utf-8"))
                    if existing != mapping:
                        raise RuntimeError(f"Existing split map differs; preserving: {map_path}")
                else:
                    atomic_json(mapping, map_path)
                raw_size = raw_dirs[partition] / f"size-{n}"
                output_parent = out / partition / "prepared"
                output_parent.mkdir(parents=True, exist_ok=True)
                output_size = output_parent / f"size-{n}"
                reference_size = ref_dirs[partition] / f"size-{n}"
                if use_prepared_full_frame:
                    if output_size.is_symlink():
                        if output_size.resolve() != reference_size.resolve():
                            raise RuntimeError(f"ROI-source link points to a different prepared source; preserving it: {output_size}")
                    elif output_size.exists():
                        # Accept a previously materialized copy if it validates;
                        # otherwise preserve it before linking the canonical source.
                        existing_ok = True
                        try:
                            for split, stems in expected[partition][n].items():
                                validate_split(out / partition / "prepared", n, split, stems)
                        except Exception:
                            existing_ok = False
                        if not existing_ok:
                            preserved = output_size.with_name(output_size.name + f".preserved-{int(time.time())}")
                            suffix = 1
                            while preserved.exists():
                                suffix += 1
                                preserved = output_size.with_name(output_size.name + f".preserved-{int(time.time())}-{suffix}")
                            output_size.rename(preserved)
                            output_size.symlink_to(reference_size.resolve(), target_is_directory=True)
                    else:
                        output_size.symlink_to(reference_size.resolve(), target_is_directory=True)
                    print(f"[link] {partition} size-{n}: reusing full-frame camera/noise images at {reference_size}", flush=True)
                else:
                    output_size.mkdir(parents=True, exist_ok=True)
                    command = [sys.executable, str(preparer), "--input", str(raw_size),
                               "--out", str(output_size), "--size", str(n),
                               "--seed", str(V1934_SEEDS[n]), "--split-map", str(map_path),
                               "--grid-roi-mode", "full-frame", "--grid-only",
                               "--no-keep-perspective", "--resume"]
                    run_logged(command, log_path)
                for split, stems in expected[partition][n].items():
                    split_root = output_size / split
                    for folder in PREP_DIRS:
                        (split_root / folder).mkdir(parents=True, exist_ok=True)
                    counts = validate_split(out / partition / "prepared", n, split, stems)
                    print(f"[verified] {partition} size-{n}/{split}: {counts['grid_images']} images", flush=True)
        summary = {
            "schema": "go-board-roi-source-v1", "created_at": time.time(),
            "source": "original Blender raw renders from v19.13 raw corpus",
            "reference": ("full-frame camera/noise-degraded preparation reused directly" if use_prepared_full_frame else "original prepared split membership and deterministic camera-effect seeds"),
            "camera_degradation_replayed_once": not use_prepared_full_frame,
            "camera_degraded_prepared_inputs_reused_by_symlink": bool(use_prepared_full_frame),
            "roi_blur_applied_during_repreparation": False,
            "image_crop_applied_during_repreparation": False,
            "perspective_rectification_applied": False,
            "source_raw_and_v19_34_prepared_data_modified": False,
            "state_images_or_models_created": False,
            "ordinary_root": str(out / "ordinary/prepared"),
            "challenge_root": str(out / "challenge/prepared"),
            "split_membership_sha256": membership_hashes,
        }
        atomic_json(summary, out / "source_summary.json")
        atomic_json({"spec": spec, "status": "complete", "completed_at": time.time()}, manifest_path)
    print(f"\nShared ROI-source preparation complete: {out}", flush=True)
    print("This corpus is camera-degraded, full-frame, unrectified and has no prior ROI blur/crop.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
