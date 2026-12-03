#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Re-prepare existing Blender renders without rendering or changing raw data.

The 19.34.3 bootstrap uses this only for a missing/incomplete prepared size. Output is
isolated from the legacy prepared corpus.  ``--resume`` is safe: an input/settings
manifest pins the source and parameters, complete sizes/samples are reused, and
partial samples are staged before missing artifacts are installed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from go_vision.framing import DEFAULT_BORDER_CELLS

SIZES = (9, 13, 19)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True,
                   help="Existing raw render root or one size folder containing images/labels/meta")
    p.add_argument("--out", type=Path, required=True,
                   help="Isolated output root; prepared/ and optional contact-sheets/ are created here")
    p.add_argument("--sizes", type=int, nargs="+", choices=SIZES, default=list(SIZES))
    p.add_argument("--seed", type=int, default=42017)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--test-fraction", type=float, default=0.10)
    p.add_argument("--blur-sigma-min", type=float, default=0.30)
    p.add_argument("--blur-sigma-max", type=float, default=0.85)
    p.add_argument("--limit-images", type=int, default=None)
    p.add_argument("--state-border-cells", type=float, default=DEFAULT_BORDER_CELLS)
    p.add_argument("--all-test-split", action="store_true")
    p.add_argument("--grid-roi-mode", choices=("blur-outside", "crop", "full-frame"), default="blur-outside")
    p.add_argument("--grid-crop-margin", type=float, default=0.10)
    p.add_argument("--no-camera-effects", action="store_true")
    p.add_argument("--no-contact-sheets", action="store_true")
    p.add_argument("--no-keep-perspective", action="store_true")
    p.add_argument("--grid-only", action="store_true",
                   help="Prepare grid_images, point metadata, and source state/occlusion labels only")
    p.add_argument("--resume", action="store_true",
                   help="Resume only if the stored raw-input/settings manifest matches exactly")
    return p.parse_args()


def infer_size(raw_size_dir: Path) -> int:
    import numpy as np
    labels = sorted((raw_size_dir / "labels").glob("board_*.npy"))
    for path in labels:
        try:
            shape = np.load(path, mmap_mode="r").shape
            if len(shape) == 2 and shape[0] == shape[1] and shape[0] in SIZES:
                return int(shape[0])
        except Exception:
            continue
    raise SystemExit(f"Could not infer board size from labels under {raw_size_dir / 'labels'}")


def run(command: list[str], description: str):
    print(f"\n[reprepare] {description}\n  {' '.join(command)}", flush=True)
    subprocess.run(command, check=True)


def _atomic_json(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _code_fingerprint(project: Path):
    # Fingerprint only shared preprocessing code. Grid-detector-specific geometry
    # modules are intentionally excluded so the three state sizes share identical
    # prepared images and labels.
    names = ("reprepare_existing_raw.py", "prepare_dataset.py", "roi_blur.py",
             "camera_policy.py", "brightness_policy.py", "lighting_policy.py",
             "go_vision/framing.py")
    hashes = {}
    for name in names:
        path = project / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes[name] = digest
    return {"files": hashes, "sha256": hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode()).hexdigest()}


def _raw_fingerprint(raw_dirs):
    h = hashlib.sha256(); inventory = {}
    for n, root in sorted(raw_dirs.items()):
        inventory[str(n)] = {}
        for folder in ("images", "labels", "occlusion", "meta"):
            files = sorted(x for x in (root / folder).glob("*") if x.is_file())
            inventory[str(n)][folder] = len(files)
            for f in files:
                st = f.stat()
                h.update(f"{n}/{folder}/{f.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest(), inventory


def _size_is_complete(prepared_size: Path, *, all_test_split: bool = False):
    counts = {}
    for split in (("test",) if all_test_split else ("train", "val", "test")):
        root = prepared_size / split
        patterns = {"grid_images": "board_*.png", "sharp": "board_*.png",
                    "blurred": "board_*.png", "meta": "board_*.json",
                    "labels": "board_*.npy", "occlusion": "board_*.npy"}
        stems = {k: {x.stem for x in (root / k).glob(pattern)} for k, pattern in patterns.items()}
        counts[split] = {k: len(v) for k, v in stems.items()}
        if not stems or len({len(v) for v in stems.values()}) != 1 or not len(next(iter(stems.values()))):
            return False, counts
        base = next(iter(stems.values()))
        if any(v != base for v in stems.values()):
            return False, counts
    return True, counts


def main():
    args = parse_args()
    source = args.input.expanduser().resolve(); out = args.out.expanduser().resolve()
    if not (0.0 < args.state_border_cells <= 10.0):
        raise SystemExit("--state-border-cells must be in (0, 10]")
    if not (0.0 <= args.grid_crop_margin <= 0.60):
        raise SystemExit("--grid-crop-margin must be between 0 and 0.60")
    if args.limit_images is not None and args.limit_images < 1:
        raise SystemExit("--limit-images must be >= 1")
    if not source.exists():
        raise SystemExit(f"Raw input directory does not exist: {source}")

    if (source / "images").is_dir():
        sizes = [infer_size(source)]; raw_dirs = {sizes[0]: source}
    else:
        sizes = list(dict.fromkeys(args.sizes))
        raw_dirs = {n: source / f"size-{n}" for n in sizes}
        missing = [str(x) for x in raw_dirs.values() if not (x / "images").is_dir()]
        if missing:
            raise SystemExit("Missing raw size folders:\n  " + "\n  ".join(missing))

    raw_hash, raw_counts = _raw_fingerprint(raw_dirs)
    project = Path(__file__).resolve().parent
    code_fp = _code_fingerprint(project)
    spec = {
        "input": str(source), "sizes": sizes, "raw_inventory_sha256": raw_hash,
        "preparation_implementation_fingerprint": code_fp,
        "raw_counts": raw_counts, "seed": args.seed, "val_fraction": args.val_fraction,
        "test_fraction": args.test_fraction, "blur_sigma_min": args.blur_sigma_min,
        "blur_sigma_max": args.blur_sigma_max,
        "state_border_cells": args.state_border_cells, "all_test_split": args.all_test_split,
        "grid_roi_mode": args.grid_roi_mode, "grid_crop_margin": args.grid_crop_margin,
        "no_camera_effects": args.no_camera_effects,
        "no_keep_perspective": args.no_keep_perspective,
        "grid_only": args.grid_only, "limit_images": args.limit_images,
        "no_contact_sheets": args.no_contact_sheets,
    }
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "reprepare_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("spec") != spec:
            raise SystemExit(f"Resume refused: raw inputs or preparation settings differ from {manifest_path}; existing outputs were preserved.")
    elif any(out.iterdir()) and args.resume:
        raise SystemExit(f"Non-empty output has no recognized preparation resume manifest: {out}; existing outputs were preserved.")
    elif any(out.iterdir()):
        raise SystemExit(f"Output directory is not empty: {out}; existing data will not be overwritten.")
    else:
        _atomic_json({"spec": spec, "status": "in_progress"}, manifest_path)

    preparer = project / "prepare_dataset.py"; inspector = project / "inspect_dataset.py"
    py = sys.executable; prepared_root = out / "prepared"; sheets = out / "contact-sheets"
    prepared_root.mkdir(parents=True, exist_ok=True)
    if not args.no_contact_sheets: sheets.mkdir(parents=True, exist_ok=True)
    summary = {"input_raw_root": str(source), "output_root": str(out), "renderer_invoked": False,
               "raw_images_modified": False, "grid_only": bool(args.grid_only),
               "state_border_cells_per_side": float(args.state_border_cells),
               "state_border_cells_total": float(2.0 * args.state_border_cells),
               "all_test_split": bool(args.all_test_split), "sizes": {}}

    for i, size in enumerate(sizes):
        raw = raw_dirs[size]; prepared_size = prepared_root / f"size-{size}"
        seed = args.seed + size * 100_003 + i * 10_007
        complete, counts = _size_is_complete(prepared_size, all_test_split=args.all_test_split) if prepared_size.exists() else (False, {})
        was_complete = complete
        if complete:
            print(f"[reuse] complete prepared size-{size}; no files rewritten", flush=True)
        else:
            cmd = [py, str(preparer), "--input", str(raw), "--out", str(prepared_size),
                   "--size", str(size), "--seed", str(seed),
                   "--val-fraction", str(args.val_fraction), "--test-fraction", str(args.test_fraction),
                   "--blur-sigma-min", str(args.blur_sigma_min), "--blur-sigma-max", str(args.blur_sigma_max),
                   "--grid-crop-margin", str(args.grid_crop_margin),
                   "--grid-roi-mode", args.grid_roi_mode, "--state-border-cells", str(args.state_border_cells),
                   "--resume"]
            if args.limit_images is not None: cmd.extend(["--limit-images", str(args.limit_images)])
            if args.no_camera_effects: cmd.append("--no-camera-effects")
            if args.no_keep_perspective: cmd.append("--no-keep-perspective")
            if args.grid_only: cmd.append("--grid-only")
            if args.all_test_split: cmd.append("--all-test-split")
            run(cmd, f"Prepare/resume missing {size}x{size} derived samples from existing raw renders (no Blender)")
            complete, counts = _size_is_complete(prepared_size, all_test_split=args.all_test_split)
            if not complete:
                raise RuntimeError(f"Prepared size-{size} still incomplete after safe resume: {counts}")

        summary["sizes"][str(size)] = {"raw_directory": str(raw), "prepared_directory": str(prepared_size),
                                       "counts": counts, "seed": seed, "reused": was_complete}
        if not args.no_contact_sheets:
            kinds = [("grid", "grid-input")]
            if not args.grid_only: kinds.append(("blurred", "blurred-state"))
            if not args.no_keep_perspective and not args.grid_only: kinds.insert(0, ("perspective", "perspective"))
            for kind, label in kinds:
                target = sheets / f"prepared-{label}-size-{size}.jpg"
                if target.is_file():
                    print(f"[reuse] contact sheet {target}", flush=True); continue
                run([py, str(inspector), "--raw", str(prepared_size), "--kind", kind,
                     "--out", str(target), "--count", "24"],
                    f"Create {kind} contact sheet for {size}x{size}")

    _atomic_json(summary, out / "reprepare_summary.json")
    _atomic_json({"spec": spec, "status": "complete", "summary": "reprepare_summary.json"}, manifest_path)
    print("\nRe-preparation complete. Raw Blender renders were not modified and Blender was not started.")
    print(f"Prepared data: {prepared_root}")
    if not args.no_contact_sheets: print(f"Contact sheets: {sheets}")
    print(f"Summary: {out / 'reprepare_summary.json'}")


if __name__ == "__main__":
    main()
