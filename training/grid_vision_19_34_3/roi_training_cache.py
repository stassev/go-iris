# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Persistent preprocessing cache for the 19.34.3 production-ROI trainer.

Each entry stores the emulated four-click ROI view, blur/crop transforms and
transformed grid coordinates. Cached entries are reused across epochs; image
processing is not repeated in the training loop once an entry exists. Legacy
phase-sidecar arrays in older cache entries are ignored for compatibility.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROI_VIEW_SCHEMA = 6  # soft edge-leakage scoring; unchanged for existing view-cache reuse
ROI_EMULATOR_KEY = "predict-image-click-quad-radial-v2-soft-edge-leakage-v2"
INPUT_SIZE = 512
ROI_SCENARIOS = ("expand_03", "expand_05", "expand_08", "corner_perturbed", "asymmetric")
# Fixed scenario-selection seed keeps single-view ROI choices deterministic
# across runs and checkout locations; it is independent of the optimizer seed.
ROI_SCENARIO_SELECTION_SEED = 20261102


def default_cache_root() -> Path:
    """Return the repository-local cache, unless explicitly overridden.

    Set GO_BOARD_ROI_CACHE or pass --roi-cache-dir to place shared cache data
    outside the repository.
    """
    override = os.environ.get("GO_BOARD_ROI_CACHE")
    if override:
        return Path(override).expanduser()
    from pipeline_paths import SHARED_ROI_CACHE_ROOT
    return SHARED_ROI_CACHE_ROOT


@lru_cache(maxsize=16384)
def _sha256_file_cached(path_text: str, size_bytes: int, mtime_ns: int, inode: int) -> str:
    # Per-process memoization prevents a full image reread/hash every epoch.
    # File size, nanosecond mtime and inode invalidate a replaced input.
    h = hashlib.sha256()
    with Path(path_text).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _sha256_file(path: Path) -> str:
    resolved = Path(path).resolve()
    st = resolved.stat()
    return _sha256_file_cached(str(resolved), int(st.st_size), int(st.st_mtime_ns), int(st.st_ino))


@lru_cache(maxsize=1)
def _fingerprint() -> str:
    """Stable source key for the ROI transform; retained for cache compatibility.

    Do not change this value unless the image/coordinate transformation changes.
    Old entries may contain extra phase arrays, which are ignored by this trainer.
    """
    return "43c5eebdf5401972c5013a410a4114e1c2bf039bb0ad353b7088294a6c53567f"


def stable_roi_scenario(image_path: Path | str, board_size: int,
                        selection_seed: int = ROI_SCENARIO_SELECTION_SEED) -> str:
    """Choose one pseudorandom click scenario, stable across runs and releases.

    The selection is derived from source-image bytes, board size and a fixed
    public seed—not model version, absolute path, epoch RNG, or Python hash().
    Therefore the same source image selects the same scenario across repeated
    runs and different checkout directories.
    """
    image_path = Path(image_path)
    digest = hashlib.sha256()
    digest.update(b"go-board-production-roi-scenario-v1\0")
    digest.update(str(int(selection_seed)).encode("ascii"))
    digest.update(b"\0")
    digest.update(str(int(board_size)).encode("ascii"))
    digest.update(b"\0")
    digest.update(bytes.fromhex(_sha256_file(image_path)))
    index = int.from_bytes(digest.digest()[:8], "little") % len(ROI_SCENARIOS)
    return ROI_SCENARIOS[index]



def balanced_roi_scenario(image_path: Path | str, board_size: int) -> str:
    """Assign validation images deterministically and evenly across ROI scenarios.

    This deliberately matches the original 19.34.3 balanced assignment, so v19 and
    19.34.3 validate on the same scenario for each source image. It does not affect
    the expensive ROI-view cache key or the cached pixels.
    """
    stem = Path(image_path).stem
    digest = hashlib.sha256(f"{int(board_size)}|{stem}".encode("utf-8")).digest()
    index = int.from_bytes(digest[:4], "little") % len(ROI_SCENARIOS)
    return ROI_SCENARIOS[index]

def _save_jpeg_atomic(path: Path, rgb: np.ndarray, quality: int = 92):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + f".{os.getpid()}.tmp.jpg")
    try:
        Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(
            tmp, format="JPEG", quality=int(quality), optimize=True, progressive=True)
        os.replace(tmp, path)
    finally:
        try: tmp.unlink()
        except FileNotFoundError: pass


def _write_roi_previews(root: Path, key: str, image_path: Path,
                        points: np.ndarray, board_size: int, scenario: str,
                        model_canvas: np.ndarray, *, blurred_full_frame=None,
                        polygon_source=None, bbox=None, blur_diag=None):
    """Export a full-frame outside-blurred view and the final model input.

    The compressed NPZ remains the training cache. These JPEGs are intentionally
    separate so a user can inspect what the simulated four clicks actually fed
    to the CNN without opening an NPZ file.
    """
    safe_stem = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in image_path.stem)[:80]
    preview_name = f"size-{int(board_size)}-{safe_stem}-{scenario}-{key[:12]}"
    full_path = root / "previews" / "full-frame-blurred" / f"{preview_name}.jpg"
    model_path = root / "previews" / "model-input" / f"{preview_name}.jpg"
    meta_path = root / "previews" / "metadata" / f"{preview_name}.json"
    readme = root / "previews" / "README.md"
    if not readme.exists():
        readme.parent.mkdir(parents=True, exist_ok=True)
        readme.write_text(
            "# Production ROI preview exports\n\n"
            "- `full-frame-blurred/`: camera-degraded full-frame image after the simulated four-corner ROI selection and outside-ROI blur.\n"
            "- `model-input/`: final 512x512 crop/letterbox actually provided to the grid network, before photometric/D4 augmentation.\n"
            "- `metadata/`: per-view JSON with the original source path, selected scenario, ROI polygon, crop bounding box and blur diagnostics.\n\n"
            "The training cache itself remains in `../roi-views/*.npz`; these JPEGs are inspectable previews and do not replace the cached training arrays.\n",
            encoding="utf-8")
    if not full_path.is_file():
        if blurred_full_frame is None:
            from .roi_simulation import production_roi_preprocess
            with Image.open(image_path) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
            seed = int.from_bytes(bytes.fromhex(key[:16]), "little")
            rng = np.random.default_rng(seed)
            blurred_full_frame, polygon_source, bbox, blur_diag = production_roi_preprocess(
                rgb, points, scenario, rng, prepared_sharp_roi=None)
        _save_jpeg_atomic(full_path, blurred_full_frame)
    if not model_path.is_file():
        _save_jpeg_atomic(model_path, model_canvas)
    if not meta_path.is_file():
        geometry = (blur_diag or {}).get("roi_geometry_diagnostics", {}) if isinstance(blur_diag, dict) else {}
        meta = {
            "cache_key": key,
            "source_image": str(image_path),
            "board_size": int(board_size),
            "roi_scenario": scenario,
            "roi_geometry_diagnostics": geometry,
            "fallback_axis_aligned_rectangle": False,
            "preview_files": {
                "full_frame_blurred": str(full_path),
                "model_input_after_crop_letterbox": str(model_path),
            },
            "roi_polygon_source_px": (np.asarray(polygon_source).astype(float).tolist()
                                       if polygon_source is not None else None),
            "roi_bbox_source_xywh": (np.asarray(bbox).astype(float).tolist()
                                      if bbox is not None else None),
            "blur_diagnostics": {k: float(v) for k, v in (blur_diag or {}).items()
                                 if isinstance(v, (int, float, np.number))},
            "note": "full_frame_blurred shows the exact image after four-click outside-ROI blur; model_input_after_crop_letterbox is the 512x512 CNN input before photometric/D4 augmentation",
        }
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = meta_path.with_name(meta_path.name + f".{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, meta_path)
        finally:
            try: tmp.unlink()
            except FileNotFoundError: pass


def _letterbox(rgb: np.ndarray, size: int = INPUT_SIZE, fill: int = 18):
    h, w = rgb.shape[:2]
    if h < 2 or w < 2:
        raise ValueError(f"Invalid image shape {rgb.shape}")
    scale = min(size / float(w), size / float(h))
    rw = max(1, int(round(w * scale))); rh = max(1, int(round(h * scale)))
    resized = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    left = (size - rw) // 2; top = (size - rh) // 2
    canvas = np.full((size, size, 3), fill, dtype=np.uint8)
    canvas[top:top + rh, left:left + rw] = resized
    return canvas, {"scale": float(scale), "left": float(left), "top": float(top),
                    "resized_width": rw, "resized_height": rh,
                    "source_width": w, "source_height": h, "canvas_size": size}


def _map_points(points: np.ndarray, transform: dict) -> np.ndarray:
    p = np.asarray(points, dtype=np.float32)
    out = p.copy()
    out[..., 0] = p[..., 0] * transform["scale"] + transform["left"]
    out[..., 1] = p[..., 1] * transform["scale"] + transform["top"]
    return out


def _atomic_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        try: tmp.unlink()
        except FileNotFoundError: pass


class _FileLock:
    def __init__(self, path: Path, timeout: float = 900.0):
        self.path = path; self.timeout = float(timeout); self.fd = None
    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                os.write(self.fd, json.dumps({"pid": os.getpid(), "created": time.time()}).encode())
                return self
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for shared ROI cache lock: {self.path}")
                # Reap only a lock whose PID is definitely no longer alive.
                try:
                    payload = json.loads(self.path.read_text(encoding="utf-8"))
                    pid = int(payload.get("pid", -1))
                except Exception:
                    pid = -1
                if pid > 0:
                    try: os.kill(pid, 0); alive = True
                    except ProcessLookupError: alive = False
                    except PermissionError: alive = True
                    if not alive:
                        try: self.path.unlink()
                        except FileNotFoundError: pass
                        continue
                time.sleep(0.15)
    def __exit__(self, exc_type, exc, tb):
        if self.fd is not None:
            os.close(self.fd)
            try: self.path.unlink()
            except FileNotFoundError: pass


def _source_key(image_path: Path, points: np.ndarray, board_size: int, fp: str) -> str:
    p = np.ascontiguousarray(points, dtype="<f4")
    h = hashlib.sha256()
    h.update(_sha256_file(image_path).encode())
    h.update(str(int(board_size)).encode())
    h.update(p.tobytes())
    h.update(fp.encode())
    return h.hexdigest()


def _roi_scenario_fallback_order(source_key: str, preferred: str):
    """Preferred scenario first, then stable per-image ordering of alternatives."""
    remaining = [s for s in ROI_SCENARIOS if s != preferred]
    remaining.sort(key=lambda s: hashlib.sha256(
        f"{source_key}|roi-fallback-v2|{s}".encode("utf-8")).digest())
    return (preferred, *remaining)


def get_or_create_roi_view(image_path, points, board_size: int, scenario: str,
                           cache_dir: Path | str | None = None):
    """Return a deterministic production-ROI view, trying alternate click cases on failure.

    ``scenario`` is the preferred content-hash-selected scenario. Alternate click
    cases are tried only when the four-click polygon/crop itself is invalid. Edge
    grid intersections outside that polygon do not invalidate a view: they receive
    pointwise soft ROI weights exactly as in production matching. No axis-aligned
    rectangle or full-frame bypass is permitted.

    The cache schema and key are deliberately stable so previously prepared
    19.34.3 ROI views remain reusable. Older entries may contain unused geometric
    phase-sidecar arrays; those are ignored. New entries store only the data needed
    by the 19.34.3 D4+ROI training objective.
    """
    from .roi_simulation import production_roi_preprocess
    image_path = Path(image_path).resolve()
    points = np.asarray(points, dtype=np.float32).reshape(int(board_size), int(board_size), 2)
    if scenario not in ROI_SCENARIOS:
        raise ValueError(f"Unknown production ROI scenario: {scenario}")
    root = Path(cache_dir).expanduser() if cache_dir is not None else default_cache_root()
    fp = _fingerprint()
    source_key = _source_key(image_path, points, int(board_size), fp)
    scenario_order = _roi_scenario_fallback_order(source_key, scenario)

    # Do not read/decode the source image on a cache hit: this function is also
    # consulted by __getitem__ during training, where a cache hit must be cheap.
    rgb = None
    errors = []
    for fallback_index, actual_scenario in enumerate(scenario_order):
        key = hashlib.sha256(
            f"{source_key}|{ROI_EMULATOR_KEY}|scenario={actual_scenario}".encode("utf-8")
        ).hexdigest()
        path = root / "roi-views" / f"{key}.npz"

        def read_cached():
            with np.load(path, allow_pickle=False) as z:
                if int(z["schema"]) != ROI_VIEW_SCHEMA or str(z["source_key"].item()) != source_key:
                    raise ValueError("ROI cache schema or source fingerprint mismatch")
                if str(z["scenario"].item()) != actual_scenario:
                    raise ValueError("ROI cache scenario mismatch")
                view = {k: z[k] for k in z.files}
            blur_diag = {
                "roi_geometry_diagnostics": json.loads(str(view["roi_geometry_json"].item()))
                if "roi_geometry_json" in view else {},
            }
            _write_roi_previews(
                root, key, image_path, points, int(board_size), actual_scenario,
                np.asarray(view["canvas"], dtype=np.uint8),
                polygon_source=np.asarray(view["roi_polygon_source"], dtype=np.float32),
                bbox=np.asarray(view["bbox_source"], dtype=np.float32),
                blur_diag=blur_diag,
            )
            return view

        if path.is_file():
            try:
                view = read_cached()
                view["requested_scenario"] = np.asarray(scenario)
                view["fallback_index"] = np.asarray(fallback_index, dtype=np.int32)
                return view, True
            except Exception as exc:
                errors.append(f"{actual_scenario}: stale/corrupt cache ({type(exc).__name__}: {exc})")

        with _FileLock(path.with_suffix(".lock")):
            if path.is_file():
                try:
                    view = read_cached()
                    view["requested_scenario"] = np.asarray(scenario)
                    view["fallback_index"] = np.asarray(fallback_index, dtype=np.int32)
                    return view, True
                except Exception as exc:
                    errors.append(f"{actual_scenario}: stale/corrupt cache ({type(exc).__name__}: {exc})")
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        pass

            try:
                if rgb is None:
                    with Image.open(image_path) as image:
                        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
                detector_rgb, polygon_source, bbox, blur_diag = production_roi_preprocess(
                    rgb, points, actual_scenario, rng=None, prepared_sharp_roi=None)
                full_canvas, full_t = _letterbox(detector_rgb)
                full_points = _map_points(points, full_t)
                polygon_full = _map_points(polygon_source, full_t)
                bx, by, bw, bh = (float(v) for v in bbox)
                mapped = _map_points(np.asarray([[bx, by], [bx + bw, by + bh]], dtype=np.float32), full_t)
                x0 = max(0, int(np.floor(mapped[0, 0]))); y0 = max(0, int(np.floor(mapped[0, 1])))
                x1 = min(INPUT_SIZE, int(np.ceil(mapped[1, 0]))); y1 = min(INPUT_SIZE, int(np.ceil(mapped[1, 1])))
                if x1 - x0 < 16 or y1 - y0 < 16:
                    raise RuntimeError(f"Production ROI maps to degenerate crop for {image_path}")
                crop, crop_t = _letterbox(full_canvas[y0:y1, x0:x1])
                scale = float(crop_t["scale"])
                tx = float(crop_t["left"] - x0 * scale)
                ty = float(crop_t["top"] - y0 * scale)
                points_model = full_points.copy()
                points_model[..., 0] = (full_points[..., 0] - x0) * scale + crop_t["left"]
                points_model[..., 1] = (full_points[..., 1] - y0) * scale + crop_t["top"]

                if not np.isfinite(points_model).all():
                    raise RuntimeError(
                        f"Supervised labelled grid coordinates contain non-finite values for {image_path}"
                    )
                geometry = dict(blur_diag.get("roi_geometry_diagnostics", {}))
                geometry.update({
                    "requested_scenario": scenario,
                    "actual_scenario": actual_scenario,
                    "scenario_fallback_index": int(fallback_index),
                    "scenario_fallback_used": bool(fallback_index > 0),
                })
                blur_diag["roi_geometry_diagnostics"] = geometry
                _atomic_npz(
                    path, schema=np.asarray(ROI_VIEW_SCHEMA, np.int32),
                    source_key=np.asarray(source_key), scenario=np.asarray(actual_scenario),
                    canvas=crop, points_model=points_model.astype(np.float32),
                    full_points=full_points.astype(np.float32),
                    roi_polygon_source=np.asarray(polygon_source, dtype=np.float32),
                    roi_polygon_full=polygon_full.astype(np.float32),
                    bbox_source=np.asarray(bbox, dtype=np.float32),
                    roi_geometry_json=np.asarray(json.dumps(geometry, sort_keys=True)),
                    affine=np.asarray([scale, tx, ty], dtype=np.float32),
                    crop_window=np.asarray([x0, y0, x1, y1], dtype=np.int32),
                    blur_sigma_px=np.asarray(blur_diag.get("blur_sigma_px", np.nan), np.float32),
                    feather_width_px=np.asarray(blur_diag.get("feather_width_px", np.nan), np.float32),
                    requested_scenario=np.asarray(scenario),
                    fallback_index=np.asarray(fallback_index, np.int32),
                )
                _write_roi_previews(
                    root, key, image_path, points, int(board_size), actual_scenario,
                    crop, blurred_full_frame=detector_rgb,
                    polygon_source=polygon_source, bbox=bbox, blur_diag=blur_diag)
                view = read_cached()
                view["requested_scenario"] = np.asarray(scenario)
                view["fallback_index"] = np.asarray(fallback_index, dtype=np.int32)
                return view, False
            except Exception as exc:
                errors.append(f"{actual_scenario}: {type(exc).__name__}: {exc}")
                continue

    detail = "\n  ".join(errors[-len(ROI_SCENARIOS):])
    raise RuntimeError(
        f"No production ROI scenario succeeded for {image_path}. Tried all {len(ROI_SCENARIOS)} "
        f"scenarios in deterministic order; no axis-aligned fallback is allowed.\n  {detail}"
    )


def prepare_dataset_cache(records, *, image_index=0, points_loader=None, cache_dir=None,
                          scenarios=ROI_SCENARIOS, description="train"):
    """Prewarm all requested deterministic views before the first training epoch."""
    built = hits = 0
    total = len(records) * len(scenarios)
    for index, record in enumerate(records, 1):
        image_path = Path(record[image_index])
        if points_loader is None:
            raise ValueError("points_loader is required")
        points, board_size = points_loader(record)
        for scenario in scenarios:
            _view, hit = get_or_create_roi_view(image_path, points, board_size, scenario, cache_dir)
            hits += int(hit); built += int(not hit)
        if index == 1 or index % 100 == 0 or index == len(records):
            print(f"[roi-cache] {description}: {index}/{len(records)} source images; "
                  f"{hits} cached views reused, {built} new views", flush=True)
    return {"source_images": len(records), "views": total, "cache_hits": hits,
            "views_built": built, "cache_root": str(Path(cache_dir).expanduser() if cache_dir else default_cache_root())}
