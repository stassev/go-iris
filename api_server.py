#!/usr/bin/env python3
# Copyright (C) 2026 Svetlin Tassev. SPDX-License-Identifier: GPL-3.0-or-later
"""Local HTTP API for Go-Board-Fellow-NN.

Neural inference is delegated to the 19.34.3 production Python pipeline.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

SITE_DIR = ROOT / "site"
ARTIFACTS_DIR = Path(os.environ.get("GO_BOARD_ARTIFACTS_DIR", str(ROOT / "artifacts"))).expanduser().resolve()
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

from training.pipeline_paths import SHARED_GRID_CHECKPOINT, SHARED_STATE_RUNS_ROOT


def _preferred_checkpoint(env_name: str, candidates: list[Path]) -> Path:
    """Explicit environment setting wins; otherwise reuse an existing trained asset."""
    configured = os.environ.get(env_name)
    if configured:
        return Path(configured).expanduser().resolve()
    for candidate in candidates:
        if candidate.is_file():
            return candidate.expanduser().resolve()
    return candidates[0].expanduser().resolve()


GRID_CHECKPOINT = _preferred_checkpoint("GO_BOARD_GRID_CHECKPOINT", [
    SHARED_GRID_CHECKPOINT, ROOT / "models/grid-19.34.3/best.pt",
])
STATE_CHECKPOINTS = {
    size: _preferred_checkpoint(f"GO_BOARD_STATE_{size}_CHECKPOINT", [
        SHARED_STATE_RUNS_ROOT / f"state-{size}" / "best.pt",
        ROOT / f"models/state-{size}/best.pt",
    ])
    for size in (9, 13, 19)
}
VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
GRID_PIPELINE = "19.34.3"
DEFAULT_THREADS = max(1, min(16, int(os.environ.get("GO_BOARD_THREADS", "16"))))
MAX_THREADS = max(1, min(32, int(os.environ.get("GO_BOARD_MAX_THREADS", "16"))))
MAX_UPLOAD_MB = max(1, int(os.environ.get("GO_BOARD_MAX_UPLOAD_MB", "25")))
PREDICT_TIMEOUT_SECONDS = max(30, int(os.environ.get("GO_BOARD_PREDICT_TIMEOUT", "300")))
MAX_CONCURRENT_PREDICTIONS = max(1, int(os.environ.get("GO_BOARD_MAX_CONCURRENT_PREDICTIONS", "1")))
PREDICTION_SEMAPHORE = asyncio.Semaphore(MAX_CONCURRENT_PREDICTIONS)

app = FastAPI(
    title="Go-Board-Fellow-NN API",
    version=VERSION,
    description="Go-board recognition using automatic 19.34.3 calibration or manual twenty-control camera calibration, followed by size-specific stone-state models.",
)

origins_raw = os.environ.get("GO_BOARD_CORS_ORIGINS", "")
origins = [item.strip() for item in origins_raw.split(",") if item.strip()]
if origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )


def _file_fingerprint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"configured": True, "available": False, "path": str(path), "name": path.name}
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return {
        "configured": True,
        "available": True,
        "path": str(path),
        "name": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": h.hexdigest(),
    }


def _load_status() -> dict[str, Any]:
    states = {str(n): _file_fingerprint(p) for n, p in STATE_CHECKPOINTS.items()}
    grid = _file_fingerprint(GRID_CHECKPOINT)
    state_ready = all(item["available"] for item in states.values())
    return {
        "grid_pipeline": GRID_PIPELINE,
        "grid_detector": grid,
        "state_classifiers": states,
        "state_ready": state_ready,
        "manual_grid_ready": state_ready,
        "automatic_grid_ready": bool(grid["available"] and state_ready),
        "threads": DEFAULT_THREADS,
        "max_upload_mb": MAX_UPLOAD_MB,
        "inference_runtime": "Python / PyTorch CPU or supported PyTorch device",
    }


def _safe_rows(path: Path) -> list[str]:
    if not path.is_file():
        return []
    rows = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return []
    n = len(rows)
    if n not in (9, 13, 19) or any(len(row) != n for row in rows):
        raise ValueError(f"Unexpected board text shape in {path.name}")
    return rows


def _artifact_map(job_dir: Path, job_id: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(job_dir.iterdir()):
        if not path.is_file() or path.name in {"input.jpg", "input.jpeg", "input.png", "input.webp", "input.bmp"}:
            continue
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".json", ".txt", ".csv"}:
            result[path.name] = f"/artifacts/{job_id}/{path.name}"
    return result


def _parse_roi(roi_quad: str | None, width: int, height: int) -> list[float] | None:
    if not roi_quad:
        return None
    try:
        raw = json.loads(roi_quad)
        pts = np.asarray(raw, dtype=np.float64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"ROI must be JSON containing four [x,y] points: {exc}")
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        raise HTTPException(status_code=400, detail="ROI must contain exactly four finite [x,y] points")
    if (pts[:, 0] < 0).any() or (pts[:, 0] >= width).any() or (pts[:, 1] < 0).any() or (pts[:, 1] >= height).any():
        raise HTTPException(status_code=400, detail=f"ROI points must lie inside the {width}×{height} image")
    return pts.reshape(-1).tolist()


def _parse_manual_grid_anchors(raw_json: str | None, width: int, height: int) -> list[list[float]] | None:
    """Validate the 20 source-photo controls used for manual grid calibration."""
    if not raw_json:
        return None
    try:
        payload = json.loads(raw_json)
        if isinstance(payload, dict):
            payload = payload.get("anchors")
        if not isinstance(payload, list) or len(payload) != 20:
            raise ValueError("expected exactly 20 controls")
        points = []
        for index, item in enumerate(payload):
            if isinstance(item, dict):
                x, y = float(item["x"]), float(item["y"])
            else:
                x, y = float(item[0]), float(item[1])
            if not np.isfinite([x, y]).all():
                raise ValueError(f"control {index + 1} has non-finite coordinates")
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(f"control {index + 1} lies outside the {width}×{height} image")
            points.append([x, y])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Manual grid requires 20 valid [x,y] controls: {exc}") from exc
    return points


@app.get("/api/health")
def health():
    return {"ok": True, "name": "Go-Board-Fellow-NN", "version": app.version}


@app.get("/api/config")
def config():
    status = _load_status()
    status["ready"] = bool(status["grid_detector"]["available"] and all(
        item["available"] for item in status["state_classifiers"].values()
    ))
    return status


@app.post("/api/predict")
async def predict(
    image: UploadFile = File(...),
    board_size: int = Form(...),
    roi_quad: str | None = Form(default=None),
    manual_grid_anchors: str | None = Form(default=None),
    threads: int = Form(default=DEFAULT_THREADS),
    white_balance_temperature: int = Form(default=5500),
):
    if board_size not in STATE_CHECKPOINTS:
        raise HTTPException(status_code=400, detail="board_size must be 9, 13, or 19")
    if threads < 1 or threads > MAX_THREADS:
        raise HTTPException(status_code=400, detail=f"threads must be between 1 and {MAX_THREADS}")
    if white_balance_temperature != 0 and not 3500 <= white_balance_temperature <= 7000:
        raise HTTPException(status_code=400, detail="white_balance_temperature must be 0 (disabled) or between 3500 and 7000 K")
    state_checkpoint = STATE_CHECKPOINTS[board_size]
    for label, path in ((f"{board_size}×{board_size} state classifier", state_checkpoint),):
        if not path.is_file():
            raise HTTPException(
                status_code=503,
                detail=f"The {label} checkpoint is not installed. Expected: {path}. See .env.example and README.md.",
            )
    manual_mode = bool(manual_grid_anchors)
    if not manual_mode and not GRID_CHECKPOINT.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"The 19.34.3 grid detector checkpoint is not installed. Expected: {GRID_CHECKPOINT}.",
        )

    # Bound memory use even when a client declares or sends an oversized body.
    content = await image.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded image is empty")
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Image exceeds the {MAX_UPLOAD_MB} MB upload limit")
    encoded = np.frombuffer(content, dtype=np.uint8)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=400, detail="Could not decode the uploaded image; use JPEG or PNG")
    height, width = decoded.shape[:2]
    quad = _parse_roi(roi_quad, width, height) if not manual_mode else None
    manual_anchors = _parse_manual_grid_anchors(manual_grid_anchors, width, height)

    job_id = uuid.uuid4().hex
    job_dir = ARTIFACTS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    suffix = Path(image.filename or "upload.jpg").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        suffix = ".jpg"
    input_path = job_dir / f"input{suffix}"
    input_path.write_bytes(content)
    out_base = job_dir / "prediction"

    command = [
        sys.executable, str(ROOT / "predict_image.py"),
        "--image", str(input_path),
        "--checkpoint", str(state_checkpoint),
        "--grid-pipeline", GRID_PIPELINE,
        "--out", str(out_base),
        "--threads", str(threads),
        "--white-balance-temperature", str(white_balance_temperature),
    ]
    if manual_anchors is not None:
        anchors_path = job_dir / "manual-grid-anchors.json"
        anchors_path.write_text(json.dumps(manual_anchors), encoding="utf-8")
        command.extend(["--manual-grid-anchors", str(anchors_path)])
    else:
        command.extend(["--grid-checkpoint", str(GRID_CHECKPOINT)])
        if quad is not None:
            command.extend(["--grid-quad", *[str(v) for v in quad]])

    try:
        async with PREDICTION_SEMAPHORE:
            proc = await asyncio.to_thread(
                subprocess.run,
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=PREDICT_TIMEOUT_SECONDS,
                check=False,
                env={**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)},
            )
    except subprocess.TimeoutExpired:
        return JSONResponse(status_code=504, content={
            "ok": False, "job_id": job_id,
            "error": f"Prediction exceeded {PREDICT_TIMEOUT_SECONDS} seconds",
            "artifacts": _artifact_map(job_dir, job_id),
        })
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not start prediction process: {exc}")

    artifact_map = _artifact_map(job_dir, job_id)
    if proc.returncode != 0:
        return JSONResponse(status_code=422, content={
            "ok": False,
            "job_id": job_id,
            "error": (proc.stderr or proc.stdout or "Prediction failed")[-8000:],
            "stdout": proc.stdout[-8000:],
            "stderr": proc.stderr[-8000:],
            "artifacts": artifact_map,
        })

    try:
        safe_rows = _safe_rows(out_base.with_suffix(".txt"))
        raw_rows = _safe_rows(out_base.with_name("prediction_raw.txt"))
        occlusion_rows = _safe_rows(out_base.with_name("prediction_occlusion.txt"))
    except ValueError as exc:
        return JSONResponse(status_code=500, content={
            "ok": False, "job_id": job_id, "error": str(exc), "artifacts": artifact_map,
        })
    calibration_path = out_base.with_name("prediction_calibration.json")
    calibration = None
    if calibration_path.is_file():
        try:
            calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        except Exception:
            calibration = {"warning": "Calibration JSON could not be parsed"}

    return {
        "ok": True,
        "job_id": job_id,
        "board_size": len(raw_rows),
        "safe_rows": safe_rows,
        "raw_rows": raw_rows,
        "occlusion_rows": occlusion_rows,
        "uncertain_points": [
            [r, c] for r, row in enumerate(safe_rows) for c, cell in enumerate(row) if cell == "?"
        ],
        "occluded_points": [
            [r, c] for r, row in enumerate(occlusion_rows) for c, cell in enumerate(row) if cell == "!"
        ],
        "calibration": calibration,
        "artifacts": artifact_map,
        "stdout": proc.stdout[-4000:],
    }


app.mount("/artifacts", StaticFiles(directory=str(ARTIFACTS_DIR)), name="artifacts")
if SITE_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(SITE_DIR), html=True), name="site")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_server:app", host=os.environ.get("GO_BOARD_HOST", "127.0.0.1"),
                port=int(os.environ.get("GO_BOARD_PORT", "8000")), reload=False)
